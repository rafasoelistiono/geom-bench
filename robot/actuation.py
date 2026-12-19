"""Shared MuJoCo controls, motion queries, and checkpoints for an action."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter, sleep
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from .kinematics import arm_addrs

if TYPE_CHECKING:
    from .motion_planner import MotionResult


def step_simulation(model: mujoco.MjModel, data: mujoco.MjData, steps: int, viewer=None) -> None:
    """Render at roughly simulation speed when a viewer is open."""
    timestep = model.opt.timestep
    steps_per_frame = max(1, round(1 / (30 * timestep)))
    while steps > 0:
        if viewer is None or not viewer.is_running():
            mujoco.mj_step(model, data, nstep=steps)
            return
        frame_steps = min(steps, steps_per_frame)
        start = perf_counter()
        mujoco.mj_step(model, data, nstep=frame_steps)
        viewer.sync()
        sleep(max(0.0, frame_steps * timestep - (perf_counter() - start)))
        steps -= frame_steps


class SimulationCheckpoint:
    """Preserve MuJoCo integration state and the mutable grasp constraints."""

    _SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self._model = model
        self._data = data
        self._state = np.empty(mujoco.mj_stateSize(model, self._SPEC))
        mujoco.mj_getState(model, data, self._state, self._SPEC)
        self._equality = model.eq_data.copy()

    def restore(self) -> None:
        mujoco.mj_setState(self._model, self._data, self._state, self._SPEC)
        self._model.eq_data[:] = self._equality
        mujoco.mj_forward(self._model, self._data)


class ArmMotion:
    """Plan a joint move, record the query, and drive its feasible trajectory."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, side: str, record: Callable, viewer=None):
        from .motion_planner import get_planner

        self._model = model
        self._data = data
        self._viewer = viewer
        self._record = record
        self._displayed_phase = None
        self._planner = get_planner(model, data, side)
        self.arm = arm_addrs(model, side)

    def current_joints(self) -> np.ndarray:
        return self._planner.current_q()

    def drive(self, joints: np.ndarray, grip: float, steps: int) -> None:
        self._data.ctrl[self.arm["arm_acts"]] = joints
        self._data.ctrl[self.arm["finger_act"]] = grip
        step_simulation(self._model, self._data, steps, self._viewer)

    def plan(self, phase: str, goal: np.ndarray, *, start: np.ndarray | None = None,
             ignored: Sequence[str] | None = None, clearance: float = 0.0,
             carried: str | None = None) -> MotionResult:
        if self._viewer is not None and phase != self._displayed_phase:
            print(f"  MuJoCo phase: {phase.replace('_', ' ')}", flush=True)
            self._displayed_phase = phase
        start = self.current_joints() if start is None else start
        result = self._planner.plan_joint(start, goal, ignored_body_names=ignored,
                                          clearance=clearance, carried_body=carried)
        self._record(phase, result, start, goal, ignored or ())
        return result

    def follow(self, result: MotionResult, grip: float, settle_per_wp: int | None = None) -> None:
        if not result.feasible or result.trajectory is None:
            raise ValueError("A feasible trajectory is required before driving the arm.")
        settle = 18 if settle_per_wp is None else settle_per_wp
        self._planner.execute_trajectory(result.trajectory, self.drive, grip, settle_per_wp=settle)


def weld_grasp(model: mujoco.MjModel, data: mujoco.MjData, side: str, name: str) -> int | None:
    """Attach a verified grasp at its current relative pose."""
    try:
        weld_id = model.equality(f"weld_{name}_{side}").id
    except KeyError:
        return None

    gripper = model.body(f"{side}/gripper_link").id
    body = model.body(name).id
    inverse_gripper = np.zeros(4)
    mujoco.mju_negQuat(inverse_gripper, data.xquat[gripper])
    relative_position = np.zeros(3)
    mujoco.mju_rotVecQuat(relative_position, data.xpos[body] - data.xpos[gripper], inverse_gripper)
    relative_rotation = np.zeros(4)
    mujoco.mju_mulQuat(relative_rotation, inverse_gripper, data.xquat[body])

    constraint = model.eq_data[weld_id]
    constraint[0:3] = 0.0
    constraint[3:6] = relative_position
    constraint[6:10] = relative_rotation
    constraint[10] = 1.0
    data.eq_active[weld_id] = 1
    mujoco.mj_forward(model, data)
    return weld_id


def weld_release(model: mujoco.MjModel, data: mujoco.MjData, weld_id: int | None) -> None:
    if weld_id is not None:
        data.eq_active[weld_id] = 0
        mujoco.mj_forward(model, data)
