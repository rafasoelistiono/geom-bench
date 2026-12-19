"""Collision-checked joint-space motion planning with OMPL RRTConnect."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

import mujoco                                    # noqa: E402
from . import kinematics as ag              # noqa: E402
from .collision_policy import CollisionPolicy     # noqa: E402

try:
    from ompl import base as ob
    from ompl import geometric as og
    from ompl import util as ou
except ImportError as e:      # pragma: no cover - environment issue, not logic
    raise ImportError(
        "OMPL Python bindings are not importable. "
        "Check that 'from ompl import base, geometric' works in this venv."
    ) from e

# DETERMINISM: RRTConnect is stochastic, so without a fixed seed the same query yields a
# different path every process, and a DRIVEN path that clears an object one run brushes it
# the next -- making a real-execution gate un-measurable. OMPL's RNG seed can only be set
# ONCE, before the first RNG is created, so it is set here at import (this module is imported
# before any planner is instantiated). The whole process is then reproducible run-to-run.
_OMPL_SEED = 12345
ou.RNG.setSeed(_OMPL_SEED)
ou.setLogLevel(ou.LOG_ERROR)


# --------------------------------------------------------------------------------- #
# Failure taxonomy -- THE experiment's outcome variable.
#
# Mirrors the collision / unreachable / feasible split used in prior work so results are
# comparable, with NO_PATH split out from GOAL_IN_COLLISION because they mean different
# things for a planner: "the goal is fine but I could not get there" vs "the goal itself
# is inside something".
# --------------------------------------------------------------------------------- #
class MotionStatus(str, Enum):
    FEASIBLE = "FEASIBLE"                    # collision-free path found
    NO_IK = "NO_IK"                          # no valid goal joint config for the pose
    NO_PATH = "NO_PATH"                      # IK ok, no collision-free path in budget
    GOAL_IN_COLLISION = "GOAL_IN_COLLISION"  # goal config itself is in collision


@dataclass
class MotionResult:
    status: MotionStatus
    trajectory: Optional[np.ndarray] = None      # (N, ndof) joint waypoints
    reason: Optional[str] = None                 # human-readable detail
    planning_time_s: float = 0.0
    ik_restarts: int = 0
    n_waypoints: int = 0
    target_xyz: Optional[tuple] = None
    start_q: Optional[list] = None
    goal_q: Optional[list] = None
    meta: dict = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.status is MotionStatus.FEASIBLE

    def to_dict(self) -> dict:
        """JSON-safe -- this goes straight into StepResult.detail and the run trace, so a
        run can be replayed and 'step k failed with reason NO_PATH' is readable."""
        return {
            "status": self.status.value,
            "reason": self.reason,
            "planning_time_s": round(self.planning_time_s, 4),
            "ik_restarts": self.ik_restarts,
            "n_waypoints": self.n_waypoints,
            "target_xyz": list(self.target_xyz) if self.target_xyz is not None else None,
            "start_q": self.start_q,
            "goal_q": self.goal_q,
            "trajectory": (self.trajectory.tolist()
                           if self.trajectory is not None else None),
            **self.meta,
        }


@dataclass
class AlohaOMPLConfig:
    """Config, not hardcode (brief 2.4.11)."""
    time_limit: float = 15.0               # seconds per plan() call. Was 2.0 when the
                                           # validity resolution was 0.005; the resolution
                                           # below is now 5x finer, so each segment costs
                                           # ~5x the collision checks and the SAME search
                                           # needs proportionally longer. Leaving this at
                                           # 5.0 was measured to starve the dual-shelf
                                           # task outright: 20 planner timeouts and 20
                                           # approximate-only solutions, i.e. 40 NO_PATH
                                           # legs against just 16 driven, and a 3/12 score.
                                           # RRTConnect is probabilistically complete, so
                                           # NO_PATH never means "proved impossible" -- it
                                           # means "did not find one in the budget", and
                                           # an under-budgeted planner silently reports
                                           # its own impatience as a task failure.
    state_validity_resolution: float = 0.001
    # ^ OMPL expresses this as a FRACTION OF THE STATE SPACE'S EXTENT, not an absolute
    # step. This arm's 6 joint ranges give an extent of 12.5 rad, so the original 0.005
    # checked for collisions only every 0.0625 rad -- about 28 mm of end-effector travel,
    # against BOARD_T = 8 mm shelf boards. A segment could be sampled just before a board
    # and just after it, find both endpoints free, and be declared valid: a "collision-
    # free" path that drives the gripper straight THROUGH a board (tunnelling).
    #
    # The soundness condition is  check_step < board_thickness + 2 * clearance, because
    # plan_execute pads every geom by `clearance` before planning. Padding is what makes
    # this affordable: checking finely enough to see a bare 8 mm board (0.0005, ~2.8 mm)
    # was measured to starve the planner outright -- legs successfully driven collapsed
    # from 33 to 6 and planner timeouts doubled, because each segment costs an order of
    # magnitude more checks. Correct but unusable is not a fix.
    #
    # 0.001 gives ~0.0125 rad, about 5.6 mm of end-effector travel, at 5x the original
    # cost. That is below the bare 8 mm board thickness with ~30% margin, so this number
    # ALONE carries soundness and MIN_PLAN_CLEARANCE can stay at zero.
    #
    # That split is deliberate and was measured, not guessed. Soundness can be bought by
    # checking more finely (costs planning TIME) or by padding obstacles (costs
    # REACHABILITY), and padding is the wrong currency for this scene: a 5 mm floor made
    # the dual-shelf staging lift unplannable, and even 2 mm cost the one-arm shelf two
    # placements to GOAL_IN_COLLISION between the gripper and the shelf's own boards --
    # because these inserts are built to pass within millimetres of those boards. The
    # opposite extreme was measured too: 0.0005 (~2.8 mm) starved the planner outright,
    # driven legs collapsing from 33 to 6 with timeouts doubled. 0.001 sits between them.
    # See tests/test_ompl_thin_obstacle.py, which pins the arithmetic.
    sampler_range: float = 0.15            # joint-space step; vx300s is 6-DoF
    waypoint_step: float = 0.02            # densify resolution (rad)
    goal_tolerance: float = 1e-3
    simplify: bool = True
    ik_steps: int = 3000
    ik_restarts: int = 40                  # random-restart budget for goal IK
    collision_margin: float = 0.0          # extra padding, via CollisionPolicy tolerances
    check_self_collision: bool = True      # see _is_state_valid: CollisionPolicy misses it


ARM_JOINT_SUFFIXES = ("waist", "shoulder", "elbow",
                      "forearm_roll", "wrist_angle", "wrist_rotate")

# --------------------------------------------------------------------------------- #
# Opt-in switch + planner cache, shared by every motion module so they cannot drift.
# Default OFF: existing callers and recorded results stay byte-identical until a run
# explicitly sets ALOHA_OMPL_TRANSPORT=1.
# --------------------------------------------------------------------------------- #
_PLANNER_CACHE: dict = {}


def get_planner(model, data, side: str) -> "AlohaArmOMPLPlanner":
    """One planner per (model, side) -- rebuilding per call would rescan every geom."""
    key = (id(model), side)
    p = _PLANNER_CACHE.get(key)
    if p is None:
        p = AlohaArmOMPLPlanner(model, data, side)
        _PLANNER_CACHE[key] = p
    p.sync_live_data(data)
    return p


def arm_joint_names(side: str) -> list[str]:
    return [f"{side}/{j}" for j in ARM_JOINT_SUFFIXES]


def arm_body_names(model: mujoco.MjModel, side: str) -> list[str]:
    """Every body belonging to one arm, read from the model rather than hardcoded."""
    out = []
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name and name.startswith(f"{side}/"):
            out.append(name)
    return out


class AlohaArmOMPLPlanner:
    """Joint-space OMPL planner + feasibility oracle for ONE vx300s arm.

    The other arm is NOT in robot_body_names, so CollisionPolicy automatically classifies
    its bodies as environment -- i.e. planning for the left arm treats the right arm, at
    its current configuration, as a static obstacle. That satisfies the dual-arm
    requirement with no special-casing.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, side: str = "left",
                 config: Optional[AlohaOMPLConfig] = None):
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.model = model
        self.live_data = data
        self.side = side
        self.cfg = config or AlohaOMPLConfig()

        self.joint_names = arm_joint_names(side)
        self.qadr = np.array([model.joint(n).qposadr[0] for n in self.joint_names], dtype=int)
        ranges = np.array([model.joint(n).range for n in self.joint_names], dtype=float)
        self.lower, self.upper = ranges[:, 0].copy(), ranges[:, 1].copy()
        self.ndof = len(self.joint_names)

        # Only THIS arm is "robot"; everything else (incl. the other arm) is environment.
        self.collision_policy = CollisionPolicy(
            model=model, robot_body_names=tuple(arm_body_names(model, side)))

        # Planning never mutates the live sim.
        self.plan_data = mujoco.MjData(model)
        self._sync()

        self.space = ob.RealVectorStateSpace(self.ndof)
        bounds = ob.RealVectorBounds(self.ndof)
        for i in range(self.ndof):
            bounds.setLow(i, float(self.lower[i]))
            bounds.setHigh(i, float(self.upper[i]))
        self.space.setBounds(bounds)

        self._start_q: Optional[np.ndarray] = None
        self._last_invalid_reason: Optional[str] = None
        self._A = ag.arm_addrs(model, side)
        self._check_self_collision = bool(self.cfg.check_self_collision)
        self._carried: Optional[dict] = None

    # -- state ------------------------------------------------------------------- #
    def sync_live_data(self, data: mujoco.MjData) -> None:
        self.live_data = data
        self._sync()

    def _sync(self) -> None:
        self.plan_data.qpos[:] = self.live_data.qpos[:]
        self.plan_data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.plan_data)

    def current_q(self) -> np.ndarray:
        # Clamped to [lower, upper]: a joint sitting right at its physical limit (common
        # for tasks that work near the edge of the arm's reach) can have the ACTUAL
        # simulated qpos read a few 1e-6-1e-4 past the declared range -- real floating-
        # point settle noise from the integrator, not a genuine out-of-bounds state
        # (MuJoCo's own joint-limit constraint prevents anything more than that). Our own
        # `_is_state_valid` already tolerates this (1e-9 epsilon), but OMPL's
        # RealVectorStateSpace bounds check does not -- it rejects the START state
        # outright ("RRTConnect: Motion planning start tree could not be initialized"),
        # which looks like a real planning failure but is actually noise. Measured
        # directly on the shelf task, which routinely settles arm poses close to a limit.
        q = np.array(self.live_data.qpos[self.qadr], dtype=float)
        return np.clip(q, self.lower, self.upper)

    # -- carrying ----------------------------------------------------------------- #
    def set_carried(self, body_name: Optional[str]) -> None:
        """Treat `body_name` as rigidly held by this arm's gripper while planning.

        Captures the object's pose RELATIVE to the gripper site as it is right now, so
        every candidate configuration can put the object where the gripper would actually
        carry it, rather than leaving it parked at its live pose while the arm flies off
        without it. That stale-pose behaviour is what made the swept volume of a grasped
        cylinder invisible to planning: the arm dodged the shelf, the cylinder in its
        fingers did not, and the only thing that ever noticed was a post-hoc contact check
        on the already-driven path.

        Pass None to stop carrying. Objects without a free joint are ignored (nothing to
        move), as is a missing body -- planning must not become fragile about this."""
        if not body_name:
            self._carried = None
            self.collision_policy.set_carried_bodies(())
            return
        try:
            bid = self.model.body(body_name).id
        except KeyError:
            self._carried = None
            self.collision_policy.set_carried_bodies(())
            return
        jadr = int(self.model.body_jntadr[bid])
        if (int(self.model.body_jntnum[bid]) != 1
                or int(self.model.jnt_type[jadr]) != int(mujoco.mjtJoint.mjJNT_FREE)):
            self._carried = None
            self.collision_policy.set_carried_bodies(())
            return

        # Relative transform, captured from the LIVE state: R_grip^T * (p_obj - p_grip).
        site = self._A["site"]
        p_g = np.array(self.live_data.site_xpos[site], dtype=float)
        R_g = np.array(self.live_data.site_xmat[site], dtype=float).reshape(3, 3)
        p_o = np.array(self.live_data.xpos[bid], dtype=float)
        q_o = np.array(self.live_data.xquat[bid], dtype=float)
        q_g = np.empty(4)
        mujoco.mju_mat2Quat(q_g, R_g.reshape(-1))
        q_g_inv = np.empty(4)
        mujoco.mju_negQuat(q_g_inv, q_g)
        rel_quat = np.empty(4)
        mujoco.mju_mulQuat(rel_quat, q_g_inv, q_o)
        self._carried = dict(body_id=bid, name=body_name,
                             qadr=int(self.model.jnt_qposadr[jadr]),
                             rel_pos=R_g.T @ (p_o - p_g), rel_quat=rel_quat)
        self.collision_policy.set_carried_bodies((body_name,))

    def _attach_carried(self) -> None:
        """Put the carried object where this candidate configuration would hold it."""
        c = self._carried
        if c is None:
            return
        site = self._A["site"]
        p_g = np.array(self.plan_data.site_xpos[site], dtype=float)
        R_g = np.array(self.plan_data.site_xmat[site], dtype=float).reshape(3, 3)
        q_g = np.empty(4)
        mujoco.mju_mat2Quat(q_g, R_g.reshape(-1))
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, q_g, c["rel_quat"])
        a = c["qadr"]
        self.plan_data.qpos[a:a + 3] = p_g + R_g @ c["rel_pos"]
        self.plan_data.qpos[a + 3:a + 7] = quat
        mujoco.mj_forward(self.model, self.plan_data)

    # -- validity ---------------------------------------------------------------- #
    def _q_to_state(self, q: np.ndarray):
        s = self.space.allocState()
        for i in range(self.ndof):
            s[i] = float(q[i])
        return s

    def _state_to_q(self, s) -> np.ndarray:
        return np.array([float(s[i]) for i in range(self.ndof)], dtype=float)

    def is_valid_q(self, q: Sequence[float]) -> bool:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape[0] != self.ndof:
            return False
        return self._is_state_valid(self._q_to_state(q))

    def _is_state_valid(self, state) -> bool:
        q = self._state_to_q(state)
        self._last_invalid_reason = None

        # The start state is the arm's LIVE configuration: it is physically realized, so
        # it must never be rejected even if IK left a grazing contact behind. Every other
        # waypoint and the goal still get the full check.
        if self._start_q is not None and np.allclose(q, self._start_q, atol=1e-4):
            return True

        if np.any(q < self.lower - 1e-9) or np.any(q > self.upper + 1e-9):
            self._last_invalid_reason = "joint_limit"
            return False

        self.plan_data.qpos[:] = self.live_data.qpos[:]
        self.plan_data.qvel[:] = 0.0
        self.plan_data.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self.plan_data)
        self._attach_carried()      # sweep the held object along with the gripper

        report = self.collision_policy.check_contacts(self.plan_data)
        if not report.valid:
            self._last_invalid_reason = report.reason
            return False

        # SELF-collision is NOT covered by CollisionPolicy: check_contacts only flags
        # robot<->ENV pairs, so an arm folded through itself passes it silently. The brief
        # requires self-collision in the disallowed set, and the ALOHA lessons warn that a
        # plain IK solve can "converge" to a physically impossible self-intersecting pose.
        # ag.has_self_collision is the same filter robust_ik uses, so the planner and the
        # IK agree on what counts as self-intersecting.
        if self._check_self_collision:
            try:
                # NAME the offending links. A bare "self_collision" is unactionable -- it
                # could be the forearm through the gripper, a finger through the wrist, or
                # the arm clipping a placed object, each needing a different fix. Chasing
                # the dual-arm staging lift on the bare string alone cost several wrong
                # theories before the pair was known.
                pair = ag.self_collision_pair(self.model, self.plan_data,
                                              self.live_data.qpos.copy(), self._A, q)
                if pair is not None:
                    b1, b2, pen = pair
                    self._last_invalid_reason = (
                        f"self_collision[{b1} <-> {b2} {pen * 1000:.1f}mm]")
                    return False
            except Exception:
                pass      # never let a diagnostic filter break planning
        return True

    # -- planning ---------------------------------------------------------------- #
    def _make_planner(self, si):
        planner = og.RRTConnect(si)
        planner.setRange(self.cfg.sampler_range)
        return planner

    def _densify(self, wp: np.ndarray) -> np.ndarray:
        if wp.shape[0] <= 1:
            return wp.copy()
        out = [wp[0].copy()]
        for a, b in zip(wp[:-1], wp[1:]):
            n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) /
                                     max(self.cfg.waypoint_step, 1e-6))))
            for k in range(1, n + 1):
                out.append((1.0 - k / n) * a + (k / n) * b)
        return np.asarray(out, dtype=float)

    def _apply_clearance(self, margin: float):
        """Temporarily inflate geom_margin on OBSTACLE geoms so the planner keeps the arm a
        safe `margin` away from them. This is for a path that will be physically DRIVEN: the
        position controller lags the commanded waypoints, so a path validated at exactly
        zero clearance can still brush an object when executed. The table is left untouched
        (the arm must work right above it) and so are the arm's own geoms. Returns a restore
        callable; the caller MUST invoke it (planning shares the live model)."""
        changed = []
        table_ids = {i for i in range(self.model.nbody)
                     if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or "")
                     .lower().startswith("table")}
        for gid in self.collision_policy.env_geom_ids:
            if int(self.model.geom_bodyid[gid]) in table_ids:
                continue
            changed.append((gid, float(self.model.geom_margin[gid])))
            self.model.geom_margin[gid] = margin

        def restore():
            for gid, m in changed:
                self.model.geom_margin[gid] = m
        return restore

    def plan_joint(self, start_q, goal_q, time_limit: Optional[float] = None,
                   ignored_body_names: Optional[Sequence[str]] = None,
                   clearance: float = 0.0,
                   carried_body: Optional[str] = None) -> MotionResult:
        """Plan start_q -> goal_q. Returns FEASIBLE / GOAL_IN_COLLISION / NO_PATH.

        `ignored_body_names` exempts specific bodies from the collision model for THIS
        query -- normally the object being reached for or currently held. Without it the
        target is its own obstacle and the approach reports a FALSE NO_PATH/
        GOAL_IN_COLLISION. That matters more than score here: the feasibility category is
        the study's measurement, so a path the planner merely failed to find must never be
        logged as one that does not exist.

        `clearance` (metres) inflates a safety margin around every obstacle for THIS plan --
        used only for a path that will be DRIVEN, so the executed arm keeps clear of objects
        despite controller lag. Leave 0 for the ORACLE query, whose feasibility must reflect
        the true collision model, not an inflated one. (Determinism is process-global; see the
        module-level ou.RNG.setSeed.)

        `carried_body` is held in the gripper for this query: swept along the path and
        collision-checked against the environment as part of the arm, instead of being
        exempted and therefore invisible (see set_carried). Normally the same body as the
        one in `ignored_body_names` -- carried wins, since it is the stronger statement.
        """
        import time as _t
        start_q = np.asarray(start_q, dtype=float).reshape(-1)
        goal_q = np.asarray(goal_q, dtype=float).reshape(-1)
        t0 = _t.perf_counter()
        self._sync()
        self._start_q = start_q.copy()
        prev_ignored = set(self.collision_policy.ignored_body_names)
        if ignored_body_names is not None:
            self.collision_policy.set_ignored_bodies(ignored_body_names)
        # Carried is set AFTER ignored: set_ignored_bodies() refreshes the geom sets from
        # both lists, so doing it the other way round would drop the carried geoms.
        if carried_body:
            self.set_carried(carried_body)
        restore_clearance = self._apply_clearance(clearance) if clearance > 0 else None
        try:
            if not self._is_state_valid(self._q_to_state(goal_q)):
                why = self._last_invalid_reason or "goal invalid"
                # SPLIT the two very different reasons a goal can be invalid, because the
                # study reads GOAL_IN_COLLISION as "the target space is occupied" -- the
                # signature of an ordering error (front/entrance filled before deep/back).
                #
                #   self-intersection / joint limit -> there is no valid goal CONFIGURATION
                #     at all. Per the brief's own definition ("no valid goal joint
                #     configuration for the target pose"), that is NO_IK. It says nothing
                #     about the world being occupied, and letting it into
                #     GOAL_IN_COLLISION would drown the occupied-slot signal in
                #     IK-quality noise.
                #   robot <-> ENVIRONMENT contact -> the goal really is inside something.
                #     That, and only that, is GOAL_IN_COLLISION.
                #
                # This is a real distinction, not bookkeeping: measured on colour_match,
                # solve_side_ik (which defaults check_self_collision=False) converges to
                # pregrasp poses whose forearm overlaps the base link by 2.6-2.8 cm, and
                # the legacy teleport jumps straight into them.
                kind = ("self_collision" if "self_collision" in why
                        else "joint_limit" if "joint_limit" in why else "environment")
                status = (MotionStatus.GOAL_IN_COLLISION if kind == "environment"
                          else MotionStatus.NO_IK)
                return MotionResult(
                    status=status,
                    reason=(why if kind == "environment"
                            else f"goal configuration invalid ({kind}): {why}"),
                    planning_time_s=_t.perf_counter() - t0,
                    start_q=start_q.tolist(), goal_q=goal_q.tolist(),
                    meta={"collision_kind": kind})

            ss = og.SimpleSetup(self.space)
            # Pass the bare callable: this OMPL build has no ob.StateValidityCheckerFn
            # wrapper (matches how src/ompl_planner.py does it for the Panda).
            ss.setStateValidityChecker(self._is_state_valid)
            ss.getSpaceInformation().setStateValidityCheckingResolution(
                self.cfg.state_validity_resolution)
            ss.setStartAndGoalStates(self._q_to_state(start_q),
                                     self._q_to_state(goal_q),
                                     self.cfg.goal_tolerance)
            ss.setPlanner(self._make_planner(ss.getSpaceInformation()))

            solved = ss.solve(float(time_limit if time_limit is not None
                                    else self.cfg.time_limit))
            dt = _t.perf_counter() - t0
            # `solved` is truthy for BOTH an exact solution and an APPROXIMATE one --
            # OMPL's PlannerStatus only evaluates falsy for TIMEOUT/CRASH/etc, and RRTConnect
            # returns "APPROXIMATE_SOLUTION" (its best-effort path toward, but not actually
            # reaching, a valid goal state) under exactly the same truthy status as a real
            # solve. Driving an approximate path means ending up somewhere never actually
            # verified reachable -- visually confirmed as the arm ending up jammed into the
            # shelf on a run's last, most-constrained pickup (log showed "Adding approximate
            # solution from planner RRTConnect" immediately before). Treat approximate as
            # NO_PATH, same as finding nothing at all.
            if not solved:
                return MotionResult(
                    status=MotionStatus.NO_PATH,
                    reason=f"no collision-free path within {self.cfg.time_limit}s",
                    planning_time_s=dt,
                    start_q=start_q.tolist(), goal_q=goal_q.tolist())
            if not ss.haveExactSolutionPath():
                return MotionResult(
                    status=MotionStatus.NO_PATH,
                    reason=(f"only an approximate solution was found within "
                           f"{self.cfg.time_limit}s (never actually reached a valid goal)"),
                    planning_time_s=dt,
                    start_q=start_q.tolist(), goal_q=goal_q.tolist())

            if self.cfg.simplify:
                try:
                    ss.simplifySolution()
                except Exception:
                    pass
            path = ss.getSolutionPath()
            raw = np.array([self._state_to_q(path.getState(i))
                            for i in range(path.getStateCount())], dtype=float)
            dense = self._densify(raw)
            return MotionResult(
                status=MotionStatus.FEASIBLE, trajectory=dense,
                planning_time_s=dt, n_waypoints=int(dense.shape[0]),
                start_q=start_q.tolist(), goal_q=goal_q.tolist(),
                meta={"planner": "RRTConnect", "raw_waypoints": int(raw.shape[0]),
                      "ignored_bodies": sorted(ignored_body_names or []),
                      "carried_body": carried_body or ""})
        finally:
            self._start_q = None
            if carried_body:                        # always stop carrying
                self.set_carried(None)
            if ignored_body_names is not None:      # always restore the collision model
                self.collision_policy.set_ignored_bodies(prev_ignored)
            if restore_clearance is not None:       # always restore geom margins
                restore_clearance()

    # -- execution (brief 2.4.6) ------------------------------------------------- #
    def execute_trajectory(self, traj: np.ndarray, drive_fn, grip: float,
                           settle_per_wp: int = 4, final_settle: int = 60) -> None:
        """Drive a planned joint trajectory through the caller's existing MuJoCo step
        loop.

        `drive_fn(q, grip, n_steps)` is the motion module's own closure (it already
        advances the sim, records video and syncs the viewer), so a planned path is
        executed by exactly the same machinery as every hand-tuned motion -- no second
        stepping path to keep in sync.

        The waypoints are dense (cfg.waypoint_step), so only a few settle steps each are
        needed; the position controller is given a longer settle at the end because the
        actuators lag the command (the ALOHA lessons: "settle time is real").
        """
        if traj is None or len(traj) == 0:
            return
        for q in traj:
            drive_fn(q, grip, settle_per_wp)
        drive_fn(traj[-1], grip, final_settle)



def clear_planners(model):
    for side in ("left", "right"):
        _PLANNER_CACHE.pop((id(model), side), None)
