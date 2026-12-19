"""Shared MuJoCo lifecycle and observation for the six scene adapters."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from threading import enumerate as running_threads
from time import sleep
from typing import Any

import mujoco

from metrics.report import MotionReport, summarize_motion
from symbolic import Action
from . import tidy_scene


class SimulationTask(ABC):
    name: str
    benchmark_task_id: str
    max_steps: int
    goals: tuple[str, str]
    arms: tuple[str, ...]
    reach_radius: float
    object_ids: tuple[str, ...]

    def __init__(self, seed: int | None, viewer: bool, build: Callable[[Path], Path]):
        self.seed = seed
        self.viewer = None
        self._viewer_thread = None
        self.motion_planner = None
        self.model = tidy_scene.load_model(build)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        tidy_scene.pose_neutral(self.model, self.data)
        self.report = MotionReport(self.model, self.data)
        if viewer:
            from mujoco import viewer as window

            existing_threads = set(running_threads())
            self.viewer = window.launch_passive(self.model, self.data)
            # The passive handle requests exit asynchronously. Allow its render
            # thread to destroy the window before Python runs GLFW's exit handler.
            self._viewer_thread = next(
                (thread for thread in running_threads()
                 if thread not in existing_threads and thread.name.endswith("(_launch_internal)")),
                None,
            )
            try:
                with self.viewer.lock():
                    self.viewer.cam.lookat[:] = (0.0, 0.0, 0.12)
                    self.viewer.cam.distance = 1.48
                    self.viewer.cam.azimuth = 90
                    self.viewer.cam.elevation = -48
                self.viewer.sync()
            except Exception:
                self.close()
                raise

    def goal(self, detailed: bool) -> str:
        minimal, extended = self.goals
        return extended if detailed else minimal

    def observe(self) -> dict[str, Any]:
        arms = {
            arm: {"base_position": self.model.body(f"{arm}/base_link").pos.tolist(),
                  "reach_radius": self.reach_radius}
            for arm in self.arms
        }
        return {"task_id": self.name, "benchmark_task_id": self.benchmark_task_id,
                "seed": self.seed, "max_steps": self.max_steps, "objects": self._observe_objects(),
                "regions": self._regions(), "arms": arms}

    @abstractmethod
    def _observe_objects(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def _regions(self) -> dict[str, Any]: ...

    @abstractmethod
    def execute(self, action: Action) -> dict[str, Any]: ...

    @abstractmethod
    def evaluate(self) -> dict[str, Any]: ...

    def require_motion_planner(self) -> None:
        from . import motion_planner

        if not hasattr(motion_planner.og, "RRTConnect"):
            raise ImportError("OMPL bindings must provide geometric.RRTConnect.")
        self.motion_planner = motion_planner

    def _position(self, name):
        return self.data.xpos[self.model.body(name).id]

    def _upright(self, name: str) -> bool:
        return float(self.data.xmat[self.model.body(name).id][8]) > 0.90

    def _reach(self, position: Sequence[float], arm: str) -> bool:
        base = self.model.body(f"{arm}/base_link").pos[:2]
        return math.dist(position[:2], base) <= self.reach_radius

    def _reachable_arms(self, position: Sequence[float]) -> list[str]:
        return [arm for arm in self.arms if self._reach(position, arm)]

    def _evaluation(self, correct: list[str], total: int, success: bool | None = None) -> dict[str, Any]:
        return {
            "success": len(correct) == total if success is None else success,
            "placed": len(correct),
            "total": total,
            "score": len(correct) / total,
            "correct_objects": correct,
            "final_positions": {name: self._position(name).tolist() for name in self.object_ids},
        }

    def motion_summary(self, outcomes: list[dict[str, Any]]) -> dict[str, Any]:
        return summarize_motion(outcomes)

    def wait_for_viewer(self) -> None:
        """Keep the final state visible until the operator closes the window."""
        if self.viewer is None or not self.viewer.is_running():
            return
        self.viewer.sync()
        while self.viewer.is_running():
            sleep(0.1)

    def close(self) -> None:
        try:
            if self.viewer is not None:
                viewer, self.viewer = self.viewer, None
                try:
                    viewer.close()
                finally:
                    if self._viewer_thread is not None:
                        self._viewer_thread.join()
                        self._viewer_thread = None
        finally:
            if self.motion_planner is not None:
                planner, self.motion_planner = self.motion_planner, None
                planner.clear_planners(self.model)
