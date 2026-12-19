"""Persist everything the motion metrics need, so they are recomputable OFFLINE.

THE POINT: changing a metric definition must never mean re-running the benchmark. Every
metric in this package is a pure function of the artifacts written here. Re-planning to
iterate on a metric is unacceptable -- planning dominates the runtime and re-planning also
re-rolls the planner seed, so the "same" episode would not be the same episode.

WHAT IS STORED, AND WHY EACH FIELD IS LOAD-BEARING
--------------------------------------------------
per action:
  waypoints          the INTERPOLATED joint path. Length and clearance both derive from it.
                     Without it nothing is recomputable.
  arm                which arm moved; metrics are reported per-arm and summed.
  planner_seed       10 seeds per query are required, and per-seed values must survive --
                     only keeping the mean makes the variance decomposition impossible.
  q_start / q_goal   lets a length test assert against ||q_goal - q_start|| directly.
  length_raw         path length BEFORE simplification. Together with the post-simplify
                     length this says how much was planner slack rather than plan cost --
                     roughly half of raw RRT-Connect length is slack, so without this you
                     cannot separate the two.
  object_poses       every body's pose AT THIS ACTION. Clearance for action k must be
                     evaluated against the scene as it exists at k; objects have moved.
                     Using the initial scene is a silent, plausible, wrong answer.
  held_object        excluded from clearance for the whole transport segment. Without the
                     exclusion, minimum clearance is ~0 for every plan and the metric is
                     worthless.
  grasp_target       the object being REACHED FOR, which `held_object` cannot cover: on an
                     approach leg nothing is held yet, so without this the gripper closing
                     around its own target scores as a collision. Measured: every negative
                     minimum distance in a verification episode was a finger convex hull
                     (67 mm half-extent) against exactly the action's own target.
  target_supports    shelf slot / cell / stack geoms, excluded during approach and release.
  phase_per_waypoint the exclusion set is phase-dependent, so the phase must be recoverable
                     per waypoint, not just per action.
  planner_status     FEASIBLE / NO_PATH / GOAL_IN_COLLISION + solve time. Query difficulty
                     is authored by the task plan, but a planner failure must never be
                     silently attributed to the model.
  gripper_per_waypoint  distinguishes loaded from unloaded (deadhead) travel -- the purest
                     ordering signal available, since loaded travel is near-fixed by the
                     goal and deadhead travel is almost entirely the plan's ordering choice.

NOT stored: the executed MuJoCo rollout. All three metrics are computed from the PLANNED
path; the rollout reflects the controller, not the plan.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import config

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "logs" / "motion_artifacts"


@dataclass
class ActionArtifact:
    """One planned motion (one action of one episode) under one planner seed."""
    action_index: int
    action_str: str
    arm: str
    planner_seed: int

    waypoints: list                      # [[q...]] interpolated joint path
    q_start: list
    q_goal: list

    length_raw: float                    # OMPL path.length() BEFORE simplify
    length_simplified: float             # ... and after

    planner_status: str                  # FEASIBLE / NO_PATH / GOAL_IN_COLLISION / ...
    solve_time_s: float

    held_object: Optional[str] = None
    grasp_target: Optional[str] = None   # the object being REACHED FOR (not yet held)
    target_supports: list = field(default_factory=list)
    phase_per_waypoint: list = field(default_factory=list)
    gripper_per_waypoint: list = field(default_factory=list)
    object_poses: dict = field(default_factory=dict)   # body -> [x,y,z,qw,qx,qy,qz]

    def n_waypoints(self) -> int:
        return len(self.waypoints)


@dataclass
class EpisodeArtifact:
    episode_id: str
    task: str
    model: str
    scene_seed: int
    context: str
    planner_seed: int
    config_hash: str
    actions: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def path(self) -> Path:
        return ARTIFACT_DIR / f"{self.episode_id}.json"

    def save(self) -> Path:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        p = self.path()
        p.write_text(json.dumps(asdict(self), default=_json_default))
        return p

    @staticmethod
    def load(path: Path | str) -> "EpisodeArtifact":
        d = json.loads(Path(path).read_text())
        acts = [ActionArtifact(**a) for a in d.pop("actions", [])]
        return EpisodeArtifact(actions=acts, **d)


def _json_default(o: Any):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def new_episode(task: str, model: str, scene_seed: int, context: str,
                planner_seed: int) -> EpisodeArtifact:
    eid = (f"{task}_{model}_{context}_s{scene_seed}_p{planner_seed}"
           f"_{int(time.time())}").replace("/", "-").replace(":", "-")
    return EpisodeArtifact(episode_id=eid, task=task, model=model, scene_seed=scene_seed,
                           context=context, planner_seed=planner_seed,
                           config_hash=config.config_hash())
