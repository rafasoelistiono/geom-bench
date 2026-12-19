"""Metric C -- CLEARANCE: how much daylight the arm keeps from everything else.

Task-plan-attributable because the plan AUTHORS THE OBSTACLE FIELD. A plan that scatters
objects into buffer positions forces every later motion through tighter gaps; a plan that
clears its own path does not. The motion planner is identical across models, so the clutter
it must navigate is the model's doing.

THE EXCLUSION SET IS THE WHOLE METRIC. The gripper is *supposed* to be at zero distance from
the object it is holding, and from the shelf slot it is inserting into. Without exclusions,
minimum clearance is ~0 for every plan and the metric is worthless -- it would report that
every model is equally terrible, which reads as "no signal" rather than "broken measurement".
So the exclusions are an explicit, testable function of (phase, held object, targets).

CENSORING. `mj_geomDistance` caps its search at `distmax` and returns exactly that when
nothing is closer. Those are RIGHT-CENSORED observations, not measurements of `distmax`.
Averaging them as if exact biases the mean toward the cap, so `censored_fraction` is
reported and the caller is expected to look at it.
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

import numpy as np

from . import config
from .artifacts import ActionArtifact

# phases during which the arm is legitimately in contact with a target support
_TOUCHING_TARGET = {"approach", "descend", "release", "insert"}
# phases during which the held object is legitimately inside the gripper
_HOLDING = {"lift", "transport", "descend", "release", "insert", "retreat"}
# phases during which the gripper is legitimately AROUND an object it does not yet hold
_REACHING = {"approach", "descend", "grasp", "retreat"}


def excluded_bodies(a: ActionArtifact, phase: str) -> set[str]:
    """Bodies that must NOT count against clearance at this phase.

    Explicit and testable on purpose -- this function decides whether the metric measures
    anything at all.

    WHY `grasp_target` IS SEPARATE FROM `held_object`. On an approach leg nothing is held
    yet, so `held_object` is None and the object being reached for counts as an obstacle.
    The ALOHA finger link is a MESH whose convex hull has a 67 mm half-extent, so a gripper
    positioned around a 25 mm glass reports roughly -20 mm -- every pick in every episode.
    Measured on a verification run: all 18 negative minima were a finger against exactly the
    action's own target, at every waypoint of the leg rather than only at the end.

    THE COST, STATED. Excluding the target for the whole leg means an arm that ploughs
    THROUGH its own target on the way in is not counted. That is a real blind spot. It is
    accepted because the alternative is a metric pinned negative for every plan, which
    reports "all models are equally terrible" -- indistinguishable from no signal at all.
    Contact with everything the plan is NOT manipulating is still fully measured, and that
    is what the metric is actually about: the plan authors the obstacle field.
    """
    out: set[str] = set()
    if a.held_object and phase in _HOLDING:
        out.add(a.held_object)
    if getattr(a, "grasp_target", None) and phase in _REACHING:
        out.add(a.grasp_target)
    if phase in _TOUCHING_TARGET:
        out.update(a.target_supports or [])
    return out


def waypoint_clearance(q: np.ndarray, exclude: set[str], probe: Callable) -> float:
    """Smallest distance from any arm geom to any non-excluded body at configuration `q`.

    `probe(q, exclude) -> float` is injected so this module never imports MuJoCo: the caller
    supplies a closure holding (model, data) and the arm/environment geom sets. That keeps
    clearance unit-testable against analytic geometry with no simulator in the loop.
    """
    return float(probe(q, exclude))


def action_clearance(a: ActionArtifact, probe: Callable,
                     distmax: float = config.CLEARANCE_DISTMAX,
                     low_thresh: float = config.CLEARANCE_LOW_THRESH) -> dict:
    """Clearance statistics over one planned motion."""
    wp = np.asarray(a.waypoints, float)
    if wp.ndim != 2 or len(wp) == 0:
        return {"mean": None, "min": None, "frac_below_thresh": None,
                "censored_fraction": None, "n": 0}

    phases = (a.phase_per_waypoint if len(a.phase_per_waypoint) == len(wp)
              else ["unknown"] * len(wp))

    vals = []
    for q, ph in zip(wp, phases):
        vals.append(waypoint_clearance(q, excluded_bodies(a, ph), probe))
    v = np.asarray(vals, float)

    censored = v >= distmax - 1e-9
    # The mean is over UNCENSORED samples: a censored value is "at least distmax", and
    # folding it in as exactly distmax pulls the mean up toward the cap.
    free = v[~censored]
    return {
        "mean": float(free.mean()) if free.size else None,
        "min": float(v.min()),
        "frac_below_thresh": float((v < low_thresh).mean()),
        "censored_fraction": float(censored.mean()),
        "n": int(v.size),
    }


def episode_clearance(actions: Iterable[ActionArtifact], probe: Callable,
                      apply_poses: Optional[Callable[[ActionArtifact], None]] = None) -> dict:
    """Clearance over a whole episode.

    `apply_poses(action)` moves the scene to the state that action was planned in, and is
    called before each action is measured. Omitting it measures every action against the
    initial layout -- objects the plan already relocated stay where they started, so the arm
    is scored against obstacles that are not there and paths that were collision-checked
    come back with NEGATIVE distances. That is the observable signature of the bug: a
    collision-free plan cannot penetrate anything.
    """
    per_action, mins, below, censored, uncensored_means = [], [], [], [], []
    for a in actions:
        if apply_poses is not None:
            apply_poses(a)
        s = action_clearance(a, probe)
        per_action.append(s)
        if s["min"] is not None:
            mins.append(s["min"])
            below.append(s["frac_below_thresh"])
            censored.append(s["censored_fraction"])
            if s["mean"] is not None:
                uncensored_means.append(s["mean"])
    return {
        "mean": float(np.mean(uncensored_means)) if uncensored_means else None,
        "min": float(np.min(mins)) if mins else None,
        "frac_below_thresh": float(np.mean(below)) if below else None,
        "censored_fraction": float(np.mean(censored)) if censored else None,
        "per_action_mean": [s["mean"] for s in per_action],
    }


# --------------------------------------------------------------------------- #
# MuJoCo probe
# --------------------------------------------------------------------------- #
def make_mujoco_probe(model, data, arm_geoms: list[int], env_geoms: list[int],
                      geom_body: dict[int, str], qadr: list[int],
                      distmax: float = config.CLEARANCE_DISTMAX,
                      broadphase_pad: float = 0.05) -> Callable:
    """Build `probe(q, exclude) -> float` over a live MuJoCo model.

    Writes `q` into qpos, runs kinematics only (no dynamics -- clearance is a property of
    the configuration, and stepping would let gravity move things), then takes the smallest
    `mj_geomDistance` over the active pairs.

    A cheap AABB gate skips pairs that cannot possibly be within `distmax`, because the
    exact call is the expensive part and most pairs are far apart.
    """
    import mujoco

    def probe(q, exclude: set[str]) -> float:
        data.qpos[qadr] = q
        mujoco.mj_kinematics(model, data)

        best = distmax
        for ga in arm_geoms:
            pa = data.geom_xpos[ga]
            for ge in env_geoms:
                if geom_body.get(ge) in exclude:
                    continue
                # broadphase: centre distance minus generous radii
                if np.linalg.norm(pa - data.geom_xpos[ge]) > distmax + broadphase_pad:
                    continue
                d = mujoco.mj_geomDistance(model, data, ga, ge, distmax, None)

                # REJECT PROVABLY IMPOSSIBLE READINGS. mj_geomDistance's convex solver can
                # fail to converge on a MESH-vs-BOX pair and return exactly 0.0 for geoms
                # that are nowhere near each other. Measured on a synthetic sweep: 1 in 160
                # waypoints reported 0.0 mm for a shoulder link whose geom centre never
                # moved and sat 556 mm from the wall, with bounding radii summing to 261 mm
                # -- so the true surface distance was at least 295 mm.
                #
                # One such reading pins an entire action's MINIMUM at zero, which is how
                # this reached the benchmark unnoticed. The test below can only ever reject
                # a reading that is geometrically impossible: two convex bodies cannot touch
                # while their centres are further apart than their bounding spheres.
                if d <= 0.0:
                    centre_gap = float(np.linalg.norm(data.geom_xpos[ga]
                                                      - data.geom_xpos[ge]))
                    if centre_gap > model.geom_rbound[ga] + model.geom_rbound[ge]:
                        continue

                if d < best:
                    best = d
                    if best <= 0.0:      # penetrating; cannot get smaller in a useful sense
                        return float(best)
        return float(best)

    return probe


def make_pose_applier(model, data) -> tuple[Callable, set]:
    """Build `apply(action) -> int` that moves free bodies to that action's recorded poses.

    Returns the applier and the set of body names it CAN move (those with a free joint).
    The caller is expected to check coverage: an `object_poses` dict whose names do not
    match the model -- wrong scene, renamed bodies, empty capture -- would otherwise be
    skipped silently and leave every action measured against the initial layout, which is
    precisely the failure this function exists to remove.

    Only free-jointed bodies are settable. Everything else (arm links, table, walls) is
    either derived from the qpos the probe already writes, or static.
    """
    import mujoco

    adr: dict[str, int] = {}
    for b in range(model.nbody):
        name = model.body(b).name or ""
        if not name:
            continue
        if model.body_jntnum[b] == 1:
            j = int(model.body_jntadr[b])
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                adr[name] = int(model.jnt_qposadr[j])

    def apply(a: ActionArtifact) -> int:
        poses = getattr(a, "object_poses", None) or {}
        n = 0
        for name, p in poses.items():
            i = adr.get(name)
            if i is None or len(p) < 7:
                continue
            data.qpos[i:i + 7] = p      # [x y z qw qx qy qz] -- MuJoCo free-joint order
            n += 1
        # No mj_forward here: the probe writes the arm qpos and runs mj_kinematics right
        # after, which propagates these too. Doing it twice only costs time.
        return n

    return apply, set(adr)
