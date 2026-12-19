"""Shared staging points for explicit two-arm transfers."""

import numpy as np

from . import kinematics as ag
from . import tidy_scene as scene
from .controller import object_half_height

STAGING_POINT = (0.0, -0.05)

# Under real-planner execution, ONE fixed point is not enough (measured directly via a
# grid search over the whole reachable lens): green/yellow/purple collectively span
# nearly its whole Y-range, and the "clear of yellow" and "clear of purple" zones are
# ADJACENT with NO overlap -- whichever of the three is handed off FIRST needs the other
# two still out of the way, which no single fixed point can guarantee. These candidates
# span that lens (all reachable by both bases); `_pick_staging_point` empirically tries
# each against the objects ACTUALLY still present right now and uses the first clear
# one. This does NOT require moving any object's own tuned resting position.
# THE FIRST FIVE ALL SIT ON THE LINE x=0.0 AND VARY ONLY y, WHICH IS NOT ENOUGH.
# The grid occupies x in [-0.21, -0.03] and the grid-serving (left) arm is based at
# (-0.469, -0.019), so a staging spot at x=0 is BEHIND the grid from that arm's view. Once
# the grid fills up, the arm has to reach across it, and every one of the five is refused
# -- measured on colour seed 3 with five glasses placed: left arm BLOCKED on all five,
# so `_pick_staging_point` rejected the lot and fell back to candidate[0], the same fixed
# point. Symptom: a glass parked at staging can no longer be picked back OFF it
# (`neighbour_collision_avoided`, lifted=False), which cost the LAST placement on 3 of 5
# detailed seeds.
#
# A 7x7 grid search in that blocked state found the clear region is y >= +0.02, across
# every x tried. But x=0 spots in that band sit ON TOP of the glasses' own start
# positions (0.009-0.022 m from a glass, against ~0.033 m needed), so the usable spots are
# the +x ones. Worst-case clearance from any glass start position over all five benchmark
# seeds: (0.09,0.02) 0.063 m, (0.12,0.05) 0.059 m, (0.06,0.05) 0.038 m.
#
# APPENDED, NOT REORDERED: the original (0.0,-0.05) stays first, so every case where it
# already works behaves exactly as before -- it is the tuned, long-validated point, and
# the early handoffs (grid still empty) are fine there. The new entries only come into
# play when the chooser finds the old ones blocked, which is precisely the late-handoff
# case that was failing.
STAGING_CANDIDATES = ((0.0, -0.05), (0.0, -0.03), (0.0, -0.075), (0.0, -0.10), (0.0, -0.12),
                      (0.09, 0.02), (0.12, 0.05), (0.06, 0.05))


def pick_staging_point(model, data, plan, obj_name: str, half_height=None) -> tuple:
    """Empirically choose the first STAGING_CANDIDATES point with a collision-free
    approach for BOTH arms, given the objects actually present right now (`obj_name`
    itself excluded -- it hasn't moved yet at this point, and is about to be carried
    away from its own start position, so its CURRENT position isn't the one that
    matters here). Falls back to the first candidate if none test clear:
    pick_and_place's own descend-failure guard already handles that safely (a verified
    retreat, never a drop, an honest abort -- see its docstring).

    `half_height` overrides the controller's default glass half-height and must match
    whatever override the caller is about to pass to pick_and_place itself (e.g. the
    stacking task's blocks), or the computed grasp_z here won't match the real approach."""
    half_h = object_half_height(obj_name) if half_height is None else half_height
    grasp_z = scene.TABLE_TOP + half_h
    from .motion_planner import get_planner
    for xy in STAGING_CANDIDATES:
        target_xy = np.array(xy)
        clean = True
        for side in ("left", "right"):
            base_xy = model.body(f"{side}/base_link").pos[:2]
            approach = np.array([target_xy[0] - base_xy[0], target_xy[1] - base_xy[1], 0.0])
            target, R_d = ag.side_grasp_pose(target_xy, base_xy, grasp_z, approach)
            A = ag.arm_addrs(model, side)
            q, pe, oe = ag.robust_ik(model, plan, data.qpos.copy(), A, target, R_d,
                                     data.qpos[A["qadr"]].copy(), steps=1500,
                                     check_self_collision=True, avoid_roll_limit=True,
                                     n_fallback=10)
            if pe > 0.01 or oe > 0.10:
                clean = False
                break
            planner = get_planner(model, data, side)
            prev = set(planner.collision_policy.ignored_body_names)
            planner.collision_policy.set_ignored_bodies(prev | {obj_name})
            try:
                clean = bool(planner.is_valid_q(q))
            finally:
                planner.collision_policy.set_ignored_bodies(prev)
            if not clean:
                break
        if clean:
            return xy
    return STAGING_CANDIDATES[0]
