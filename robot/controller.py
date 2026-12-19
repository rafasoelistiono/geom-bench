"""IK, grasping and OMPL path execution for a single symbolic action."""

import mujoco
import numpy as np

from . import tidy_scene as ad
from . import kinematics as ag
from .actuation import ArmMotion, SimulationCheckpoint, weld_grasp, weld_release

TABLE_TOP = ad.TABLE_TOP

PREGRASP_BACKOFF = 0.13
PREGRASP_MIN_R = 0.34

DRIVE_CLEARANCE = 0.02        # m the executed arm keeps from every obstacle (absorbs lag)
def cell_target_xyz(cell, obj_half_height: float) -> np.ndarray:
    """Resolve a grid label, table point, or elevated stack target to world XYZ."""
    if not isinstance(cell, str) and len(cell) == 3:
        return np.array([float(v) for v in cell])
    x, y = ad.cell_xyz(cell) if isinstance(cell, str) else cell
    return np.array([x, y, TABLE_TOP + obj_half_height])

def object_half_height(name: str) -> float:  # noqa: ARG001
    return ad.CYL_H / 2   # every object is a glass now

def carried_env_collision(model: mujoco.MjModel, data: mujoco.MjData, obj_name: str, side: str,
                          ignore: tuple = ()) -> str | None:
    """Name of the FIRST environment body the carried object is penetrating, or None. The
    weld makes the carry rigid, but the object keeps its collision geom -- so driving it
    through an obstacle is a genuine geometric failure (item 2.2). The arm that carries it,
    the table, and any `ignore` bodies (the intended support/target) are not collisions."""
    skip_prefix = (f"{side}/",)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        b1, b2 = model.body(g1).name, model.body(g2).name
        if obj_name not in (b1, b2):
            continue
        other = b2 if b1 == obj_name else b1
        if other in ignore or other.startswith(skip_prefix) or other in ("table", "world"):
            continue
        if c.dist < -1e-4:                       # real penetration, not a graze
            return other
    return None

def pick_and_place(model, data, plan, side: str, obj_name: str, cell,
                   already_placed=(), *, report, park_after=False, viewer=None,
                   half_height: float | None = None,
                   finger_closed: float | None = None,
                   max_approach_z: float | None = None,
                   post_open_settle: int = 500, finger_open_steps: int = 4,
                   recentre_tol: float | None = None,
                   support_up_axis=None,
                   descend_settle_per_wp: int | None = None,
                   avoid_objects=()) -> dict:
    """Execute exactly one pick-and-place using the named arm."""
    motion = ArmMotion(model, data, side, report.record, viewer)
    phase = "approach"
    action_start = SimulationCheckpoint(model, data)
    weld_id = None

    def abort(reason, feasible=False, rollback=True):
        if rollback:
            action_start.restore()
        return {"ok": False, "motion_feasible": feasible,
                "reason": reason, "failed_phase": phase}

    A = motion.arm
    base_xy = model.body(f"{side}/base_link").pos[:2]
    ob = model.body(obj_name)
    obj_xy = data.xpos[ob.id][:2].copy()
    half_h = object_half_height(obj_name) if half_height is None else half_height
    grasp_z = TABLE_TOP + half_h
    fc = ag.FINGER_CLOSED if finger_closed is None else finger_closed

    approach = np.array([obj_xy[0] - base_xy[0], obj_xy[1] - base_xy[1], 0.0])
    approach_unit = approach / np.linalg.norm(approach)
    target, R_d = ag.side_grasp_pose(obj_xy, base_xy, grasp_z, approach)
    q_seed = data.qpos[A["qadr"]].copy()
    q, _, _ = ag.solve_side_ik(model, plan, data.qpos.copy(), A, target, R_d, q_seed)

    def _pose(names):
        return {n: (data.xpos[model.body(n).id].copy(),
                   data.xmat[model.body(n).id].reshape(3, 3)[:, 2].copy()) for n in names}

    def _disturbed(before, names, xy_tol=0.004, up_tol=0.02):
        """True if any of `names` moved (xy) or tipped (up-axis dot vs before) beyond
        tolerance since `before` was captured -- the GROUND-TRUTH check: did the arm
        actually touch it, regardless of what a kinematic collision PREDICTION said."""
        for n in names:
            p0, up0 = before[n]
            p1 = data.xpos[model.body(n).id]
            if float(np.linalg.norm(p1[:2] - p0[:2])) > xy_tol:
                return True
            up1 = data.xmat[model.body(n).id].reshape(3, 3)[:, 2]
            if abs(float(up0 @ up1) - 1.0) > up_tol:
                return True
        return False

    def _plan_execute(goal_q, grip, carried=None, avoid=(), baseline=None, settle_per_wp=None):
        ignored = [carried] if carried else []
        for clearance in (DRIVE_CLEARANCE, 0.0):
            result = motion.plan(phase, goal_q, ignored=ignored, clearance=clearance,
                                 carried=carried if weld_id is not None else None)
            if not result.feasible:
                continue
            move_start = SimulationCheckpoint(model, data)
            motion.follow(result, grip, settle_per_wp)
            hit = carried_env_collision(model, data, carried, side, ignore=tuple(already_placed)) if carried else None
            if hit or (avoid and _disturbed(baseline, avoid)):
                move_start.restore()
                continue
            return True
        return False

    def ik_failed():
        report.fail_query(phase, "NO_IK")

    def _safe_plan(t, R, grip, avoid, baseline, seed=None, carried=None):
        """Stay on the current IK branch when planning a short adjustment."""
        seed = data.qpos[A["qadr"]].copy() if seed is None else seed
        qc, pe, oe = ag.full_ik(model, plan, data.qpos.copy(), A, t, R, seed, steps=1500)
        if pe >= 0.01 or oe >= 0.10:
            ik_failed()
            return None, False
        if _plan_execute(qc, grip, carried=carried,
                                                     avoid=avoid, baseline=baseline):
            return qc, True
        return None, False

    z_before = float(data.xpos[ob.id][2])

    r_t = float(np.hypot(target[0] - base_xy[0], target[1] - base_xy[1]))
    backoff = max(0.0, min(PREGRASP_BACKOFF, r_t - PREGRASP_MIN_R))
    obstacles = tuple(o for o in avoid_objects if o != obj_name)
    approach_bodies = (*obstacles, obj_name)
    # A close target limits horizontal backoff, so try clearing it from higher up.
    for rise in (0.06, 0.0, 0.09):
        pregrasp = target - approach_unit * backoff + [0, 0, rise]
        qpre, pe_pre, oe_pre = ag.solve_side_ik(model, plan, data.qpos.copy(), A, pregrasp, R_d, q,
                                               check_self_collision=True)
        if pe_pre >= 0.01 or oe_pre >= 0.10:
            ik_failed()
        elif _plan_execute(qpre, ag.FINGER_OPEN, avoid=approach_bodies,
                           baseline=_pose(approach_bodies)):
            break
    else:
        return abort("pregrasp_infeasible")
    q_cur = qpre
    avoid_now = obstacles
    avoid_baseline = _pose(obstacles)
    phase = "grasp"
    q_grasp_goal, pe_g, oe_g = ag.full_ik(model, plan, data.qpos.copy(), A, target, R_d,
                                         data.qpos[A["qadr"]].copy(), steps=1500)
    if pe_g >= 0.01 or oe_g >= 0.10:
        ik_failed()
    if pe_g < 0.01 and oe_g < 0.10:
        _plan_execute(q_grasp_goal, ag.FINGER_OPEN, carried=obj_name,
                      avoid=avoid_now, baseline=avoid_baseline)

    aborted = False
    RECENTRE_LIFT = 0.06
    for _pass in range(4):
        live_xy = data.xpos[ob.id][:2].copy()
        above, R_hi = ag.side_grasp_pose(live_xy, base_xy, grasp_z + RECENTRE_LIFT, approach)
        q_hi, hi_ok = _safe_plan(above, R_hi, ag.FINGER_OPEN, avoid_now, avoid_baseline)
        if not hi_ok:
            aborted = True
            break
        target, R_d = ag.side_grasp_pose(live_xy, base_xy, grasp_z, approach)
        q_cur, d_ok = _safe_plan(target, R_d, ag.FINGER_OPEN, avoid_now, avoid_baseline,
                                 seed=q_hi, carried=obj_name)
        if not d_ok:
            aborted = True
            break
        lat = float((data.xpos[ob.id] - data.site_xpos[A["site"]]) @ R_d[:, 1])
        if abs(lat) < 0.002:
            break
    if aborted:
        return abort("grasp_infeasible")

    phase = "lift"
    for grip in np.linspace(ag.FINGER_OPEN, fc, 6)[1:]:
        motion.drive(q_cur, grip, 120)
    lifted_ok = False

    target_xyz = cell_target_xyz(cell, half_h)
    place_approach = np.array([target_xyz[0] - base_xy[0], target_xyz[1] - base_xy[1], 0.0])
    _, R_place = ag.side_grasp_pose(target_xyz[:2], base_xy, target_xyz[2], place_approach,
                                    up_axis=support_up_axis)

    lift_ok = False
    for xy_blend in (0.0, 0.3, 0.6):
        lift_xy = target[:2] + (target_xyz[:2] - target[:2]) * xy_blend
        lift_goal_xyz = np.array([lift_xy[0], lift_xy[1], target[2] + 0.15])
        q_lift_goal, pe_l, oe_l = ag.full_ik(model, plan, data.qpos.copy(), A, lift_goal_xyz, R_d,
                                            q_cur, steps=1500)
        if pe_l >= 0.01 or oe_l >= 0.10:
            ik_failed()
            continue
        if _plan_execute(q_lift_goal, fc, carried=obj_name,
                                                         avoid=avoid_now, baseline=avoid_baseline):
            lift_ok = True
            break
    if not lift_ok:
        return abort("lift_infeasible")
    z_lifted = float(data.xpos[ob.id][2])
    lifted_ok = (z_lifted - z_before) > 0.08

    if not lifted_ok:
        return abort("object_not_lifted")
    weld_id = weld_grasp(model, data, side, obj_name)
    phase = "transport"

    above_z = target_xyz[2] + 0.18
    if max_approach_z is not None:
        above_z = min(above_z, max_approach_z)
    above_target = np.array([target_xyz[0], target_xyz[1], above_z])
    q_above_goal, pe, oe = ag.robust_ik(model, plan, data.qpos.copy(), A, above_target, R_place,
                                       q_cur, steps=3000, check_self_collision=True,
                                       avoid_roll_limit=True)
    if pe >= 0.01 or oe >= 0.10:
        ik_failed()
        return abort("transport_no_ik")
    if not _plan_execute(q_above_goal, fc, carried=obj_name, avoid=avoid_now, baseline=avoid_baseline):
        return abort("transport_infeasible")
    phase = "descend"

    release_z, q_release = ag.lowest_clean_release_z(model, plan, data.qpos.copy(), A,
                                                    target_xyz[:2], base_xy, target_xyz[2], q_cur)
    descend_target = np.array([target_xyz[0], target_xyz[1], release_z])
    if q_release is None:   # nothing clean found in range -- solve at the resting pose anyway
        q_release, _, _ = ag.robust_ik(model, plan, data.qpos.copy(), A, descend_target, R_place, q_cur,
                                       steps=3000, check_self_collision=True, avoid_roll_limit=True,
                                       n_fallback=20)
    descend_ok = _plan_execute(q_release, fc, carried=obj_name, avoid=avoid_now, baseline=avoid_baseline,
                               settle_per_wp=descend_settle_per_wp)
    for extra in (0.02, 0.04, 0.06):
        if descend_ok:
            break
        alt_target = np.array([target_xyz[0], target_xyz[1], release_z + extra])
        q_alt, pe_a, oe_a = ag.robust_ik(model, plan, data.qpos.copy(), A, alt_target, R_place, q_cur,
                                        steps=3000, check_self_collision=True, avoid_roll_limit=True,
                                        n_fallback=20)
        if pe_a >= 0.01 or oe_a >= 0.10:
            ik_failed()
        else:
            descend_ok = _plan_execute(q_alt, fc, carried=obj_name, avoid=avoid_now,
                                       baseline=avoid_baseline, settle_per_wp=descend_settle_per_wp)
            if descend_ok:
                q_release = q_alt

    if not descend_ok:
        return abort("descend_infeasible")
    q_cur = q_release
    if recentre_tol is not None:
        obj_xy_now = data.xpos[ob.id][:2].copy()
        recentre_err = float(np.linalg.norm(obj_xy_now - target_xyz[:2]))
        if recentre_err > recentre_tol:
            delta = target_xyz[:2] - obj_xy_now
            site_now = data.site_xpos[A["site"]].copy()
            corrected_target = np.array([site_now[0] + delta[0], site_now[1] + delta[1], site_now[2]])
            q_correct, pe_c, oe_c = ag.full_ik(model, plan, data.qpos.copy(), A, corrected_target,
                                               R_place, q_cur, steps=2000)
            if pe_c < 0.01 and oe_c < 0.10 and _plan_execute(
                    q_correct, fc, carried=obj_name, avoid=avoid_now, baseline=avoid_baseline,
                    settle_per_wp=descend_settle_per_wp):
                q_cur = q_correct
    motion.drive(q_cur, fc, 600)
    weld_release(model, data, weld_id)
    weld_id = None
    for grip in np.linspace(fc, ag.FINGER_OPEN, finger_open_steps)[1:]:
        motion.drive(q_cur, grip, 150)
    motion.drive(q_cur, ag.FINGER_OPEN, post_open_settle)
    phase = "retreat"
    retreat = np.array([target_xyz[0], target_xyz[1], above_z])   # same cap as the approach
    retreat_avoid = [obj_name, *already_placed]
    retreat_baseline = _pose(retreat_avoid)
    q_retreat_goal, pe_r, oe_r = ag.robust_ik(model, plan, data.qpos.copy(), A, retreat, R_place, q_cur,
                                        steps=3000, check_self_collision=True, avoid_roll_limit=True,
                                        avoid_body=retreat_avoid, n_fallback=20)
    retreat_ok = False
    if pe_r >= 0.01 or oe_r >= 0.10:
        ik_failed()
    else:
        retreat_ok = _plan_execute(q_retreat_goal, ag.FINGER_OPEN, avoid=retreat_avoid,
                                   baseline=retreat_baseline)
    if not retreat_ok:
        # A short outward leg gives the open fingers room around a newly placed object.
        position = data.site_xpos[A["site"]].copy()
        backed_off = position - 0.045 * R_place[:, 0] + [0, 0, 0.018]
        _, clear = _safe_plan(backed_off, R_place, ag.FINGER_OPEN, retreat_avoid, retreat_baseline)
        if not clear:
            return abort("retreat_infeasible", rollback=False)
    if park_after:
        phase = "park"
        keyframe = model.key("neutral_pose").id
        neutral_q = model.key_qpos[keyframe][A["qadr"]]
        if not _plan_execute(neutral_q, ag.FINGER_OPEN, avoid=retreat_avoid,
                             baseline=_pose(retreat_avoid)):
            return abort("park_infeasible", rollback=False)
    final_xy = data.xpos[ob.id][:2].copy()
    placed_err = float(np.linalg.norm(final_xy - target_xyz[:2]))
    placed_ok = placed_err < 0.06
    up_dot = float(data.xmat[ob.id].reshape(3, 3)[:, 2] @ np.array([0.0, 0.0, 1.0]))
    standing_ok = up_dot > 0.9
    ok = bool(placed_ok and standing_ok)
    return {"ok": ok, "motion_feasible": True, "reason": None if ok else "object_not_placed_upright",
            "placed_error_m": placed_err}
