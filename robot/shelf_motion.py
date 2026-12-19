"""Ground a named shelf move into collision-checked approach and insertion phases."""

import numpy as np

from symbolic import Action
from . import kinematics as ik
from .actuation import ArmMotion, SimulationCheckpoint, weld_grasp, weld_release


def move_cylinder(model, data, ik_data, action: Action, source, destination, table_xy,
                  *, geometry, report, viewer=None):
    """Move a cylinder between a shelf slot and a shelf or table target."""
    name, side = action.object, action.arm
    scene = geometry
    size = scene.OBJECT_SIZE[name]
    radius, height = scene.SIZES[size]
    motion = ArmMotion(model, data, side, report.record, viewer)
    arm = motion.arm
    base = model.body(f"{side}/base_link").pos[:2]
    body = model.body(name).id
    position = data.xpos[body].copy()
    open_grip = ik.FINGER_OPEN if size == "big" else 0.030
    close_grip = radius - 0.004
    action_start = SimulationCheckpoint(model, data)

    def fail(phase, reason, feasible=False, rollback=True):
        if rollback:
            action_start.restore()
        return {"ok": False, "motion_feasible": feasible, "reason": reason,
                "failed_phase": phase, "planning_attempts": report.attempts}

    def leg(phase, target, rotation, grip, *, touching=False, carrying=False):
        start = motion.current_joints()
        goal, pe, oe = ik.full_ik(model, ik_data, data.qpos.copy(), arm,
                                   target, rotation, start, steps=1000)
        if pe >= 0.004 or oe >= 0.05:
            goal, pe, oe = ik.robust_ik(model, ik_data, data.qpos.copy(), arm,
                                        target, rotation, start, steps=1200, n_fallback=5,
                                        check_self_collision=True)
        if pe >= 0.008 or oe >= 0.08:
            report.fail_query(phase, "NO_IK")
            return False
        ignored = (name,) if touching and not carrying else ()
        result = motion.plan(phase, goal, start=start, ignored=ignored, carried=name if carrying else None)
        if not result.feasible:
            return False
        motion.follow(result, grip)
        motion.drive(goal, grip, 100)
        return True

    def slot_poses(slot, center):
        _, column, depth = slot
        stand, heading, _ = scene.standoff_xy(column, depth)
        outside = np.array([*stand, center[2]])
        _, rotation = ik.side_grasp_pose(center[:2], base, center[2], (*heading, 0.0))
        return outside, (outside + center) / 2, rotation

    if source is None:
        heading = position[:2] - base
        grasp, rotation = ik.side_grasp_pose(position[:2], base, position[2], (*heading, 0.0))
        grasp[2] += 0.004
        approach = (grasp - rotation[:, 0] * max(0.035, min(0.13, np.linalg.norm(heading) - 0.33))
                    + [0, 0, 0.070])
        lift = grasp + np.array([0, 0, 0.12])
        approach_legs = [("approach", approach), ("grasp", grasp)]
        lift_legs = [("lift", lift)]
    else:
        grasp = position + np.array([0, 0, 0.006])
        outside, mid, rotation = slot_poses(source, grasp)
        approach_legs = [("approach", outside), ("approach", mid), ("grasp", grasp)]
        lift_legs = [("extract", mid + [0, 0, 0.008]),
                     ("extract", outside + [0, 0, 0.008])]

    for phase, target in approach_legs:
        if not leg(phase, target, rotation, open_grip, touching=(phase == "grasp")):
            return fail(phase, "motion_infeasible")
    for grip in np.linspace(open_grip, close_grip, 5)[1:]:
        motion.drive(motion.current_joints(), grip, 80)
    if np.linalg.norm(data.xpos[body] - data.site_xpos[arm["site"]]) > radius + 0.014:
        return fail("grasp", "object_outside_gripper")
    fingers = {f"{side}/left_finger_link", f"{side}/right_finger_link"}
    contacts = set()
    for contact in data.contact[:data.ncon]:
        first, second = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
        if body in (first, second):
            contacts.add(model.body(second if first == body else first).name)
    if not fingers <= contacts:
        return fail("grasp", "object_not_gripped")
    weld = weld_grasp(model, data, side, name)
    if weld is None:
        return fail("grasp", "missing_grasp_constraint")

    for phase, target in lift_legs:
        if not leg(phase, target, rotation, close_grip, carrying=True):
            return fail(phase, "motion_infeasible")

    site = arm["site"]
    offset = data.site_xmat[site].reshape(3, 3).T @ (data.xpos[body] - data.site_xpos[site])
    if destination is None:
        rest = np.array([*table_xy, scene.TABLE_TOP + height / 2])
        heading = rest[:2] - base
        _, rotation = ik.side_grasp_pose(rest[:2], base, rest[2], (*heading, 0.0))
        released = rest + [0, 0, 0.009] - rotation @ offset
        outside = released + [0, 0, 0.11]
        place_legs = [("transport", outside)]
        retreat_legs = [outside]
    else:
        tier, column, depth = destination
        rest = np.array([*scene.slot_xy(column, depth), scene.tier_floor_z(tier) + height / 2])
        raised = rest + [0, 0, 0.019]
        outside, mid, rotation = slot_poses(destination, raised)
        if size == "small" and depth == "front":
            raised += 0.006 * rotation[:, 0]
        released = raised - rotation @ offset
        place_legs = [("transport", outside + [0, 0, 0.065]), ("approach_slot", outside),
                      ("insert", mid), ("insert", released)]
        retreat_legs = [mid, outside]

    for phase, target in place_legs:
        if not leg(phase, target, rotation, close_grip, carrying=True):
            return fail(phase, "motion_infeasible")
    if destination is None and not any(leg("descend", released + [0, 0, lift], rotation,
                                               close_grip, carrying=True)
                                       for lift in (0.0, 0.018, 0.033, 0.048)):
        return fail("descend", "motion_infeasible")
    weld_release(model, data, weld)
    motion.drive(motion.current_joints(), open_grip, 160)
    for target in retreat_legs:
        if not leg("retreat", target, rotation, open_grip):
            return fail("retreat", "motion_infeasible")
    if side == "right":
        goal = model.key("neutral_pose").qpos[arm["qadr"]]
        result = motion.plan("park", goal)
        if not result.feasible:
            return fail("park", "motion_infeasible")
        motion.follow(result, open_grip)
    motion.drive(motion.current_joints(), open_grip, 220)
    position = data.xpos[body]
    ok = bool(np.linalg.norm(position[:2] - rest[:2]) < 0.035
              and abs(position[2] - rest[2]) < 0.024 and data.xmat[body][8] > 0.90)
    if not ok:
        return fail("release", "object_not_seated", feasible=True, rollback=False)
    return {"ok": True, "motion_feasible": True, "reason": None,
            "planning_attempts": report.attempts}
