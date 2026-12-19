"""Measure motion queries and planned paths against the live scene."""

from statistics import mean

import mujoco
import numpy as np

from .artifacts import ActionArtifact
from .clearance import make_mujoco_probe
from .length import action_length, cartesian_length
from .sparc import action_sparc
from robot.kinematics import arm_addrs


class MotionReport:
    def __init__(self, model, live_data):
        self.model = model
        self.live_data = live_data
        self.probe_data = mujoco.MjData(model)

    def start(self, action):
        self.action = action
        self.support = None
        self.attempts = []

    def reject(self, reason):
        return {"ok": False, "motion_feasible": False, "reason": reason,
                "failed_phase": "precheck", "planning_attempts": self.attempts}

    def fail_query(self, phase, status):
        self.attempts.append({"phase": phase, "status": status})

    def record(self, phase, result, start, goal, ignored):
        entry = {"phase": phase, "status": result.status.value, "start_joint": start.tolist(),
                 "goal_joint": goal.tolist(), "seconds": result.planning_time_s}
        if result.reason:
            entry["reason"] = result.reason
        if result.feasible:
            exempt = set(ignored)
            carried = result.meta.get("carried_body")
            if carried:
                exempt.add(carried)
            entry.update(self.measure(phase, result.trajectory, exempt))
        self.attempts.append(entry)

    def measure(self, phase, path, ignored):
        side = self.action.arm
        arm = arm_addrs(self.model, side)
        arm_geoms, obstacles, geom_body = [], [], {}
        for geom in range(self.model.ngeom):
            if not (self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]):
                continue
            body = self.model.body(self.model.geom_bodyid[geom]).name
            geom_body[geom] = body
            if body.startswith(f"{side}/"):
                arm_geoms.append(geom)
            elif body != "world":
                obstacles.append(geom)

        self.probe_data.qpos[:] = self.live_data.qpos
        mujoco.mj_kinematics(self.model, self.probe_data)
        probe = make_mujoco_probe(self.model, self.probe_data, arm_geoms, obstacles, geom_body, arm["qadr"])
        exclusions = set(ignored)
        if self.support and phase in ("descend", "retreat"):
            exclusions.add(self.support)
        if phase == "retreat":
            exclusions.add(self.action.object)

        def fk(joint):
            self.probe_data.qpos[arm["qadr"]] = joint
            mujoco.mj_kinematics(self.model, self.probe_data)
            return self.probe_data.site_xpos[arm["site"]].copy()

        clearance = [probe(joint, exclusions) for joint in path]
        artifact = ActionArtifact(
            action_index=0, action_str=self.action.object, arm=side, planner_seed=0,
            waypoints=path.tolist(), q_start=[], q_goal=[], length_raw=0.0,
            length_simplified=0.0, planner_status="FEASIBLE", solve_time_s=0.0,
        )
        limits = np.ones(path.shape[1])
        smoothness = action_sparc(artifact, fk, 2 * limits, 4 * limits)
        return {"waypoints": artifact.waypoints,
                "joint_length_rad": action_length(artifact),
                "tcp_length_m": cartesian_length(artifact, fk),
                "clearance_mean_m": mean(clearance), "clearance_min_m": min(clearance),
                "sparc": smoothness["sparc"], "sparc_backend": smoothness["backend"]}


def summarize_motion(outcomes):
    """Aggregate recorded queries without consulting or mutating the simulation."""
    queries = [(outcome["action"]["arm"], query) for outcome in outcomes
               for query in outcome["planning_attempts"]]
    paths = [(arm, query) for arm, query in queries if query["status"] == "FEASIBLE"]
    feasible_actions = sum(outcome["motion_feasible"] for outcome in outcomes)
    arm_clearance = []
    for arm in ("left", "right"):
        segments = [query for side, query in paths if side == arm]
        waypoint_count = sum(len(query["waypoints"]) for query in segments)
        if waypoint_count:
            weighted_total = sum(query["clearance_mean_m"] * len(query["waypoints"]) for query in segments)
            arm_clearance.append(weighted_total / waypoint_count)

    sparc = [path["sparc"] for _, path in paths if path["sparc"] is not None]
    return {
        "planner": "OMPL RRTConnect",
        "feasible_actions": feasible_actions,
        "all_actions_feasible": feasible_actions == len(outcomes) if outcomes else None,
        "motion_plan_existence": feasible_actions / len(outcomes) if outcomes else None,
        "planning_attempts": len(queries),
        "failure_attempt_ratio": (len(queries) - len(paths)) / len(queries) if queries else None,
        "joint_length_rad": sum(path["joint_length_rad"] for _, path in paths),
        "tcp_length_m": sum(path["tcp_length_m"] for _, path in paths),
        "clearance_mean_m": mean(arm_clearance) if arm_clearance else None,
        "clearance_min_m": min((path["clearance_min_m"] for _, path in paths), default=None),
        "sparc_mean": mean(sparc) if sparc else None,
        "sparc_worst": min(sparc, default=None),
    }
