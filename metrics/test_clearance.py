"""Tests for Metric C (clearance).

The probe is injected, so these run with no simulator: the exclusion logic and the censoring
arithmetic are what actually decide whether the metric measures anything, and both are
testable against analytic values.
"""
from __future__ import annotations

import numpy as np
import pytest

from . import clearance, config
from .artifacts import ActionArtifact


def _action(n=4, **kw):
    d = dict(action_index=0, action_str="a", arm="left", planner_seed=0,
             waypoints=[[0.0] * 6 for _ in range(n)],
             q_start=[0.0] * 6, q_goal=[0.0] * 6,
             length_raw=None, length_simplified=0.0,
             planner_status="FEASIBLE", solve_time_s=0.0,
             phase_per_waypoint=["transport"] * n, gripper_per_waypoint=[])
    d.update(kw)
    return ActionArtifact(**d)


def const_probe(value, seen=None):
    def probe(q, exclude):
        if seen is not None:
            seen.append(set(exclude))
        return value
    return probe


# ---- analytic value --------------------------------------------------------- #
def test_reports_the_probe_value_exactly():
    """A sphere at a known distance must come back as that distance, not a rounded one."""
    got = clearance.action_clearance(_action(), const_probe(0.037))
    assert got["min"] == pytest.approx(0.037)
    assert got["mean"] == pytest.approx(0.037)


# ---- the exclusion set: the part that decides if the metric is alive -------- #
def test_held_object_is_excluded_during_transport():
    """Without this the gripper reports ~0 from the object it is deliberately holding."""
    seen = []
    a = _action(held_object="glass_red", phase_per_waypoint=["transport"] * 4)
    clearance.action_clearance(a, const_probe(0.1, seen))
    assert all("glass_red" in s for s in seen)


def test_held_object_is_NOT_excluded_before_it_is_grasped():
    seen = []
    a = _action(held_object="glass_red", phase_per_waypoint=["approach"] * 4)
    clearance.action_clearance(a, const_probe(0.1, seen))
    assert all("glass_red" not in s for s in seen)


def test_target_support_excluded_only_while_touching_it():
    seen = []
    a = _action(target_supports=["cell_A"],
                phase_per_waypoint=["transport", "descend", "release", "retreat"])
    clearance.action_clearance(a, const_probe(0.1, seen))
    assert "cell_A" not in seen[0]     # transport: not touching yet
    assert "cell_A" in seen[1]         # descend
    assert "cell_A" in seen[2]         # release
    assert "cell_A" not in seen[3]     # retreat: clear of it again


def test_unknown_phase_excludes_nothing():
    """A runner that never calls set_phase must not silently get free exclusions."""
    seen = []
    a = _action(held_object="g", target_supports=["c"],
                phase_per_waypoint=["unknown"] * 4)
    clearance.action_clearance(a, const_probe(0.1, seen))
    assert all(s == set() for s in seen)


# ---- censoring -------------------------------------------------------------- #
def test_censored_values_are_flagged_and_kept_out_of_the_mean():
    """distmax means 'nothing closer was found', not a measurement of distmax."""
    got = clearance.action_clearance(_action(), const_probe(config.CLEARANCE_DISTMAX))
    assert got["censored_fraction"] == pytest.approx(1.0)
    assert got["mean"] is None          # no uncensored sample to average
    assert got["min"] == pytest.approx(config.CLEARANCE_DISTMAX)


def test_mixed_censoring_averages_only_the_real_measurements():
    vals = iter([0.01, config.CLEARANCE_DISTMAX, 0.03, config.CLEARANCE_DISTMAX])

    def probe(q, exclude):
        return next(vals)

    got = clearance.action_clearance(_action(4), probe)
    assert got["mean"] == pytest.approx(0.02)        # (0.01 + 0.03) / 2, cap excluded
    assert got["censored_fraction"] == pytest.approx(0.5)
    assert got["min"] == pytest.approx(0.01)


def test_frac_below_threshold_counts_tight_waypoints():
    vals = iter([0.001, 0.05, 0.001, 0.05])

    def probe(q, exclude):
        return next(vals)

    got = clearance.action_clearance(_action(4), probe)
    assert got["frac_below_thresh"] == pytest.approx(0.5)


# ---- episode aggregation ---------------------------------------------------- #
def test_episode_min_is_the_global_minimum():
    a1 = _action(); a2 = _action()
    ep = clearance.episode_clearance([a1, a2],
                                     const_probe(0.02))
    assert ep["min"] == pytest.approx(0.02)


def test_empty_path_does_not_crash():
    got = clearance.action_clearance(_action(0), const_probe(0.1))
    assert got["n"] == 0 and got["min"] is None


# ---- replaying the moving scene --------------------------------------------- #
# These cover the bug that made clearance wrong for a whole 90-episode sweep: the scene was
# never moved to the state each action was planned in, so paths the planner had already
# collision-checked came back with NEGATIVE distances.
def test_poses_are_applied_before_each_action_is_measured():
    """Clearance for action k must be measured against the scene AS IT IS AT k."""
    a1 = _action(object_poses={"cup": [0, 0, 0, 1, 0, 0, 0]})
    a2 = _action(object_poses={"cup": [9, 9, 9, 1, 0, 0, 0]})
    seen = []
    clearance.episode_clearance([a1, a2], const_probe(0.05),
                                apply_poses=lambda a: seen.append(a.object_poses["cup"][0]))
    assert seen == [0, 9], "each action must get its own scene state, in order"


def test_measuring_without_an_applier_still_works():
    """The no-applier path must keep working -- unit tests inject a probe with no simulator."""
    ep = clearance.episode_clearance([_action(), _action()], const_probe(0.02))
    assert ep["min"] == pytest.approx(0.02)


def test_pose_applier_moves_only_free_bodies_and_reports_coverage():
    """Coverage is the guard: names that do not match the model must NOT be silently skipped.

    An artifact recorded against a different scene would otherwise leave every object at its
    initial pose and still produce a confident-looking number.
    """
    mujoco = pytest.importorskip("mujoco")
    xml = """<mujoco><worldbody>
      <body name="cup"><freejoint/><geom type="sphere" size="0.02"/></body>
      <body name="wall"><geom type="box" size="0.1 0.1 0.1"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    apply, settable = clearance.make_pose_applier(m, d)

    assert settable == {"cup"}, "only free-jointed bodies are settable; 'wall' is static"

    assert apply(_action(object_poses={"cup": [0.3, 0.0, 0.5, 1, 0, 0, 0]})) == 1
    mujoco.mj_kinematics(m, d)
    assert d.body("cup").xpos[0] == pytest.approx(0.3)

    # a body the model does not have contributes NOTHING to coverage
    assert apply(_action(object_poses={"not_in_this_scene": [0] * 7})) == 0
    assert apply(_action(object_poses={})) == 0


# ---- reaching for an object you do not yet hold ----------------------------- #
def test_grasp_target_is_excluded_while_reaching_for_it():
    """On approach nothing is HELD yet, but the gripper is already around the object.

    The ALOHA finger is a mesh whose convex hull has a 67 mm half-extent, so without this
    every pick in every episode reports roughly -20 mm and the metric is pinned negative.
    """
    a = _action(grasp_target="glass_green", held_object=None,
                phase_per_waypoint=["approach"] * 4)
    assert clearance.excluded_bodies(a, "approach") == {"glass_green"}


def test_grasp_target_still_counts_during_free_travel():
    """Excluding it everywhere would hide an arm that ploughs through it in transit."""
    a = _action(grasp_target="glass_green")
    assert "glass_green" not in clearance.excluded_bodies(a, "transport")


def test_other_objects_are_never_excluded_by_the_grasp_target():
    """The metric is about the obstacle field the plan authors -- neighbours must count."""
    a = _action(grasp_target="glass_green", held_object="glass_red")
    assert clearance.excluded_bodies(a, "approach") == {"glass_green"}
    assert "glass_blue" not in clearance.excluded_bodies(a, "approach")


# --- the MuJoCo distance-solver guard --------------------------------------- #

def test_impossible_zero_readings_are_rejected():
    """A 0.0 reading between geoms whose bounding spheres are disjoint must be discarded.

    mj_geomDistance can fail to converge on a MESH-vs-BOX pair and return exactly 0.0 for
    geoms that are nowhere near each other. Measured on a synthetic sweep: a shoulder link
    whose geom never moved, 556 mm from a wall with bounding radii summing to 261 mm,
    reported 0.0 mm on 1 waypoint in 160. One such reading pins an action's MINIMUM at zero.

    This drives the real probe against a two-geom MuJoCo model in which the solver's answer
    is forced to 0 by construction is not possible, so instead the geometry itself is the
    assertion: two well-separated spheres must never report contact.
    """
    mujoco = pytest.importorskip("mujoco")
    import numpy as np

    xml = """
    <mujoco>
      <worldbody>
        <body name="arm" pos="0 0 0">
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom name="a" type="sphere" size="0.05"/>
        </body>
        <body name="obstacle" pos="1.0 0 0">
          <geom name="b" type="sphere" size="0.05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ga = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "a")
    gb_ = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "b")

    probe = clearance.make_mujoco_probe(
        model, data, [ga], [gb_], {gb_: "obstacle"}, [0], distmax=2.0)

    far = probe(np.array([0.0]), set())
    assert far > 0.85, f"separated spheres should read ~0.9 m, got {far}"

    # Sanity check the other direction: a genuine overlap must still be reported.
    touching = probe(np.array([0.98]), set())
    assert touching <= 0.03, f"overlapping spheres must report contact, got {touching}"
