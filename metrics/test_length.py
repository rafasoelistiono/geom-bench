"""Tests for Metric A (length) and the artifact round-trip.

Run:  .venv/bin/python -m pytest metrics/test_length.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

from . import artifacts, length


def _action(wp, **kw):
    n = len(wp)
    d = dict(action_index=0, action_str="a", arm="left", planner_seed=0,
             waypoints=[list(map(float, q)) for q in wp],
             q_start=list(map(float, wp[0])), q_goal=list(map(float, wp[-1])),
             length_raw=None, length_simplified=0.0,
             planner_status="FEASIBLE", solve_time_s=0.0,
             phase_per_waypoint=["transport"] * n, gripper_per_waypoint=[])
    d.update(kw)
    return artifacts.ActionArtifact(**d)


def _episode(actions, **kw):
    ep = artifacts.new_episode(kw.get("task", "colour"), kw.get("model", "m"),
                               0, "detailed", 0)
    ep.actions = actions
    return ep


# ---- straight line ---------------------------------------------------------- #
def test_straight_line_equals_euclidean_distance():
    """A straight joint-space path's length is ‖q_goal − q_start‖ to float tolerance."""
    q0 = np.zeros(6)
    q1 = np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.2])
    wp = [q0 + (q1 - q0) * s for s in np.linspace(0, 1, 37)]
    assert length.action_length(_action(wp)) == pytest.approx(
        float(np.linalg.norm(q1 - q0)), rel=1e-9)


def test_detour_is_longer_than_straight_line():
    q0, q1 = np.zeros(6), np.array([1.0, 0, 0, 0, 0, 0])
    straight = [q0, q1]
    via = [q0, np.array([0.5, 0.5, 0, 0, 0, 0]), q1]
    assert length.action_length(_action(via)) > length.action_length(_action(straight))


def test_degenerate_paths_are_zero_not_error():
    assert length.action_length(_action([np.zeros(6)])) == 0.0


# ---- MOR -------------------------------------------------------------------- #
def test_mor_against_itself_is_exactly_one():
    wp = [np.zeros(6), np.ones(6)]
    ep = _episode([_action(wp)])
    assert length.mor(ep, ep) == pytest.approx(1.0)


def test_mor_penalises_a_longer_plan():
    ref = _episode([_action([np.zeros(6), np.ones(6)])])
    slow = _episode([_action([np.zeros(6), np.ones(6) * 2])])
    assert length.mor(slow, ref) < 1.0


def test_mor_refuses_mismatched_config_hashes():
    """Different constants mean different pipelines; comparing them silently is the bug."""
    a = _episode([_action([np.zeros(6), np.ones(6)])])
    b = _episode([_action([np.zeros(6), np.ones(6)])])
    b.config_hash = "deadbeef0000"
    with pytest.raises(ValueError):
        length.mor(a, b)


# ---- loaded vs deadhead ----------------------------------------------------- #
def test_split_uses_per_waypoint_gripper_when_present():
    wp = [np.zeros(6), np.ones(6) * 0.1, np.ones(6) * 0.2]
    a = _action(wp, gripper_per_waypoint=[0.04, 0.04, 0.9])   # closed, closed, open
    loaded, deadhead = length.loaded_split(a)
    assert loaded > 0 and deadhead > 0
    assert loaded + deadhead == pytest.approx(length.action_length(a))


def test_split_falls_back_to_held_object_per_action():
    wp = [np.zeros(6), np.ones(6)]
    held = length.loaded_split(_action(wp, held_object="glass_red"))
    empty = length.loaded_split(_action(wp, held_object=None))
    assert held[1] == 0.0 and empty[0] == 0.0
    assert held[0] == pytest.approx(empty[1])


# ---- episode aggregation ---------------------------------------------------- #
def test_failed_queries_are_counted_not_hidden():
    """A short plan whose queries failed is unexecutable, not efficient."""
    ep = _episode([_action([np.zeros(6), np.ones(6)], planner_status="NO_PATH")])
    assert length.episode_length(ep)["n_failed_queries"] == 1


def test_episode_total_is_the_sum_of_actions():
    acts = [_action([np.zeros(6), np.ones(6)]), _action([np.zeros(6), np.ones(6) * 2])]
    got = length.episode_length(_episode(acts))
    assert got["joint_total"] == pytest.approx(sum(length.action_length(a) for a in acts))
    assert got["n_actions"] == 2


# ---- round trip ------------------------------------------------------------- #
def test_metrics_survive_a_save_load_round_trip(tmp_path, monkeypatch):
    """Offline recompute must equal inline compute -- the whole point of the artifacts.

    ARTIFACT_DIR is redirected because `save()` otherwise writes into the REAL
    logs/motion_artifacts/. It did: running the suite left one-action, zero-pose episodes
    named `colour_m_...` beside the benchmark's, and `compute_motion_metrics.py` globs that
    directory, so a test run would have quietly diluted the reported numbers.
    """
    monkeypatch.setattr(artifacts, "ARTIFACT_DIR", tmp_path)
    ep = _episode([_action([np.zeros(6), np.ones(6) * 0.7])])
    inline = length.episode_length(ep)
    p = ep.save()
    assert p.parent == tmp_path, "test artifacts must never land in the real artifact dir"
    offline = length.episode_length(artifacts.EpisodeArtifact.load(p))
    assert offline == inline
