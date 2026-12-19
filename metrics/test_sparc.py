"""Tests for Metric B (SPARC).

The important properties are behavioural, not numeric: a single smooth reach must score
better than any jerky one, adding submovements must monotonically worsen it, and the value
must not depend on the sample rate. A SPARC implementation that fails these is producing
numbers that look plausible and rank wrongly.
"""
from __future__ import annotations

import numpy as np
import pytest

from . import sparc as S


def minjerk_speed(n=400, T=1.0):
    """Speed profile of a minimum-jerk reach: a single smooth bell."""
    t = np.linspace(0, 1, n)
    return 30 * t ** 2 - 60 * t ** 3 + 30 * t ** 4


def k_submovements(k, n=400):
    """k overlapping minimum-jerk bells -- the standard 'less smooth' construction."""
    t = np.linspace(0, 1, n)
    out = np.zeros_like(t)
    for i in range(k):
        c = (i + 1) / (k + 1)
        w = 0.9 / k
        u = np.clip((t - c + w / 2) / w, 0, 1)
        out += (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / k
    return out


def test_single_smooth_reach_scores_closest_to_zero():
    smooth = S.sparc(minjerk_speed(), fs=400.0)
    assert smooth is not None
    for k in (2, 3, 5):
        assert S.sparc(k_submovements(k), fs=400.0) <= smooth


def test_sparc_decreases_monotonically_with_submovement_count():
    vals = [S.sparc(k_submovements(k), fs=400.0) for k in (1, 2, 3, 5)]
    assert all(v is not None for v in vals)
    for a, b in zip(vals, vals[1:]):
        assert b <= a + 1e-9, f"expected monotone decrease, got {vals}"


def test_sparc_is_negative():
    """Sign convention: negative, closer to zero is smoother."""
    assert S.sparc(minjerk_speed(), fs=400.0) < 0


def test_sparc_is_stable_across_sample_rates():
    """Same movement at 100/200/400 Hz must agree -- otherwise dt choices rank models."""
    vals = []
    for n, fs in ((100, 100.0), (200, 200.0), (400, 400.0)):
        vals.append(S.sparc(minjerk_speed(n), fs=fs))
    assert all(v is not None for v in vals)
    assert max(vals) - min(vals) < 0.5, f"sample-rate sensitive: {vals}"


def test_degenerate_input_returns_none_not_a_number():
    assert S.sparc(np.zeros(100), fs=200.0) is None
    assert S.sparc(np.array([1.0, 2.0]), fs=200.0) is None


# ---- time parameterization -------------------------------------------------- #
def test_time_parameterize_reports_its_backend():
    wp = np.linspace(0, 1, 12)[:, None] * np.ones((1, 6))
    samples, backend = S.time_parameterize(wp, np.full(6, 2.0), np.full(6, 4.0))
    assert len(samples) > 4
    # which backend ran changes what the metric measures, so it must be stated
    assert backend in ("toppra", "trapezoidal_fallback")


def test_time_parameterize_handles_a_degenerate_path():
    samples, backend = S.time_parameterize(np.zeros((1, 6)), np.full(6, 2.0),
                                           np.full(6, 4.0))
    assert len(samples) == 0 and backend == "none"


def test_worst_segment_is_the_minimum_not_the_maximum():
    """SPARC is negative; the worst movement is the most negative value."""
    from .artifacts import ActionArtifact

    def mk(n):
        return ActionArtifact(
            action_index=0, action_str="a", arm="left", planner_seed=0,
            waypoints=(np.linspace(0, 1, n)[:, None] * np.ones((1, 6))).tolist(),
            q_start=[0.0] * 6, q_goal=[1.0] * 6, length_raw=None,
            length_simplified=0.0, planner_status="FEASIBLE", solve_time_s=0.0,
            phase_per_waypoint=["transport"] * n, gripper_per_waypoint=[])

    got = S.episode_sparc([mk(20), mk(20)], lambda q: (q[0], q[1], q[2]),
                          np.full(6, 2.0), np.full(6, 4.0))
    if got["worst"] is not None:
        assert got["worst"] == pytest.approx(min(v for v in got["per_segment"]
                                                 if v is not None))
