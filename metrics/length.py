"""Metric A -- LENGTH.

Joint-space path length per action and per episode, the loaded/deadhead split, and the
motion-optimality ratio MOR.

WHAT MAKES THIS ATTRIBUTABLE TO THE TASK PLANNER. The motion planner is identical across
models, so what the LLM controls is which configurations must be reached, in which order,
by which arm, and what clutter later motions have to navigate. Path length is the direct
consequence of those choices.

THE SPLIT THAT MATTERS MOST. `deadhead` travel -- moving with an empty gripper -- is almost
entirely the plan's ordering choice, while `loaded` travel is close to fixed by the goal
(the object has to get from A to B regardless). So deadhead is the purest ordering signal in
the benchmark, and a model that collects objects in a sensible order shows up here before it
shows up anywhere else.

CAVEAT ON RAW LENGTH. Roughly half of un-simplified RRT-Connect path length is planner
slack rather than plan cost. These functions measure the SIMPLIFIED, interpolated path (what
`capture.py` records). Cross-model differences smaller than the planner's own seed-to-seed
spread are not interpretable -- which is what the variance decomposition in the aggregator
is for, and why single-seed length numbers are not reportable.
"""
from __future__ import annotations

import numpy as np

from .artifacts import ActionArtifact, EpisodeArtifact


def action_length(a: ActionArtifact) -> float:
    """Joint-space path length of one planned motion: Σ‖q_{i+1} − q_i‖."""
    wp = np.asarray(a.waypoints, float)
    if wp.ndim != 2 or len(wp) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum())


def loaded_split(a: ActionArtifact, open_frac: float = 0.5) -> tuple[float, float]:
    """(loaded, deadhead) joint-space length for one action.

    Uses `gripper_per_waypoint` when the runner recorded it; otherwise falls back to
    `held_object`, which is per-action and therefore coarser -- an action is then wholly
    loaded or wholly empty. The fallback is honest but blunt: a transport action includes an
    empty-gripper approach, so a per-action split over-attributes travel to `loaded`.
    """
    wp = np.asarray(a.waypoints, float)
    if wp.ndim != 2 or len(wp) < 2:
        return 0.0, 0.0
    seg = np.linalg.norm(np.diff(wp, axis=0), axis=1)

    grip = a.gripper_per_waypoint
    if grip and len(grip) == len(wp):
        g = np.asarray(grip, float)
        # closed (small width) == holding something
        held = (g[:-1] + g[1:]) / 2.0 < open_frac * float(np.nanmax(g) or 1.0)
        return float(seg[held].sum()), float(seg[~held].sum())

    if a.held_object:
        return float(seg.sum()), 0.0
    return 0.0, float(seg.sum())


def episode_length(ep: EpisodeArtifact) -> dict:
    """Totals for one episode, and the per-arm and per-action breakdowns."""
    per_action, per_arm = [], {}
    loaded = deadhead = 0.0
    for a in ep.actions:
        L = action_length(a)
        per_action.append(L)
        per_arm[a.arm or "?"] = per_arm.get(a.arm or "?", 0.0) + L
        lo, dh = loaded_split(a)
        loaded += lo
        deadhead += dh
    return {
        "joint_total": float(sum(per_action)),
        "per_action": per_action,
        "per_arm": per_arm,
        "loaded": loaded,
        "deadhead": deadhead,
        "n_actions": len(ep.actions),
        # A plan whose queries the planner could not solve is not a cheap plan -- it is an
        # unexecutable one. Reporting length without this invites reading a short failed
        # plan as efficient.
        "n_failed_queries": sum(1 for a in ep.actions
                                if "FEASIBLE" not in str(a.planner_status).upper()),
    }


def mor(ep_model: EpisodeArtifact, ep_reference: EpisodeArtifact) -> float | None:
    """Motion-optimality ratio: L_total(reference) / L_total(model).

    The motion analogue of the symbolic `L*/L`, and the headline number of this axis: it
    asks how good the model's plan is at ADMITTING cheap motion, not how well the executor
    happened to do on it.

    Do not confuse it with `C*(π)/C_exec(π)`, which measures the executor and is not a model
    metric. Both episodes must come from the same config hash and the same planner-seed
    policy, or the comparison is between two different pipelines.
    """
    if ep_model.config_hash != ep_reference.config_hash:
        raise ValueError(
            f"config hash mismatch ({ep_model.config_hash} vs {ep_reference.config_hash}); "
            "these were measured under different constants and are not comparable")
    lm = episode_length(ep_model)["joint_total"]
    lr = episode_length(ep_reference)["joint_total"]
    if lm <= 0:
        return None
    return lr / max(lr, lm)


def cartesian_length(a: ActionArtifact, fk) -> float:
    """End-effector path length, for interpretability alongside the joint-space number.

    `fk(q) -> (x, y, z)` is supplied by the caller so this module stays free of MuJoCo.
    """
    wp = np.asarray(a.waypoints, float)
    if wp.ndim != 2 or len(wp) < 2:
        return 0.0
    pts = np.asarray([fk(q) for q in wp], float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
