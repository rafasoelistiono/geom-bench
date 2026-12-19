#!/usr/bin/env python3
"""
Side-grasp probe for the REAL ALOHA 2 arm (vx300s, 6-DOF), replacing the earlier
Panda-based probe. Verifies the ALOHA gripper can grasp a tall "glass" (cylinder)
from the SIDE -- horizontal approach, fingers straddling its diameter -- and checks
whether the resulting arm posture looks natural (the whole reason we switched off
the Panda: mounted at table height, its elbow had to fold near a mechanical limit
to go horizontal; ALOHA's arms are natively built/mounted for this).

"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
from . import tidy_scene as ad  # noqa: E402

MODEL = ad.OUT_MODEL
TABLE_TOP = ad.TABLE_TOP

# Empirically measured on the vendor 'neutral_pose' (see session notes): the
# "<side>/gripper" site's local Y axis is the FINGER-CLOSE axis (confirmed against
# the actual left/right finger site separation), and local Z is the tool's forward
# ("approach") axis -- the same axis roles as the Panda hand, just discovered fresh
# for this different model rather than assumed.
FINGER_OPEN = 0.037     # ctrl: fingers apart ~0.074 m gap (glass dia ~0.04 m)
FINGER_CLOSED = 0.016   # ctrl: ~0.032 m gap -- squeezes a 0.04 m glass


def arm_addrs(model, side: str):
    jn = [f"{side}/{j}" for j in ("waist", "shoulder", "elbow", "forearm_roll",
                                  "wrist_angle", "wrist_rotate")]
    qadr = np.array([model.joint(j).qposadr[0] for j in jn])
    dadr = np.array([model.joint(j).dofadr[0] for j in jn])
    lo = np.array([model.jnt_range[model.joint(j).id][0] for j in jn])
    hi = np.array([model.jnt_range[model.joint(j).id][1] for j in jn])
    site = model.site(f"{side}/gripper").id
    finger_act = next(a for a in range(model.nu)
                      if model.actuator_trnid[a][0] == model.joint(f"{side}/left_finger").id)
    arm_acts = [next(a for a in range(model.nu) if model.actuator_trnid[a][0] == model.joint(j).id)
               for j in jn]
    return dict(qadr=qadr, dadr=dadr, lo=lo, hi=hi, site=site, side=side,
                finger_act=finger_act, arm_acts=np.array(arm_acts), joint_names=jn)


def full_ik(model, plan, base_qpos, A, target_xyz, R_d, q_seed, steps=1200):
    """DLS IK for a 6-DOF arm targeting the gripper SITE's position + full
    orientation R_d. 6 joints for a 6D task -> no redundancy/null-space term."""
    q = np.array(q_seed, float)
    pos_n = ori_n = 9.9
    for it in range(steps):
        plan.qpos[:] = base_qpos
        plan.qpos[A["qadr"]] = q
        mujoco.mj_forward(model, plan)
        pos_err = target_xyz - plan.site_xpos[A["site"]]
        R = plan.site_xmat[A["site"]].reshape(3, 3)
        ori_err = 0.5 * (np.cross(R[:, 0], R_d[:, 0]) + np.cross(R[:, 1], R_d[:, 1]) +
                         np.cross(R[:, 2], R_d[:, 2]))
        pos_n, ori_n = float(np.linalg.norm(pos_err)), float(np.linalg.norm(ori_err))
        if pos_n < 0.004 and ori_n < 0.05:
            break
        jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, plan, jacp, jacr, A["site"])
        Jp, Jr = jacp[:, A["dadr"]], jacr[:, A["dadr"]]
        wp = 0.4 if it < steps // 3 else 1.0
        J6 = np.vstack([wp * Jp, Jr])
        err6 = np.concatenate([wp * pos_err, ori_err])
        JJT = J6 @ J6.T + 0.04 * np.eye(6)
        dq = np.clip(J6.T @ np.linalg.solve(JJT, err6), -0.08, 0.08)
        q = np.clip(q + dq, A["lo"], A["hi"])
    return q, pos_n, ori_n


def has_self_collision(model, plan, base_qpos, A, q, also_avoid=None) -> bool:
    """True if arm A, at joint config q, has any of its OWN links overlapping each
    other (both contact bodies share A's "side/" prefix). A plain IK solve has no
    collision awareness at all -- it can converge to a mathematically valid but
    physically impossible, self-intersecting posture. Measured directly: for one
    grid cell, a "perfectly converged" (pos_err=0.004, ori_err=0.0001) solution had
    the forearm overlapping the gripper by up to 2.8 cm, and the contact-resolution
    forces from that overlap were what tipped the held glass -- not any wobble in
    the motion, not a collision with the wall or another object.

    also_avoid: if given (a body name, or an iterable of them), ALSO flags any
    contact between the arm's own prefix and one of these bodies. Needed for
    retreating after release: the arm is no longer holding anything, so plain
    self-collision is irrelevant, but the arm's OWN links (this check includes
    finger links) can still physically clip a just-placed object that has nothing
    left to keep it upright -- measured directly on one cell's retreat: the glass
    slid ~9 cm sideways on the table with up_dot dropping from 1.0 to 0.74, right
    as the arm swept back through. Takes a whole collection (not just the object
    just placed) so a later retreat can also stay clear of EARLIER placements --
    the exact gap that let one cylinder get knocked by finishing a neighbouring
    cell earlier in this session."""
    return self_collision_pair(model, plan, base_qpos, A, q, also_avoid) is not None


def self_collision_pair(model, plan, base_qpos, A, q, also_avoid=None):
    """Like has_self_collision but returns WHICH bodies touch: (b1, b2, penetration_m),
    or None if the pose is clean.

    Exists because "self_collision" on its own is an unactionable diagnosis. A goal
    rejected for self-collision could be the forearm through the gripper, a finger through
    the wrist, or the arm clipping a just-placed object -- each needing a different fix,
    and the bare string sent debugging down several wrong paths (the dual-arm lift at the
    staging point was rejected this way and the reason alone said nothing about why).
    has_self_collision keeps its exact boolean contract and is now a thin wrapper, so every
    existing caller is unaffected."""
    avoid_set = set()
    if also_avoid:
        avoid_set = {also_avoid} if isinstance(also_avoid, str) else set(also_avoid)
    plan.qpos[:] = base_qpos
    plan.qpos[A["qadr"]] = q
    mujoco.mj_forward(model, plan)
    prefix = f"{A['side']}/"
    # The two FINGERS touching each other is not a self-collision -- it is what closing the
    # gripper does. This check writes only the ARM joints from `q` and inherits the finger
    # positions from `base_qpos`, so any pose evaluated while the gripper is shut (i.e.
    # every pose while carrying something, and every pose after an empty close) had its
    # fingers in contact and was rejected out of hand.
    # Measured: a dual-arm lift goal was refused with
    #     self_collision[left/left_finger_link <-> left/right_finger_link 0.4mm]
    # -- 0.4 mm between the fingertips, nothing to do with the arm's posture at all.
    fingers = {f"{prefix}left_finger_link", f"{prefix}right_finger_link"}
    for i in range(plan.ncon):
        c = plan.contact[i]
        b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1]) or ""
        b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2]) or ""
        pen = max(0.0, -float(c.dist))
        if {b1, b2} == fingers:
            continue
        if b1.startswith(prefix) and b2.startswith(prefix):
            return (b1, b2, pen)
        if avoid_set and ((b1.startswith(prefix) and b2 in avoid_set) or
                          (b2.startswith(prefix) and b1 in avoid_set)):
            return (b1, b2, pen)
    return None


def near_full_rotation_limit(A, q, margin=0.15) -> bool:
    """True if a FULL-ROTATION joint (range spans a complete turn -- forearm_roll,
    wrist_rotate on this arm) sits within `margin` rad of its lo/hi bound. Only
    checks joints with a ~2*pi range: those wrap all the way around, so BOTH ends
    of their declared range represent the same physical twist -- hugging one end is
    an arbitrary artifact of where np.clip happens to land during the DLS solve,
    not a real reachability limit the way the shoulder/elbow bounds are (those are
    left alone here on purpose; being near THEIR limit can be a genuine, unavoidable
    part of a valid reach). Measured directly: for one grid cell's place pose, the
    naturally-seeded solve pinned forearm_roll AND wrist_rotate at their exact -pi
    limit, forcing shoulder and wrist_angle to sweep ~45-65 degrees each to
    compensate over the course of the descend -- and THAT sweep, not any collision,
    was what tipped a glass held only by finger friction. A random-restart search at
    the SAME target found an equally-converged solution with both roll joints
    sitting at a comfortable ~0.3 rad instead."""
    span = A["hi"] - A["lo"]
    full_rotation = span > (2 * np.pi - 0.05)
    near_lo = np.abs(q - A["lo"]) < margin
    near_hi = np.abs(A["hi"] - q) < margin
    return bool(np.any(full_rotation & (near_lo | near_hi)))


def near_wall(model, plan, base_qpos, A, q, margin=0.03) -> bool:
    """True if candidate q's ACHIEVED gripper-site position comes within
    `margin` of the wall behind the tidy grid (see aloha_dualarm_scene.wall_bounds).
    The site is used as a stand-in for the HELD OBJECT's position: side_grasp_pose's
    target IS the object's own (x, y) at grasp/place height, so a well-converged
    site closely tracks where the object actually is.

    Neither has_self_collision NOR near_full_rotation_limit can catch this: both
    only reason about the ARM (against itself or a named body). Measured directly,
    real bug: one cell sits close enough to this wall (~3.5 cm clearance after the
    glass's own radius) that a hard-to-converge descend's residual position error
    (a few cm, the SAME kind of imprecision "the best available candidate" already
    accepts elsewhere) was enough to close that gap -- the glass hit the wall
    directly mid-descend, still gripped, tipping it (confirmed via a direct contact
    trace: glass_red/purple <-> wall_behind_grid, real penetration, not a near-miss)."""
    plan.qpos[:] = base_qpos
    plan.qpos[A["qadr"]] = q
    mujoco.mj_forward(model, plan)
    x, y, z = plan.site_xpos[A["site"]]
    wx, wy, yaw, hx, hy, z_lo, z_hi = ad.wall_frame()
    # transform the site into the wall's own rotated frame -- the fan grid is yawed
    # ~65 deg, so an axis-aligned box check here would swallow a legitimate cell.
    dx, dy = x - wx, y - wy
    c, s = np.cos(yaw), np.sin(yaw)
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    return (abs(lx) <= hx + margin and
           abs(ly) <= hy + margin and
           z_lo - margin <= z <= z_hi + margin)


def lowest_clean_release_z(model, plan, base_qpos, A, target_xy, base_xy, z_rest,
                          q_seed, max_extra=0.06, step=0.01, n_fallback=15):
    """Lowest glass-center height (starting from the natural resting height
    z_rest, rising in `step` increments up to z_rest+max_extra) at which a
    side-grasp of target_xy has a CLEAN IK solution -- self-collision-free,
    roll-limit-free, AND wall-clear all at once. Returns (z, q_at_z).

    For most cells this is z_rest itself: the arm reaches the table pose cleanly,
    nothing changes, the glass is set straight down. But a few cells sit at a
    kinematically awkward reach (close to the LEFT base at a steep fold-back
    angle) where NO clean solution exists at the table pose at all (measured:
    0/60 random restarts clean at the resting height, because reaching that low
    forces the arm to either fold into itself, hug a wrist roll limit, or drift
    the held glass into the wall behind the grid). A few cm higher, clean
    solutions reappear (14-17/60). Releasing the glass THERE and letting it
    settle the last ~3 cm lands it standing (validated directly: up_dot 0.9999,
    xy_err 0.006 after the drop) -- the only way to place those cells upright at
    all with this arm.

    Returns the clean solution CLOSEST in joint space to q_seed (the pose the arm
    descends FROM), not just any clean one. This matters because the descent
    interpolates joints straight from q_seed to this q: if the clean solution
    found sits on a different IK branch (far from q_seed), that interpolation
    swings the whole gripper ~45 deg mid-descent, rotating the held glass inside
    the fingers so it arrives leaning (measured directly: up_dot 0.71 at the
    release height, BEFORE the fingers even open). The nearest clean solution
    keeps the descent a small same-branch move that holds the glass vertical."""
    approach = np.array([target_xy[0] - base_xy[0], target_xy[1] - base_xy[1], 0.0])
    q_seed = np.asarray(q_seed, float)
    span = A["hi"] - A["lo"]
    rng = np.random.default_rng(0)
    z = z_rest
    best_fallback = (z_rest, None)
    while z <= z_rest + max_extra + 1e-9:
        target = np.array([target_xy[0], target_xy[1], z])
        _, R = side_grasp_pose(target_xy, base_xy, z, approach)
        # Collect clean candidates from the seeded solve + near-seed perturbations,
        # keep the one CLOSEST to q_seed. ori_tol=0.01 AND oe<0.01 gate match the
        # descend's own criteria (a looser oe<0.02 once accepted a height the
        # descend couldn't actually reach clean, tipping the glass, up_dot 0.57).
        best_here = None   # (joint_dist, q)
        for attempt in range(n_fallback + 1):
            seed = q_seed if attempt == 0 else np.clip(
                q_seed + rng.normal(0, 0.12, len(q_seed)) * span, A["lo"], A["hi"])
            q, pe, oe = full_ik(model, plan, base_qpos, A, target, R, seed, steps=2000)
            clean = (pe < 0.01 and oe < 0.01 and
                    not has_self_collision(model, plan, base_qpos, A, q) and
                    not near_full_rotation_limit(A, q) and
                    not near_wall(model, plan, base_qpos, A, q))
            if clean:
                d = float(np.linalg.norm((q - q_seed) / span))
                if best_here is None or d < best_here[0]:
                    best_here = (d, q)
        if best_here is not None:
            return z, best_here[1]
        z = round(z + step, 4)
    return best_fallback   # nothing clean in range -- caller falls back to z_rest


def robust_ik(model, plan, base_qpos, A, target_xyz, R_d, q_seed, steps=3000,
             pos_tol=0.01, ori_tol=0.05, n_fallback=6, rng_seed=0, check_self_collision=False,
             avoid_roll_limit=False, avoid_body=None, avoid_wall=False, quiet=False):
    """full_ik from q_seed; if it doesn't converge well, retry from seeds NEAR
    q_seed first, then (only if those fail too) from seeds spread across the whole
    joint range, and keep whichever converges best.

    Needed because a single seeded DLS solve can land in a local minimum for some
    targets even though a valid solution exists nearby -- measured directly: one
    grid cell's descend pose left pos_err=0.0089/ori_err=0.0497 from the seed the
    pipeline was actually using, but a random-restart search found
    pos_err=0.0038/ori_err=0.0001 (essentially perfect) at the SAME target. A
    single-seed solve has no way to notice or recover from that; this does.

    The NEAR-seed tier matters when this runs inside a smooth multi-waypoint move
    (e.g. the descend): a fully-random fallback can converge perfectly well but
    land on a totally different arm posture (elbow-up vs elbow-down) than the
    previous waypoint, which is itself a sudden, discontinuous jump mid-motion --
    reintroducing the exact "sudden movement" the smoothing was meant to fix.
    Perturbing q_seed keeps any fallback solution CONTINUOUS with where the arm
    already is.

    check_self_collision=True additionally rejects a candidate unless it ALSO
    passes has_self_collision (a plain pos/ori convergence check has no way to
    notice the arm folded into itself -- see has_self_collision's docstring for
    the case this caught). Defaults OFF: it's scoped to the descend specifically
    (see cartesian_robust), not the grasp -- a first attempt at applying it
    everywhere broke the grasp itself (the object was never actually picked up),
    most likely the crude same-body-prefix check flagging the fingers' own normal,
    expected proximity while closing on a narrow glass as a "collision" and
    steering the grasp pose away from the correct one.

    avoid_roll_limit=True similarly rejects a candidate that hugs a full-rotation
    joint's limit when a nearby non-hugging solution exists (see
    near_full_rotation_limit's docstring for the case this caught). Also defaults
    OFF and scoped narrowly (the transport-end re-solve) for the same reason --
    untested elsewhere.

    avoid_body=<name or names> additionally rejects a candidate where the arm
    contacts any of the named bodies (see has_self_collision's also_avoid
    docstring) -- for retreating after release, when the placed object(s) have
    nothing left holding them upright.

    avoid_wall=True additionally rejects a candidate whose achieved site
    position comes too close to the wall behind the tidy grid (see near_wall's
    docstring for the case this caught -- a HELD object, not the arm itself,
    directly hitting something self-collision/avoid_body can't see)."""
    q_seed = np.asarray(q_seed, float)
    span = A["hi"] - A["lo"]

    def _joint_dist(qc):
        return float(np.linalg.norm((qc - q_seed) / span))

    def _eval(qc):
        qc2, pe2, oe2 = full_ik(model, plan, base_qpos, A, target_xyz, R_d, qc, steps=steps)
        bad = (check_self_collision or avoid_body) and \
             has_self_collision(model, plan, base_qpos, A, qc2, also_avoid=avoid_body)
        bad = bad or (avoid_roll_limit and near_full_rotation_limit(A, qc2))
        bad = bad or (avoid_wall and near_wall(model, plan, base_qpos, A, qc2))
        return qc2, pe2, oe2, bad

    def _better(cand, ref):
        """cand beats ref if: clean (collision/limit-free) wins outright, else
        lower pe+oe -- but ONLY between candidates that are at least roughly
        converged. A candidate that isn't even in the right ballpark (a failed
        DLS solve, not a real alternative pose) isn't exempt from that just
        because it happens to be "clean": measured directly, one descend
        waypoint's PRIMARY seeded solve badly failed to converge (pos_err=0.56 m)
        yet, being an essentially arbitrary joint configuration, didn't happen to
        trigger either the self-collision or roll-limit check -- so it was
        "clean", and the plain bad_c!=bad_r rule then let it permanently outrank
        every well-converged-but-unclean candidate the fallback search found
        afterward (0% of this target's solutions were clean, so ALL of them lost
        to this one garbage-but-technically-clean result). ROUGH_TOL is
        deliberately loose (10x pos_tol, 6x ori_tol) -- it only needs to catch
        "this didn't really solve anything", not compete with pos_tol/ori_tol.

        When BOTH candidates are dirty with comparable error (neither can be
        clean -- confirmed directly for one cell's final touchdown pose: 0/60
        random restarts were collision/roll-limit-free there, a genuine
        kinematic incompatibility, not a search-budget problem), prefer
        whichever stays CLOSER in joint space to q_seed. Otherwise the
        full-random fallback tier -- which exists to escape a bad seed by
        trying an unrelated posture -- can win this tie-break purely on a
        marginally lower numeric error, landing the LAST waypoint on a totally
        different arm configuration than the one before it: a sudden,
        discontinuous jump at the exact moment nothing else protects against
        it (measured: this by itself was enough to tip an otherwise cleanly
        placed glass)."""
        _, pe_c, oe_c, bad_c = cand
        _, pe_r, oe_r, bad_r = ref
        ROUGH_TOL = (pos_tol * 10, ori_tol * 6)
        conv_c = pe_c < ROUGH_TOL[0] and oe_c < ROUGH_TOL[1]
        conv_r = pe_r < ROUGH_TOL[0] and oe_r < ROUGH_TOL[1]
        if conv_c != conv_r:
            return conv_c
        if bad_c != bad_r:
            return not bad_c
        err_c, err_r = pe_c + oe_c, pe_r + oe_r
        # No error-closeness gate: by this point BOTH already passed ROUGH_TOL
        # (conv_c==conv_r==True), so neither is a botched solve -- among two
        # "reasonably converged, equally dirty" candidates, joint continuity
        # matters more than which one is a few more thousandths of a metre/
        # radian tighter (measured: gating this to only near-tied errors still
        # let full-random win on a small precision edge, keeping the same
        # discontinuous jump).
        if bad_c and bad_r:
            return _joint_dist(cand[0]) < _joint_dist(ref[0])
        return err_c < err_r

    def _good(cand):
        _, pe_c, oe_c, bad_c = cand
        return pe_c < pos_tol and oe_c < ori_tol and not bad_c

    best = _eval(q_seed)
    if _good(best):
        q, pe, oe, _ = best
        return q, pe, oe
    rng = np.random.default_rng(rng_seed)
    for _ in range(n_fallback):
        nearby = np.clip(q_seed + rng.normal(0, 0.15, len(q_seed)) * span, A["lo"], A["hi"])
        cand = _eval(nearby)
        if _better(cand, best):
            best = cand
        if _good(best):
            q, pe, oe, _ = best
            return q, pe, oe
    for _ in range(n_fallback):
        seed = A["lo"] + rng.random(len(A["lo"])) * span
        cand = _eval(seed)
        if _better(cand, best):
            best = cand
        if _good(best):
            break
    q, pe, oe, bad = best
    if bad and not quiet:
        # `quiet` is for SPECULATIVE probes -- callers asking "is this pose reachable at
        # all?" and fully prepared for "no". The escape ladder is the case that forced
        # this: it tries five back-off distances, and at the bottom tier the target sits
        # in the arm's singular fold zone where this scene measures 0/24 clean solves, so
        # every rung fails BY DESIGN. Each failure printed four identical warnings, so a
        # single placement emitted twenty-plus lines announcing a non-event, which is what
        # made a viewer audit read the run as hung. A caller that treats non-convergence
        # as an answer rather than an error should not be shouting about it.
        print(f"[robust_ik] WARNING: no clean solution found for this "
             f"target after {2 * n_fallback} fallback attempts (pos_err={pe:.4f} "
             f"ori_err={oe:.4f}) -- returning the best available candidate.")
    return q, pe, oe


def _aa_to_R(angle, axis):
    axis = np.asarray(axis, float) / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c, s, C = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[c + x*x*C, x*y*C - z*s, x*z*C + y*s],
                     [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
                     [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])


def interp_R(R0, R1, t):
    """Smooth rotation interpolation -- used to reorient the gripper WHILE carrying an
    object between two different side-grasp orientations (e.g. grasped facing the
    object, needs to face the bin to place it), not for the grasp approach itself."""
    rel = R0.T @ R1
    ang = np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return R1.copy()
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    return R0 @ _aa_to_R(t * ang, axis)


def side_grasp_pose(glass_xy, base_xy, grasp_z: float, approach_dir, up_axis=None):
    """Full site target (pos + R_d) for a TRUE SIDE grasp of a vertical cylinder.
    On the ALOHA vx300s gripper (measured, and DIFFERENT from the Panda): the fingers
    EXTEND along the gripper-site local X, CLOSE along local Y, and local Z is the
    grasp-plane normal. A human-like side grip needs the fingers pointing HORIZONTALLY
    into the glass (fingers extending down = a top-down grip, which is the bug we had):
      site X (finger-extension) = horizontal, toward the glass
      site Y (finger-close)     = horizontal, perpendicular (straddles the diameter)
      site Z (normal)           = UP (gripper stands upright, reaching in sideways)

    up_axis: overrides the assumed-world-up [0,0,1] normal. Left None, every existing
    caller is unchanged. The stacking task passes the SUPPORT block's own measured
    up-vector when placing the next block on top of it: a rigidly-welded object's own
    z-axis stays parallel to the gripper's z-axis throughout the whole carry (since
    both start aligned at the flat-table grasp), so releasing with the gripper's z-axis
    matched to the support's actual tilt (rather than pure world-up) lands the new
    block's flat face flush against the support's actual (possibly very slightly
    tilted, after several stacked levels) top face instead of resting on an edge."""
    d = np.array(approach_dir, float); d[2] = 0.0; d /= np.linalg.norm(d)
    z_ax = np.array([0.0, 0.0, 1.0]) if up_axis is None else np.asarray(up_axis, float) / np.linalg.norm(up_axis)
    x_ax = d - (d @ z_ax) * z_ax                # project the horizontal approach onto
    x_ax /= np.linalg.norm(x_ax)                # the plane perpendicular to z_ax
    y_ax = np.cross(z_ax, x_ax)
    R_d = np.column_stack([x_ax, y_ax, z_ax])
    grip_point = np.array([glass_xy[0], glass_xy[1], grasp_z])
    return grip_point, R_d          # site target = grip point directly (no offset --
                                    # "<side>/gripper" site IS the vendor's TCP)


def solve_side_ik(model, plan, base_qpos, A, target, R_d, seed, check_self_collision=False):
    """Full-pose IK from the current seed, with a random-restart fallback. Unlike
    the Panda (whose elbow had to fold near a mechanical limit for any side grasp,
    needing a top-down->horizontal orientation homotopy to avoid a local minimum),
    ALOHA's vx300s reaches a side-grasp pose directly from its neutral/current pose
    in most cases -- confirmed empirically (a direct solve converged pos_err=0.004,
    ori_err=0.0002 in one shot; the homotopy trick carried over from the Panda probe
    actually did WORSE here). But "most cases" isn't "all": one grid cell's pose hit
    a local minimum from its natural seed (pos_err=0.0089, ori_err=0.0497) that a
    different seed solved cleanly -- hence robust_ik's fallback, not a plain solve.

    check_self_collision defaults OFF: the one call site that solves the TIGHT,
    fingers-about-to-close grasp pose needs the raw seeded solution -- filtering it
    measured directly to steer the solve to a different pose that still hit the
    position/orientation tolerance but no longer actually straddled the object
    (grasp converged, but the object never lifted). The PREGRASP call site (backed
    off from the object, fingers still open, nothing delicate to preserve yet) is
    where a genuinely self-colliding solution was measured (arm's own links
    interpenetrating ~2-3 cm) and where filtering it is safe -- pass True there."""
    return robust_ik(model, plan, base_qpos, A, target, R_d, seed, steps=3000,
                     check_self_collision=check_self_collision)


_VIEW = {"v": None, "sleep": 0.004}
_REC = {"on": False, "r": None, "cam": None, "data": None, "frames": [], "n": 0, "stride": 10}


def _rec():
    R = _REC
    if not R["on"]:
        return
    R["n"] += 1
    if R["n"] % R["stride"]:
        return
    R["r"].update_scene(R["data"], R["cam"])
    R["frames"].append(R["r"].render().copy())
