"""Stack-specific target geometry and physical seating checks."""

import math

import numpy as np

from . import stack_scene as ss

HALF_H = ss.BLOCK_H / 2
STACK_STAGING_POINT = (0.0, -0.05)
STAGING_CANDIDATES = (
    (0.0, -0.05),
    (0.0, 0.02),
    (0.0, -0.12),
    (0.0, 0.08),
    (-0.02, -0.05),
)

# Close the gripper HARDER than the glass default (ag.FINGER_CLOSED=0.016, gap ~0.032 m).
# A block narrower than that gap is barely squeezed and slips during the reorientation
# swing; 0.008 keeps pushing inward, and since a finger physically stops at the block's
# own surface it cannot over-crush a wide block -- it just grips every width firmly. This
# is the fix for the topple: the shift was grip slip, not IK error.
BLOCK_FINGER_CLOSED = 0.008

# Absolute ceiling for the place approach / retreat. pick_and_place normally approaches from
# 0.35 m above its target, which is right for a target on the table but not for a stack: the
# top block of a 3-high stack sits at z=0.20, so the approach would be z=0.55 -- past the
# arm's reach. Measured: transport IK returned pos_err=0.196 there, i.e. the arm ended 19.6
# cm short, released the block nowhere near the stack, and the tower went over. 0.40 m is
# exactly the height the tidy task's glass placements already use and prove reachable, and
# it clears the tallest stack (top surface 0.16 m) with the carried block hanging ~0.04 m
# below the grip point.
#
# NOT ENOUGH FOR SIX BLOCKS. The 6-block stack's last two placements target a 4- and
# 5-high tower (top surface 0.32 / 0.40 m) -- 0.40 m of approach ceiling leaves only 0.08 m
# or LESS of headroom above the target, versus the 0.24 m headroom the original 2-high case
# had. Measured directly: the empirical never-disturb check correctly caught the descent
# clipping the existing tower ("leg driven but rolled back: disturbed a tracked neighbour"),
# twice, then gave up -- the block ends up dropped far from the target, not gently retried.
# Raised to 0.50 m (still comfortably under the proven-broken 0.55 m) to restore real
# headroom for the tallest targets; unverified at this exact value, re-check via a real run.
BLOCK_APPROACH_Z = 0.50

# pick_and_place's default 500-step "shield it while settling" pause after the fingers
# fully open turns out to be actively harmful once a block lands on a TALL, narrow
# support (this task's later stack levels): measured directly (STACK_DBG), a block
# already ~2cm drifted by the time the fingers finished opening then fell over
# CATASTROPHICALLY during those extra 500 steps (final position 0.55 m from target) --
# the still-nearby open fingers kept disturbing an already-marginal placement rather
# than protecting it. Cutting it to 50 landed a block on a 4-high support cleanly
# (xy_err 0.0115) but the SAME failure reappeared one level later (a block landing on
# a 5-high support, i.e. the very last placement) -- the taller/narrower the support,
# the less settling time it can tolerate. Cut further; re-verify against a real run.
# Cutting to 15 fixed the 4-high (green) case but the LAST placement (5-high, onto a
# tower with the biggest avoid-list yet -- everything else already placed) still
# separates regardless of BLOCK_H tried (0.08 down to 0.065) -- height was never the
# real variable; this is the single MOST constrained placement in the whole task, so
# its OWN approach/release posture is likely just worse, independent of nominal
# height. Cut further, pushing this lever harder before giving up on it.
POST_OPEN_SETTLE = 5

# Even with POST_OPEN_SETTLE cut, the last placement still separated -- this time
# DURING the open ramp itself, in its LAST increment (grip jumping from ~74% open to
# 100% open in one single 150-step move). Finer increments spread that same total
# opening motion over more, smaller steps so the fingers lose contact more gradually.
# 12 was enough for the 4-high (green) case but not the 5-high (last) one -- pushing
# further didn't clear it either (settle=5/steps=24 measured no better than settle=15/
# steps=12). Fine-grained trace (STACK_DBG) showed why: the object holds almost
# perfectly steady through MOST of the ramp, then snaps and free-falls in ONE specific
# grip increment -- the physical moment the finger gap finally exceeds the block's own
# width. That moment happens at essentially the same grip value regardless of ramp
# speed; smoothing the ramp cannot prevent it, only how gently the arm approaches it.
FINGER_OPEN_STEPS = 24

# What actually varies is how precisely CENTRED the object is on its support the
# moment that release happens -- see pick_and_place's recentre_tol docstring. 0.006 m
# is tight enough to catch the few-mm residual that's invisible/harmless on a wide
# base but decisive on this task's narrow (0.035-0.044 m) blocks at height. Unverified
# at this exact value, re-check via a real run.
RECENTRE_TOL = 0.006

# Neither recentre_tol nor support_up_axis changed the outcome AT ALL (same ~0.30
# error, same sudden simultaneous position+orientation collapse at one specific grip
# value) -- both correct STATIC state right before release, so neither was actually
# wrong. THIS was: pick_and_place drives every leg (transport, descend, retreat) at
# the same DRIVE_SETTLE_PER_WP=12 regardless of how delicate the leg is. Slowing
# and damping the DESCENT motion itself (not just the pre-release pause afterward)
# fixed the last placement outright -- 6/6, reproduced twice on the canonical layout.
# The earlier fixes (recentre_tol, support_up_axis, POST_OPEN_SETTLE, FINGER_OPEN_STEPS)
# were all correcting STATE at or after touchdown; this is the only one that changed
# HOW the block arrives, and residual velocity/oscillation from a too-brisk final
# approach turned out to be the actual root cause the others couldn't reach.
DESCEND_SETTLE_PER_WP = 60

STACK_XY_TOL = 0.020    # block onto its support -- stability-critical, measured 2-17 mm
BASE_XY_TOL = 0.100     # base block near the site -- "a sane foundation", not precision.
                        # Measured base error is 27-39 mm with a tail past 60 mm; 0.10 m
                        # keeps the stack unambiguously at the marked spot (the next
                        # nearest thing on the table is >0.12 m away by the layout gate)
                        # without failing runs over placement variance the task is not
                        # measuring.


def stack_target(model, data, support_id: str | None) -> tuple[float, float, float]:
    """Resting pose for the next block: centred on its support's LIVE pose, one block
    height above it. With no support yet, the nominal site at table height."""
    if support_id is None:
        return (ss.STACK_SITE[0], ss.STACK_SITE[1], ss.stack_z(0))
    sup = data.xpos[model.body(support_id).id]
    return (float(sup[0]), float(sup[1]), float(sup[2]) + ss.BLOCK_H)


def support_up_axis(model, data, support_id: str | None):
    """The support's own measured up-vector (None with no support yet, i.e. the base
    block -- the table itself has no tilt to compensate for). See pick_and_place's
    support_up_axis docstring: after several stacked levels each individually within
    tolerance, the TOP support can still carry a tiny compounding tilt that a
    world-upright release doesn't match, landing the next block on an edge instead of
    flush -- invisible until the fingers finally let go and nothing catches it."""
    if support_id is None:
        return None
    return data.xmat[model.body(support_id).id].reshape(3, 3)[:, 2].copy()


def _best_staging(model, data, block_id: str, objects):
    """The candidate parking spot with the most room around it, for THIS layout.

    Scored on the distance to the nearest OTHER block, because that is what decides whether
    the left arm can find an unobstructed grasp yaw afterwards. Candidates outside either
    arm's reach are discarded first; if somehow none qualify, the default is returned so the
    caller still gets a real attempt rather than an exception.
    """
    others = [b for b in objects if b != block_id]
    best, best_room = None, -1.0
    for cand in STAGING_CANDIDATES:
        dl = math.hypot(cand[0] - ss.LEFT_BASE[0], cand[1] - ss.LEFT_BASE[1])
        dr = math.hypot(cand[0] - ss.RIGHT_BASE[0], cand[1] - ss.RIGHT_BASE[1])
        if dl > ss.REACH_R or dr > ss.REACH_R:
            continue
        room = min((math.hypot(data.xpos[model.body(b).id][0] - cand[0],
                               data.xpos[model.body(b).id][1] - cand[1])
                    for b in others), default=9.9)
        if room > best_room:
            best, best_room = cand, room
    return best or STACK_STAGING_POINT



def placement(model, data, name, support, staging, objects):
    """Ground the named region and preserve the stack-specific grip tuning."""
    target = _best_staging(model, data, name, objects) if staging else stack_target(model, data, support)
    return target, {
        "half_height": HALF_H,
        "finger_closed": BLOCK_FINGER_CLOSED,
        "max_approach_z": BLOCK_APPROACH_Z,
        "post_open_settle": POST_OPEN_SETTLE,
        "finger_open_steps": FINGER_OPEN_STEPS,
        "recentre_tol": RECENTRE_TOL,
        "support_up_axis": None if staging else support_up_axis(model, data, support),
        "descend_settle_per_wp": DESCEND_SETTLE_PER_WP,
    }


def seated_report(model, data, block_id: str, support_id: str | None,
                  verbose: bool = True) -> dict:
    """Is the block actually resting where the stack needs it?

    Measured against its SUPPORT, not the nominal site -- an entire stack leaning 2 cm off
    the marker is still a valid stack, while a block 2 cm off its own support is falling."""
    p = data.xpos[model.body(block_id).id].copy()
    R = data.xmat[model.body(block_id).id].reshape(3, 3)
    up = float(R[:, 2] @ np.array([0.0, 0.0, 1.0]))

    if support_id is None:
        ref_xy = np.array(ss.STACK_SITE)
        want_z = ss.stack_z(0)
    else:
        sup = data.xpos[model.body(support_id).id]
        ref_xy = np.array([sup[0], sup[1]])
        want_z = float(sup[2]) + ss.BLOCK_H

    xy_err = float(np.hypot(p[0] - ref_xy[0], p[1] - ref_xy[1]))
    z_err = float(p[2] - want_z)
    # TWO DIFFERENT QUESTIONS, so two different criteria.
    #
    # Block-on-block (STACK_XY_TOL) is what stability depends on, and it is tight because
    # the measured accuracy is excellent: 2-17 mm onto its support, since every placement
    # re-reads the live support pose.
    #
    # The BASE block is judged differently, and deliberately loosely. Measured base
    # placement error is 27-39 mm and occasionally worse (vs ~6 mm for the colour-match
    # glasses -- a block is shorter, so the grasp sits lower and the arm works in a less
    # favourable posture). Scoring it to a few mm would fail runs over controller variance,
    # which is not what this task is trying to measure: the reasoning content here is
    # ORDER and ARM ZONE, not millimetre placement. So the base only has to be a sane
    # foundation -- resting on the table, near the site, and inside the left arm's reach so
    # the rest of the stack can actually be built on it.
    if support_id is None:
        reachable = math.dist((p[0], p[1]), ss.LEFT_BASE) <= ss.REACH_R
        on_stack = xy_err < BASE_XY_TOL and abs(z_err) < 0.015 and reachable
    else:
        on_stack = xy_err < STACK_XY_TOL and abs(z_err) < 0.015
    standing = up > 0.90
    if verbose:
        print(f"[stack] {block_id:<14} on={'-' if support_id is None else support_id:<14} "
              f"xy_err={xy_err:.4f} z_err={z_err:+.4f} up_dot={up:.3f}  "
              f"ON_STACK={on_stack} STANDING={standing}")
    return {"id": block_id, "support": support_id, "xy_err": xy_err, "z_err": z_err,
            "up_dot": up, "on_stack": bool(on_stack), "standing": bool(standing),
            "ok": bool(on_stack and standing)}
