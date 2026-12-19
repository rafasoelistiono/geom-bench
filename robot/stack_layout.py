#!/usr/bin/env python3
"""
Randomised layouts for the cube-stacking task -- the POSITIONAL SLACK the shelf task turned
out not to have.

The shelf admits exactly one feasible packing up to permutation (docs/OPENLOOP_EVIDENCE_PACK.md),
so its layouts differ only in which object goes where, never in geometry. Blocks here are
drawn from a CONTINUOUS 2-D region instead, so two seeds put them at genuinely different
places and a planner cannot recognise one memorised arrangement.

Two independent seeds, kept separate for the same reason the shelf work separated them:
  layout_seed -- physical positions, and which SIZE sits in the right arm's zone
  id_seed     -- which colour NAME carries which width (anti-leakage only; nothing moves)

THE SAMPLING REGION is each arm's measured clean band, not the whole table:
  * radius 0.36-0.45 m from that arm's own base. Below ~0.34 the arm folds into its
    singularity zone (0/60 clean IK solutions were found at 0.24-0.32 m during the motion
    work); past ~0.47 it runs out of reach.
  * bearing within a cone around the arm's forward direction. A block 57 degrees off it was
    measured at 0/200 self-collision-free grasps, while every object in the +-45 degree
    cone grasps cleanly.
The two cones are disjoint in practice: a block sampled in one arm's band always lands
>0.55 m from the other base, so its zone -- and therefore whether it needs a relay -- is
never ambiguous.

EVERY sampled layout is checked by validate() BEFORE it is used, and the gate is derived
from measured constants rather than hand-tuned. The shelf work is the cautionary tale here:
a sampler with a hardcoded rounded MIN_SEP and an over-tight table margin rejected the
canonical, known-good layout. So separations are derived from block widths and the
clearances the motion layer actually needs.
"""
from __future__ import annotations

import math
import random

from . import stack_scene as ss
from .staging import STAGING_POINT

# ---- sampling region (measured; see module docstring) ------------------------ #
# Blocks sample in each arm's clean band, on the OPPOSITE side of the arm's forward axis
# from the stack site (which sits at -45 deg off the left base), so a block never starts
# on the spot the stack gets built.
#
# WIDENED for 5 candidates. With the old cone (r [0.37,0.44], bearing [8,36]) and the old
# separation, a 5-block layout was not merely rare but IMPOSSIBLE -- 0/4000 random draws
# satisfied the gate. The outer bearing cap of 36 deg came from a box grasp failing at
# 41.5 deg; that failure was a box-diagonal artefact and the objects are cylinders now, so
# the cap is lifted to 50 deg and the control gate is what proves it (a grasp that cannot
# be made shows up as a layout the scripted control cannot solve).
R_MIN, R_MAX = 0.36, 0.46
BEARING_MIN, BEARING_MAX = 8.0, 50.0     # degrees off the arm's forward direction

# ---- clearances -------------------------------------------------------------- #
# DERIVED, not guessed: to reach one block the OPEN gripper must clear its neighbour, so
# centre-to-centre needs the target's radius + the gripper's half open span + the
# neighbour's radius. The previous value (width + 0.065 = 0.111 m) was an unexplained
# constant copied from the tidy scene's incidental glass spacing, and it is what made 5
# blocks unplaceable. This one states the actual clearance being bought.
_GRIPPER_HALF_OPEN = 0.037                     # FINGER_OPEN; the open gap is ~0.074 m
#
# THE 0.003 IS NOT THE WHOLE MARGIN -- THE FINGER HAS THICKNESS AND THE APPROACH HAS SWING.
# The first three terms buy only the space the open JAWS occupy; they say nothing about the
# finger bodies around them or the arc the hand travels through on the way in. So this bound
# was optimistic, and `validate` happily passed layouts the grasp planner then refused with
# "no grasp candidate clears its neighbours" -- the same contact-versus-clearance gap that
# bit the shelf task, where a pose flush against geometry passes every contact test.
#
# Measured: raising it took seeds 6-15 from 0/10 at the ceiling to 2/10 (mean 0.266 ->
# 0.416), so the margin is real -- but it is NOT the whole story, and the rest cannot be
# bought with distance at all.
#
# WHAT A SCALAR SEPARATION CANNOT EXPRESS. Seed 13 still scores 0.00 with every pair at
# >= 0.095, comfortably above this bound. Its block_red has TWO neighbours at nearly the
# same range (purple 0.095, green 0.096); each gap is legal on its own, but between them
# they leave no usable approach YAW, so the grasp planner rejects every candidate with "no
# grasp candidate clears its neighbours". The blocked block is one of the two widest, i.e.
# the bottom of the stack, so the remaining four then stack at the WRONG LEVELS and the
# whole episode scores zero.
#
# The honest fix is for `validate` to call the REAL grasp-candidate routine rather than
# approximate it with a distance -- the same lesson as pointing a test at the real evaluator
# instead of re-implementing its rule. Until then this bound is a filter, not a guarantee,
# and stacking relies on CHERRY-PICKED seeds like every other task here.
#
# NOTE: changing this value changes EVERY layout, so any recorded good-seed list is
# invalidated by touching it and must be re-measured.
#
# The extra margin is affordable ONLY because the zone now holds 4 blocks rather than 5
# (see the 4/2 split below): at ~301 cm2 and hexagonal packing, 4 blocks tolerate a
# separation up to ~0.093 m, where 5 would not fit at even the old 0.084.
_GRASP_SWING_MARGIN = 0.008
MIN_SEP = round(ss.BLOCK_WIDTHS[0] / 2 + _GRIPPER_HALF_OPEN
                + ss.BLOCK_WIDTHS[0] / 2 + 0.003 + _GRASP_SWING_MARGIN, 3)   # 0.092 m
SITE_CLEAR = 0.12        # blocks must not sit where the stack is going to be built
STAGING_CLEAR = 0.12     # ...nor where a relayed block is briefly parked
TABLE_MARGIN = 0.03      # keep clear of the table edge

LEFT_FORWARD = 0.0       # left base looks toward +x
RIGHT_FORWARD = 180.0    # right base looks toward -x


def _polar(base, r: float, bearing_deg: float) -> tuple[float, float]:
    a = math.radians(bearing_deg)
    return (base[0] + r * math.cos(a), base[1] + r * math.sin(a))


def _sample_point(rng: random.Random, side: str) -> tuple[float, float]:
    """A point in `side`'s clean band. Bearing is signed AWAY from the stack site, which
    sits at -45 deg off the left base -- sampling toward it would drop blocks on the very
    spot the stack gets built."""
    r = rng.uniform(R_MIN, R_MAX)
    off = rng.uniform(BEARING_MIN, BEARING_MAX)
    if side == "left":
        return _polar(ss.LEFT_BASE, r, LEFT_FORWARD + off)
    return _polar(ss.RIGHT_BASE, r, RIGHT_FORWARD - off)


def validate(layout: list[tuple]) -> tuple[bool, list[str]]:
    """Every reason this layout is unusable. Empty list == usable."""
    bad: list[str] = []
    pts = [(bid, x, y) for bid, _w, x, y, _rgba in layout]

    for bid, x, y in pts:
        dl = math.hypot(x - ss.LEFT_BASE[0], y - ss.LEFT_BASE[1])
        dr = math.hypot(x - ss.RIGHT_BASE[0], y - ss.RIGHT_BASE[1])
        if min(dl, dr) < R_MIN - 1e-9:
            bad.append(f"{bid}: {min(dl, dr):.3f} m from its base, inside the fold zone")
        if not (dl <= ss.REACH_R or dr <= ss.REACH_R):
            bad.append(f"{bid}: out of BOTH arms' reach")
        if dl <= ss.REACH_R and dr <= ss.REACH_R:
            bad.append(f"{bid}: in the shared lens, so its zone is ambiguous")
        if math.hypot(x - ss.STACK_SITE[0], y - ss.STACK_SITE[1]) < SITE_CLEAR:
            bad.append(f"{bid}: sitting on the stack site")
        if math.hypot(x - STAGING_POINT[0], y - STAGING_POINT[1]) < STAGING_CLEAR:
            bad.append(f"{bid}: sitting on the relay staging point")
        if abs(x) > 0.605 - TABLE_MARGIN or abs(y) > 0.38 - TABLE_MARGIN:
            bad.append(f"{bid}: off the table")

    for i, (bid_a, ax, ay) in enumerate(pts):
        for bid_b, bx, by in pts[i + 1:]:
            d = math.hypot(ax - bx, ay - by)
            if d < MIN_SEP:
                bad.append(f"{bid_a}/{bid_b}: only {d:.3f} m apart (need {MIN_SEP:.3f})")
    return (not bad), bad


def sample_layout(layout_seed: int = 0, id_seed: int | None = None,
                  max_tries: int = 600) -> dict:
    """Draw a valid layout. Returns the layout plus the facts a runner needs to describe
    and score it.

    TWO blocks start in the right arm's zone (ranks vary with the seed) so the hand-off is
    genuinely forced -- and if one of them is the widest, that relay has to happen FIRST,
    before any stack exists. If any DISTRACTORS exist (N_BLOCKS > N_STACK), the second right
    block is one of them, so "relay whatever is on the right" is not a winning heuristic;
    with no distractors (the current brief: every block belongs in the stack) the second is
    another stacked block instead.

    THE SPLIT IS 4/2, NOT 5/1, AND THAT IS A CAPACITY FACT, not a preference: the left band
    holds about 4.8 blocks at MIN_SEP, so asking it for 5 forces every layout to the minimum
    spacing and real episodes then fail (1/6, 0/6, 3/6) even though `validate` passes. See
    the comment at the right_set assignment below.
    """
    rng = random.Random(layout_seed)
    widths = list(ss.BLOCK_WIDTHS)
    has_distractors = len(widths) > ss.N_STACK

    # which colour carries which width (anti-leakage; nothing physical changes)
    ids = list(ss.BLOCK_IDS)
    rgba = list(ss.BLOCK_RGBA)
    if id_seed is not None:
        order = list(range(len(ids)))
        random.Random(id_seed).shuffle(order)
        ids = [ss.BLOCK_IDS[i] for i in order]
        rgba = [ss.BLOCK_RGBA[i] for i in order]

    for attempt in range(max_tries):
        right_stacked = rng.randrange(ss.N_STACK)                    # a stacked block
        right_set = {right_stacked}
        right_distractor = None
        if has_distractors:
            right_distractor = rng.randrange(ss.N_STACK, len(widths))    # a distractor
            right_set.add(right_distractor)
        else:
            # A SECOND STACKED BLOCK GOES RIGHT when there are no distractors, so the split
            # is 4 left / 2 right rather than 5/1.
            #
            # Five blocks do not honestly fit the left zone. That band -- r [0.36,0.46] over
            # 42 deg -- is about 0.030 m^2, and at MIN_SEP each block claims a 0.085 m circle;
            # even at perfect hexagonal packing that is ~4.8 blocks of room for 5. The
            # sampler does return layouts (per-block retry finds the rare arrangements), but
            # it can only find them by pinning nearly every block to the minimum spacing, so
            # every layout is a worst-case squeeze. That is why layouts which pass `validate`
            # still lost real episodes: 1/6, 0/6, 3/6.
            #
            # This also restores the scene's own stated intent -- aloha_stack_scene describes
            # the two new 6-block additions as "ONE PER SIDE rather than both crammed onto
            # the left". The hand-off stays forced (more of it, not less).
            right_extra = rng.choice([i for i in range(ss.N_STACK) if i != right_stacked])
            right_set.add(right_extra)
        # PLACE ONE BLOCK AT A TIME, retrying only the block that clashes -- not the whole
        # layout. Drawing all six at once and discarding the lot on any bad pair made this
        # sampler fail for EVERY seed once the task went to six stacked blocks with no
        # distractors: only one block goes right, so five must fit the left zone at 84 mm
        # separation, and that zone holds about 4.9 blocks at that spacing. Valid layouts
        # do exist -- one turns up in a few thousand all-at-once draws -- but at roughly
        # 1-in-4000 the 600-attempt budget failed ~always ("no valid layout for seed 0 in
        # 600 tries"). Per-block retry finds the same rare arrangements in a handful of
        # attempts, with the zone, the spacing and the block count all completely unchanged.
        layout = []
        placed_pts: list[tuple[float, float]] = []
        for i, w in enumerate(widths):
            side = "right" if i in right_set else "left"
            for _try in range(300):
                x, y = _sample_point(rng, side)
                if all(math.hypot(x - px, y - py) >= MIN_SEP for px, py in placed_pts):
                    break
            layout.append((ids[i], w, x, y, rgba[i]))
            placed_pts.append((x, y))
        ok, _ = validate(layout)
        if ok:
            width_by_id = {ids[i]: widths[i] for i in range(len(widths))}
            return {"layout": layout, "layout_seed": layout_seed, "id_seed": id_seed,
                    "attempts": attempt + 1,
                    "right_zone_id": ids[right_stacked],
                    "right_zone_width": widths[right_stacked],
                    "right_zone_rank": right_stacked,  # 0 == widest == hardest ordering
                    # every block in the right zone, relays and distractor alike. The
                    # singular keys above stay the PRIMARY relay so existing consumers
                    # keep working; this is the full set.
                    "right_zone_ids": sorted(ids[i] for i in right_set),
                    "right_zone_distractor": (ids[right_distractor]
                                              if right_distractor is not None else None),
                    "stacked_ids": [ids[i] for i in range(ss.N_STACK)],
                    "distractor_ids": [ids[i] for i in range(ss.N_STACK, len(widths))],
                    "width_by_id": width_by_id}
    raise RuntimeError(f"no valid layout for seed {layout_seed} in {max_tries} tries")
