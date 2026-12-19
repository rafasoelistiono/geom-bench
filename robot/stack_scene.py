#!/usr/bin/env python3
"""
DUAL-ARM CUBE-STACKING scene: differently-sized blocks scattered across BOTH arms'
zones, to be stacked at a single site that only the LEFT arm can reach.

THE cube-stacking task (the footprint-tower alternative, aloha_tower_*, was deleted by
request -- this is now the sole cube-stacking implementation). This is a SIZE-BASED (1-D)
ordering rule -- a blind "widest first" heuristic recovers the correct order on its own, so
it is a simpler test than the tower's 2-D footprint containment was; the user's explicit
brief was exactly four blocks, all of them stacked, no distractors, so that anti-1-D-sort
property was traded away deliberately, not lost by accident.

Why this task exists (Phase 4b). The shelf task turned out to have essentially no
positional slack -- exactly one feasible packing up to permutation -- so it measures
ORDERING reasoning and nothing about geometry (see docs/OPENLOOP_EVIDENCE_PACK.md). This
task is built to supply the missing axis: blocks are drawn from a continuous 2-D region, so
layouts genuinely differ in geometry and a planner cannot memorise one arrangement.

What it demands of a planner, none of which is stated for it:
  1. SIZE ORDER   -- widest block on the bottom, narrowing upward. Placing a wide block on
                     a narrow one overhangs its support.
  2. ARM ZONES    -- the stack site is LEFT-only, so every block in the RIGHT arm's
                     exclusive zone needs a cross-arm relay.
  3. ORDER x ZONE -- the two interact. The bottom block must go down first, so if the
                     widest block is right-side it must be relayed FIRST, before the stack
                     exists to be built on.

Geometry constants are measured, not guessed -- see the block-size notes below and
scripts/stack_probe.py, which is what established them.

Reuses the ALOHA dual-arm base scene (same arms, same table, same reach radii) so every
number already validated for the tidy/handoff work carries over unchanged.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from . import tidy_scene as ad

# The blocks are actual CUBES (square boxes) by default -- it is a CUBE-stacking task.
# Cubes must be re-grasped on a flat face, which is why an EARLIER version used cylinders
# (yaw-invariant, trivially re-graspable): back then the relayed cube landed 24-30 mm off and
# toppled. Two bugs found and fixed SINCE then were the real cause -- the idle arm collapsing
# into the carried block (pose_neutral ctrl) and an unreachable approach height -- and, with
# each cube oriented at build time so a FACE points at its reaching arm (the footprint-tower
# trick), the cross-arm relay now re-grasps a flat face cleanly. Measured: cubes pass the
# control gate 12/12 = 1.000, identical to cylinders. Set ALOHA_STACK_CUBES=0 to fall back to
# cylinders if the relay ever regresses.
USE_CUBES = os.environ.get("ALOHA_STACK_CUBES", "1") != "0"

ROOT = Path(__file__).resolve().parent.parent
ALOHA_DIR = ROOT / "models" / "aloha"
#: PER-WORKER SCENE FILE -- see the note in aloha_dualarm_scene. N parallel episodes sharing
OUT_MODEL = ALOHA_DIR / "dualarm_stack_scene.xml"

LEFT_BASE = ad.LEFT_BASE
RIGHT_BASE = ad.RIGHT_BASE
TABLE_TOP = ad.TABLE_TOP
REACH_R = ad.REACH_R

# ---- block geometry ---------------------------------------------------------- #
# WIDTH is the graspable dimension (the gripper straddles it) AND the thing the size rule
# orders by. The gripper's usable gap is ~0.032 m (closed) to ~0.074 m (open), measured
# from FINGER_CLOSED/FINGER_OPEN in aloha_side_grasp_probe.py, so every width must sit
# inside that with clearance: below ~0.035 the closed gripper cannot squeeze it, above
# ~0.065 it does not fit between open fingers.
#
# HEIGHT is uniform. A side grip happens at mid-height, so uniform height keeps every
# grasp height predictable: block k in the stack is gripped at (k + 0.5) * BLOCK_H.
# TRIED 0.05 (guessing the ceiling was reach-related) -- WRONG and measured wrong: every
# single block failed, including the very FIRST pickup (table height, before any stacking),
# with GOAL_IN_COLLISION against `world` (the table) at the arm's forearm/wrist links. The
# real constraint is a MINIMUM grip-height-above-table for the arm's own lower links to
# clear the table surface during a side approach, proven safe at 0.08's offset (0.04 m) and
# NOT safe at 0.05's (0.025 m) -- unrelated to how tall the final stack gets.
#
# 0.08 ALSO turned out not to be enough for 6 blocks, but for a DIFFERENT reason found
# later (see aloha_stack_motion.py's release-sequence fixes): the LAST placement (onto a
# 5-high, 0.44 m tower) kept separating from the gripper during release even after fixing
# the weld-gating bug and the release timing. The 4th-to-last placement (onto a 4-high,
# 0.36 m tower) places perfectly reliably (xy_err ~0.01 every time).
#
# TRIED 0.065 (bringing the last target down to 0.358 m, matching that proven-safe
# height) -- MEASURED WORSE, not better: the last block's OWN error did shrink
# (0.31 -> 0.11 m), but its fall then knocked over the ENTIRE tower beneath it (1/6,
# down from 4/6 at 0.08), where at 0.08 only the last block itself was lost (4/6).
# Reverted. Current best-known state: 4/6 at BLOCK_H=0.08 -- the last (6th) placement
# specifically is unsolved; every release-sequence and height variant tried so far
# either doesn't fix it or trades its failure for a worse, cascading one.
#
# MEASURED at 0.075 (last target 0.4125 m): purple's own error shrank further
# (0.31 -> 0.23 m) and cascading stayed CONTAINED (only green+purple lost, same as
# 0.08 -- not the whole-tower collapse seen at 0.065).
#
# MEASURED at 0.070 (the midpoint toward 0.065): purple's OWN error shrank further
# still (0.23 -> 0.089 m, the best of any height tried) -- but cascading got WORSE
# again (blue+yellow+green+purple all lost, vs just green+purple at 0.075/0.08).
# So this is NOT a smooth tradeoff curve: there is a real step between 0.075 and
# 0.070 where a SMALLER own-error nonetheless causes MORE collateral damage --
# purple's fall direction/dynamics past that point apparently sweeps back into
# more of the tower, not less. Four heights tried now (0.08/0.075/0.070/0.065) and
# purple has NEVER actually landed cleanly at any of them -- reducing BLOCK_H
# changes WHICH failure mode occurs and how much it costs, but does not fix the
# underlying separation-from-gripper problem on the 6th placement.
#
# SETTLED on 0.075: the best point found where purple's error is reduced from the
# 0.08 baseline WITHOUT crossing into the worse cascading regime -- matches the
# user's ask for a small reduction, still 4/6 (same as 0.08), not yet 6/6.
BLOCK_H = float(os.environ.get("STACK_BLOCK_H", "0.075"))
# Env-overridable so the height can be A/B tested without editing this file.
#
# WHY HEIGHT IS THE ONLY LEVER LEFT for making a wrong ORDER physically punishing. The
# natural lever would be the width spread -- an inverted stack falls when each block
# overhangs its support enough -- but the widths are pinned by the GRIPPER and cannot move:
# FINGER_OPEN is already the actuator's ctrlrange maximum, so the usable band is the
# [0.035, 0.048] measured above and the current 0.035-0.044 already spans nearly all of it.
# At those widths an inverted stack overhangs only ~1.5 mm per step, and MEASURED it does
# not topple at all: the fully reversed order ends STANDING five blocks high at 0.334 m and
# scores 1/6 purely on the evaluator's ordering rule, with no collapse.
# Height does not touch the grasp: the fingers close around a block's WIDTH, so a taller
# block is gripped identically. A taller stack is simply more top-heavy and less forgiving
# of the placement error that accumulates up it.
# The cost to watch is REACH, not grip -- the top block is placed at N_BLOCKS * BLOCK_H
# above the table, so raising this pushes the last placement further up the arm's envelope.
# That is why plan 1 must be re-verified at any new value BEFORE trusting plan 2.
# MEASURED CEILING (scripts/stack_probe.py). The finger actuator's ctrlrange maxes out at
# 0.037 -- FINGER_OPEN is already the widest the gripper physically goes -- so the open gap
# is ~0.074 m and cannot be raised. A block of width w therefore has only (0.074 - w)/2 of
# lateral slack, and the re-centring pass leaves ~5 mm of residual: at w=0.056 that left
# under 4 mm, one finger caught the block's edge ("grasp may only get one finger") and the
# right arm shoved it 0.25 m instead of lifting it. 0.046 and 0.036 both lifted cleanly on
# both arms, so the usable band is ~[0.035, 0.048]: below ~0.035 the closed gap (~0.032)
# stops squeezing at all.
# 0.044 rather than 0.046 for the widest: at 0.046 the open fingers leave only ~14 mm of
# lateral slack, and a sweep over randomised positions caught that block failing to lift
# outright (one finger on the edge, the arm shoving it 0.6 m). 0.044 buys back 2 mm of
# margin.
#
# SIX blocks, NO distractors (extended from the earlier four-block brief: every cube on
# the table belongs in the stack). With the widest capped at the proven-safe 0.044 and the
# narrowest at the proven-safe floor 0.035, the usable band is only 9 mm -- nowhere near
# enough for six DISTINCT 3 mm-gapped widths (that would need 5 gaps = 15 mm). Rather than
# invent smaller, unproven gaps (2 mm already measured UNSAFE at four blocks -- a block
# sliding off its support), the two EXTRA blocks reuse the two EXTREME widths exactly
# (0.044 and 0.035) instead of new sizes: a repeated width is trivially safe (it is the
# identical, already-verified cross-section), and the ORIGINAL four widths/gaps are
# untouched. The two blocks at each tied width are physically interchangeable in the
# stack -- either order is equally stable -- so the evaluator (aloha_stack_env.py) scores
# by WIDTH-at-level, not exact id-at-level, to avoid penalising a physically-valid swap.
BLOCK_WIDTHS = (0.044, 0.044, 0.041, 0.038, 0.035, 0.035)   # widest first
N_BLOCKS = len(BLOCK_WIDTHS)
N_STACK = N_BLOCKS                  # every block on the table belongs in the stack
STACK_WIDTHS = BLOCK_WIDTHS[:N_STACK]

# Distinct hues, so a block is identifiable in the viewer and in a rendered still without
# reading its size off the geometry.
BLOCK_RGBA = ("0.85 0.20 0.20", "0.90 0.50 0.10", "0.20 0.40 0.90", "0.90 0.80 0.15",
             "0.20 0.70 0.30", "0.55 0.25 0.75")
BLOCK_COLORS = ("red", "orange", "blue", "yellow", "green", "purple")
BLOCK_IDS = tuple(f"block_{c}" for c in BLOCK_COLORS)

# id -> width, the ground truth the size rule is scored against.
BLOCK_WIDTH = dict(zip(BLOCK_IDS, BLOCK_WIDTHS))


def stacked_ids(width_by_id: dict | None = None) -> list[str]:
    """The N_STACK widest ids, widest first -- the correct stack, bottom to top.

    Derived from widths every time rather than stored, so it stays correct when a layout
    seed re-permutes which colour carries which width."""
    w = width_by_id if width_by_id is not None else BLOCK_WIDTH
    return sorted(w, key=lambda b: -w[b])[:N_STACK]


def distractor_ids(width_by_id: dict | None = None) -> list[str]:
    """The ids that must be left on the table."""
    w = width_by_id if width_by_id is not None else BLOCK_WIDTH
    return sorted(w, key=lambda b: -w[b])[N_STACK:]

# ---- the stack site ---------------------------------------------------------- #
# 0.40 m from the LEFT base at -45 deg: the tidy task's grid centre, already proven
# reachable and inside the arm's clean band, and ~0.71 m from the RIGHT base so it is
# decisively LEFT-only -- which is what forces the relay.
#
# MEASURED, and worth recording because it is counter-intuitive: a forward site (+14 deg,
# r 0.42) was tried on the theory that placement accuracy tracks arm posture, since the
# same block lands 0.7 mm off at the staging point but 20-38 mm off here. It was WORSE on
# every count -- the canonical layout went 3/3 -> 0/3, the relayed block never reached the
# site at all, and one layout took >10 min instead of ~1 (the site sits close enough to the
# block field that the object-avoiding retreat burns its whole random-restart budget).
# Direct IK probing then showed all three candidate sites solve identically (~4 mm, no
# self-collision, instant), so placement error is NOT an IK-posture effect and moving the
# site does not address it. Reverted.
SITE_BEARING_DEG = -45.0
SITE_R = 0.40
STACK_SITE = (LEFT_BASE[0] + SITE_R * math.cos(math.radians(SITE_BEARING_DEG)),
              LEFT_BASE[1] + SITE_R * math.sin(math.radians(SITE_BEARING_DEG)))


def stack_z(level: int) -> float:
    """World z of the CENTRE of a block resting at `level` (0 = on the table)."""
    return TABLE_TOP + level * BLOCK_H + BLOCK_H / 2


def block_body(name: str, width: float, x: float, y: float, rgba: str,
               yaw: float = 0.0, depth: float | None = None) -> ET.Element:
    """A free-jointed standing block. `width` is the graspable side (square-cube edge, or
    cylinder diameter) and the thing the size rule orders by.

    A CUBE by default (USE_CUBES); the geometry is a square box. A cube must be re-grasped on
    a flat FACE, so build_model orients each one with a face toward its reaching arm (`yaw`);
    with that, and after the pose_neutral and approach-height fixes, the cross-arm relay
    re-grasps cleanly and the gate is 12/12. Cylinders (ALOHA_STACK_CUBES=0) are the
    yaw-invariant fallback -- trivially re-graspable from any direction."""
    z = TABLE_TOP + BLOCK_H / 2 + 0.002
    quat = f'{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}'
    if USE_CUBES or depth is not None:
        along = width if depth is None else depth
        geom = (f'<geom type="box" size="{along / 2:.4f} {width / 2:.4f} {BLOCK_H / 2:.4f}" '
                f'rgba="{rgba} 1" friction="1 0.5 0.5"/>')
    else:
        geom = (f'<geom type="cylinder" size="{width / 2:.4f} {BLOCK_H / 2:.4f}" '
                f'rgba="{rgba} 1" friction="1 0.5 0.5"/>')
    return ET.fromstring(
        f'<body name="{name}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{quat}">'
        f'<freejoint/><inertial mass="0.05" pos="0 0 0" diaginertia="4e-5 4e-5 4e-5"/>'
        f'{geom}</body>')


def _arm_facing_yaw(x: float, y: float) -> float:
    """Yaw that turns a face of the cube toward whichever arm can reach it, so the side grip
    straddles a FLAT FACE (width) rather than a diagonal. Cylinders ignore this."""
    base = LEFT_BASE if math.dist((x, y), LEFT_BASE) <= REACH_R else RIGHT_BASE
    return math.atan2(y - base[1], x - base[0])


def _site_marker(xy) -> ET.Element:
    """A flat visual disc on the table marking where the stack goes. Visual only --
    contype/conaffinity 0 so it can never perturb a block resting on it."""
    return ET.fromstring(
        f'<body name="stack_site" pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP + 0.001:.4f}">'
        f'<geom type="cylinder" size="0.045 0.001" rgba="0.35 0.85 0.45 0.35" '
        f'contype="0" conaffinity="0"/></body>')


def _grasp_welds(block_ids, arms=("left", "right")) -> ET.Element:
    """A DEACTIVATED weld per (block, arm), so real-execution transport can rigidly attach a
    grasped block to the gripper it is held by -- the object then cannot slip, drop, or be
    knocked out of the grip mid-carry (real-OMPL brief item 2). `active="false"` means the
    constraint is inert until the motion layer turns it on at grasp time and off at release,
    so a teleport-mode run (every existing control gate) is byte-identical: eq_active stays 0.

    body1 is the gripper_link, body2 the block; the relative pose is written into eq_data at
    grasp time (weld_grasp in aloha_dualarm_tidy_run), so the block freezes wherever it
    actually sits in the grip rather than at some canned offset. The block keeps its collision
    geom, so a carried-object <-> environment contact still registers as a real collision."""
    eq = ET.Element("equality")
    for bid in block_ids:
        for side in arms:
            ET.SubElement(eq, "weld", {
                "name": f"weld_{bid}_{side}",
                "body1": f"{side}/gripper_link",
                "body2": bid,
                "active": "false",
                "torquescale": "1",
                # STIFF constraint: the default soft weld (solref ~0.02) lets a hard
                # acceleration transiently pull the block cm-scale off the grip before it
                # recovers. A tight time constant + high impedance keeps the carry rigid to
                # sub-mm even under an abrupt command, so a placement is never thrown off by
                # constraint compliance. (solref time constant 5 ms; solimp near-max.)
                "solref": "0.005 1",
                "solimp": "0.99 0.999 0.001 0.5 2",
            })
    return eq


def build_model(layout: list[tuple] | None = None, output: Path = OUT_MODEL, *, depths=None) -> Path:
    """Write the scene XML. `layout` is [(id, width, x, y, rgba), ...]; None uses the
    canonical arrangement from default_layout()."""
    layout = layout if layout is not None else default_layout()
    tree = ET.parse(ALOHA_DIR / "scene.xml")
    root = tree.getroot()
    wb = root.find("worldbody")
    ad.retune_table(root)          # see aloha_dualarm_scene.retune_table
    # Same reach-coverage widening as the colour_match scene: without this call the
    # TABLE_HALF_X/Y constants are inert here and the arms' reach circles overhang the
    # table edge. See the note at the call site in aloha_dualarm_scene.build_model.
    ad.widen_table(root)

    wb.append(ad._reach_disc("reach_left", LEFT_BASE, "0.20 0.45 0.95 0.16"))
    wb.append(ad._reach_disc("reach_right", RIGHT_BASE, "0.95 0.30 0.25 0.16"))
    wb.append(_site_marker(STACK_SITE))
    for bid, width, x, y, rgba in layout:
        yaw = _arm_facing_yaw(x, y) if USE_CUBES or depths is not None else 0.0
        wb.append(block_body(bid, width, x, y, rgba, yaw=yaw,
                             depth=depths[bid] if depths is not None else None))

    # grasp welds for real-execution transport (inert until toggled; see _grasp_welds)
    root.append(_grasp_welds([row[0] for row in layout]))

    tree.write(output)
    return output


def default_layout() -> list[tuple]:
    """The canonical arrangement: the WIDEST block is right-side, so the relay must happen
    FIRST -- the hardest ordering, deliberately made the default rather than a corner case.
    The narrowest (top-of-stack) block ALSO starts right-side, reusing what used to be
    a distractor's position -- already-validated as reachable and non-colliding, and relaying
    the narrowest/last-placed block is the established safe choice (relaying the base was
    measured slow and inaccurate elsewhere in this project).

    Positions sit in each arm's measured clean band (~0.36-0.47 m from its own base,
    within roughly +-25 deg of the approach cone that the tidy work validated); the
    randomised generator in aloha_stack_layout.py draws from that same region.

    The two TIED-width blocks (orange @ 0.044, purple @ 0.035 -- see BLOCK_WIDTHS) are new
    additions for the 6-block stack, ONE PER SIDE rather than both crammed onto the left.
    Measured directly (`_probe_stack6_positions.py`, since since deleted) that the left
    arm's validated reach cone has no room for TWO new well-separated points on top of the
    existing blue/yellow: the best achievable single point there is only ~0.147 m from its
    nearest neighbour, and a first attempt at putting both new blocks there (52/72 deg
    bearings) had the arm's approach for one clip the OTHER new block's body directly
    (GOAL_IN_COLLISION, gripper_base <-> the neighbour) even though each was individually
    far enough from every ORIGINAL block. Splitting one new block to each side removes that
    mutual-interference risk by construction (0.27 m apart, opposite sides of the table)."""
    return [
        # widest (0.044) -- RIGHT-only, so it must be relayed FIRST, before the stack exists
        (BLOCK_IDS[0], BLOCK_WIDTHS[0], 0.093, 0.118, BLOCK_RGBA[0]),          # red
        # tied-widest (0.044) -- LEFT-only, direct
        (BLOCK_IDS[1], BLOCK_WIDTHS[1], -0.173, 0.333, BLOCK_RGBA[1]),        # orange
        # middle two -- LEFT-only, the rest of the original stack
        (BLOCK_IDS[2], BLOCK_WIDTHS[2], -0.078, 0.064, BLOCK_RGBA[2]),        # blue
        (BLOCK_IDS[3], BLOCK_WIDTHS[3], -0.130, 0.193, BLOCK_RGBA[3]),        # yellow
        # narrowest (0.035) -- RIGHT-only (reused former-distractor position), relayed last
        (BLOCK_IDS[4], BLOCK_WIDTHS[4], 0.157, 0.262, BLOCK_RGBA[4]),         # green
        # tied-narrowest (0.035) -- RIGHT-only, direct, and moved to the EMPTY far side of
        # the table. It used to sit at (0.071, 0.211), which left it only 0.096 m from
        # block_red and 0.100 m from block_green while every other block enjoyed >=0.139 m.
        # That was too tight to grasp FIRST: reaching in put the gripper_base into
        # block_red and the wrist_link into block_yellow (GOAL_IN_COLLISION both), so a
        # plan that opens with purple could not lift it at all -- "no grasp candidate
        # clears its neighbours". The original layout got away with it only because the
        # canonical plan takes purple LAST, once the table has emptied around it; the
        # reversed plan asks for it first and immediately hit the wall.
        # (0.170, -0.270) is 0.396 m from its nearest neighbour, sits mid-band for the
        # right arm (0.390 m, against its 0.36-0.47 m clean band and 0.50 m reach), keeps
        # 0.10 m of table-edge margin, and is 0.41 m clear of the stack site.
        (BLOCK_IDS[5], BLOCK_WIDTHS[5], 0.170, -0.270, BLOCK_RGBA[5]),        # purple
    ]


def classify(layout: list[tuple] | None = None) -> list[tuple]:
    """(id, width, zone) per block -- zone by the same reach test the tidy task uses."""
    layout = layout if layout is not None else default_layout()
    rows = []
    for bid, width, x, y, _ in layout:
        rl = math.hypot(x - LEFT_BASE[0], y - LEFT_BASE[1]) <= REACH_R
        rr = math.hypot(x - RIGHT_BASE[0], y - RIGHT_BASE[1]) <= REACH_R
        zone = ("BOTH (overlap)" if rl and rr else "LEFT only" if rl
                else "RIGHT only" if rr else "NEITHER")
        rows.append((bid, width, zone))
    return rows
