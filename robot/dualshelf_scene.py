#!/usr/bin/env python3
"""
3-tier shelf scene for the ALOHA 2 dual-arm model -- a NEW, self-contained task
built beside the existing dual-arm colour-match tidy task. Nothing here (nor in
any aloha_shelf_*.py) modifies src/executor.py, the Panda single-arm tasks, the
tidy task, or aloha_side_grasp_probe.py (reused strictly READ-ONLY).

The shelf is a plain wooden box -- back panel, two side walls, a floor and a roof per
tier -- CLOSED on every face but the front. Each tier is a narrow horizontal slot: the
gap between a tier's floor and the roof above it (0.130 m) clears a standing 0.090 m
object plus the gripper's fingers (0.055 m tall, straddling the object's mid-height)
but is far too short for a TOP-DOWN grip, which needs the whole ~0.085 m finger length
ABOVE the object's top. So every insertion is forced to be the horizontal SIDE grip
this codebase's motion library is built around (aloha_side_grasp_probe.side_grasp_pose).
It is the ROOF that forbids top entry; the side walls are there to close the box.

The shelf carries no markings at all -- no tier colours, no slot outlines, just plain
wood. Which colour group belongs on which tier, and which depth row each size goes in,
are RULES of the task (stated in the runner's goal text, scored by the evaluator) and
facts of the geometry -- not decals painted on the furniture.

Task rules the geometry encodes:
  * colour grouping -- one colour per tier (tier1=red, tier2=green, tier3=blue)
  * size            -- two object sizes, "big" and "small"
  * depth ordering  -- big objects go in the DEEP slots, small ones in the FRONT
                       slots. This is not merely a convention: a front-slot object
                       physically blocks the only path to the deep slot behind it,
                       so the big ones must go in FIRST.
  * capacity        -- 2 columns x 2 depths = 4 slots per tier (2 big + 2 small).

WHY THE SHELF STANDS ON A PLINTH (the single most important geometric fact here).
Inserting into a tier needs a STANDOFF pose directly in front of the tier mouth, on
the slot's own approach line -- and a standoff is by construction CLOSER to the arm's
base than the slot it feeds. Measured directly (clean IK = converged +
self-collision-free + roll-limit-free; 24 random restarts per point):

    dist from base:   0.22  0.26  0.30  0.34  0.38  0.42  0.46  0.50
    clean @ z=0.055:     0     0     0     7     9    11    13     5
    clean @ z=0.200:     7     9     5     7     7     7     7    12
    clean @ z=0.346:    13     7    13     8    11     9     7    11

At TABLE height the arm cannot reach anything closer than ~0.34 m without folding
into itself -- 0/24 clean at 0.22, 0.26, 0.30 and 0.32 alike. That is the same
singular fold the tidy task's grid cells A and D fell into. But the SAME radii are
comfortably clean once the target is 0.2 m up: the shoulder no longer has to fold
back, it just leans. A shelf sitting flat on the table therefore has a bottom tier
whose standoff is unreachable, and the task cannot be built at all.

Raising the bottom tier's floor to z=0.095 puts every insert pose (lowest: z=0.130)
and every standoff pose above the fold. A finer scan of the standoff radius against
height (20 restarts, at the harder column) fixes the last two numbers:

    standoff dist:    z=0.08  0.10  0.12  0.14  0.16  0.18  0.20
             0.245:        0     0     0     0     0     5     7
             0.265:        0     0     4     5     5     5     9
             0.285:        0     5     6    10     8     6     5
             0.305:        0     8     7     8    10     5     9

-- hence STANDOFF_DX=0.310 rather than something tucked closer in. The tier pitch
(0.138 m) then puts the TOP tier's insert at z=0.416, still comfortably inside the
clean band (a deep-slot scan reads 11-14/24 clean from z=0.39 all the way to 0.48).

"""
from __future__ import annotations

import math
import random
import os
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from . import tidy_scene as ad

ALOHA_DIR = ROOT / "models" / "aloha"
OUT_MODEL = ALOHA_DIR / "dualshelf_scene.xml"   # NOT shelf_scene.xml -- see header

LEFT_BASE = ad.LEFT_BASE          # (-0.469, -0.019)
RIGHT_BASE = ad.RIGHT_BASE
TABLE_TOP = ad.TABLE_TOP          # 0.0

# Colours: reused from the tidy scene so a "red" object here is literally the same
# RGB as a "red" glass there -- one source of truth across both ALOHA tasks.
RED, GREEN, BLUE = ad.RED, ad.GREEN, ad.BLUE

# ---- objects ---------------------------------------------------------------- #
# BIG reuses the tidy task's proven glass radius (0.020): FINGER_CLOSED=0.016 in
# aloha_side_grasp_probe is tuned for exactly this diameter, so the big object's
# grip needs no new tuning. SMALL is a genuinely different object (0.026 m across,
# 0.06 m tall) and DOES need its own closed width -- see GRIP in aloha_dualshelf_motion.
BIG_R, BIG_H = 0.020, 0.090
SMALL_R, SMALL_H = 0.013, 0.060

SIZES = {"big": (BIG_R, BIG_H), "small": (SMALL_R, SMALL_H)}

# Height (above whatever surface the object rests on) at which the gripper site
# grips it. For BIG this is its own mid-height. For SMALL it is 5 mm ABOVE the
# mid-height: the fingers reach 0.025 m below the site, and a 0.06 m object gripped
# at its centre would leave them only 5 mm off the floor -- enough to scrape a shelf
# board on the way in. Gripping 5 mm high keeps 10 mm of clearance and still sits
# well inside the object's body.
GRIP_H = {"big": 0.045, "small": 0.035}

# ---- shelf ------------------------------------------------------------------ #
# EVERY number below is pinned by the vx300s gripper's own measured shape. At a
# side-grasp pose, relative to the gripper site (the TCP), the collision geoms sit
# at these offsets -- "behind" meaning back along the approach direction:
#
#   fingers (open)   behind  -0.019 .. 0.086   z  -0.025 .. +0.030   |y| <= 0.062
#   gripper_bar      behind   0.069 .. 0.104   z  -0.028 .. +0.041   |y| <= 0.075
#   wrist_mount      behind   0.091 .. 0.143   z  +0.033 .. +0.120   |y| <= 0.026
#   gripper_prop     behind   0.095 .. 0.135   z  -0.011 .. +0.041   |y| <= 0.015
#   d405 camera      behind   0.096 .. 0.134   z  +0.066 .. +0.114   |y| <= 0.021
#
# Two consequences drive the whole shelf:
#
#  (1) The DEEP SLOT MUST BE LESS THAN 0.091 m BEHIND THE TIER'S FRONT EDGE. Past
#      that the wrist mount -- which stands 0.120 m above the TCP -- crosses under
#      the roof, and no tier gap that still blocks a top-down grasp can clear it.
#      Measured directly at a first attempt with the deep slot 0.105 m in: 0/24
#      clean IK solutions at EVERY tier, the contact trace showing
#      shelf_board_N <-> left/gripper_base penetrating 9 mm at the board's front
#      lip. At 0.075 m in, only the fingers and the gripper bar enter the tier and
#      the tallest thing inside is 0.041 m above the TCP.
#
#  (2) THE SIDE WALLS SIT WELL OUTSIDE THE OBJECTS. Inserting into the OUTER column
#      swings the open gripper out to 0.120 m from the shelf centre (measured at the
#      release pose: 0.055 m column offset + the finger links' own half-width). A
#      side wall any closer than that is inside the gripper's sweep -- an early
#      wall-less version was tried precisely because a wall at SHELF_CY +/- 0.115
#      fouled the gripper by 4 mm. So the walls stand at SHELF_CY +/- 0.135 (WALL_IN),
#      clearing the widest gripper pose by ~0.015 m, and the boards run out to meet
#      them. That makes the shelf wider than the objects strictly need, but it is
#      what a genuinely CLOSED-sided shelf costs with this gripper.
# THE ONE GEOMETRIC DIFFERENCE FROM THE SINGLE-ARM SHELF TASK, and the whole reason this
# scene is a separate file rather than a flag on the original.
#
# The single-arm task centres the shelf on the LEFT arm's forward axis (SHELF_CY = its base
# y, -0.019), so both columns are an equal, easy reach. That is the right choice there -- and
# it makes a two-arm relay IMPOSSIBLE, because it puts the shelf exactly where the handoff
# has to happen. Measured with the real pick_and_insert:
#
#     left arm can PICK an object off the table only within r <= 0.440 of its base
#         (works at 0.370 and 0.440; fails at 0.451, 0.464, 0.474, 0.495, 0.518 -- and NOT
#          because of neighbours, shelf margin, object size, or the other arm: each was
#          ruled out one at a time)
#     right arm can PLACE down to r <= ~0.520 (proven at 0.518, both sizes)
#     the bases are 0.938 m apart, so r_left + r_right >= 0.938 against a budget of 0.960
#
# That leaves a sliver of table where the left arm can pick up what the right arm can put
# down: x -0.050..-0.030, y -0.120..+0.082. A grid scan found 1486 such points and ZERO of
# them clear the shelf at SHELF_CY = -0.019 -- the shelf is sitting in all of them.
#
# So the shelf moves off the left arm's axis to vacate that sliver. -0.218 puts its y-span
# at -0.361..-0.075 (the table ends at -0.370) and leaves the handoff point (-0.030, 0.000)
# clear by 0.020 m, at r_left 0.439 / r_right 0.499 -- inside both measured limits.
#
# The cost, paid deliberately: the far column's deep slot goes from r 0.425 to 0.495. That
# is fine because slots are reached at HEIGHT (z 0.13..0.42), not at table level -- this
# file's own scan above reads 11-12/24 clean at r=0.50 for z 0.20-0.35, where the arm leans
# instead of stretching flat. It is only the TABLE-height pick that dies past 0.44.
SHELF_CY = -0.218            # NOT the left base's y -- see above. Moving this back to
                             # -0.019 restores the single-arm geometry and breaks the relay.
COL_DY = float(os.environ.get("DUALSHELF_COL_DY", "0.110"))
                             # Env-overridable so the "wider shelf" theory for the
                             # arm-into-shelf problem can be run and audited directly.
                             # Widen WALL_IN with it: the wall must stay COL_DY/2 + 0.075
                             # (the gripper bar's half width) clear of the shelf centre.
                             # column spacing: the open gripper is 0.124 m across,
                             # so a release in one column keeps ~0.03 m off the
                             # neighbouring object's surface.
DEPTH_SEP = 0.055            # deep slot to front slot. BIG_R + SMALL_R = 0.033, so
                             # the two objects' surfaces stay 0.022 m apart.
DEEP_DX = 0.425              # slot distances from the LEFT base along its approach
FRONT_DX = DEEP_DX - DEPTH_SEP   # line (0.370). Both inside the clean reach band.
FACE_MARGIN = float(os.environ.get("DUALSHELF_FACE_MARGIN", "0.013"))
                             # front slot to the boards' leading edge. 0.013 makes a BIG
                             # cylinder (r=0.020) overhang the leading edge and TOPPLE out
                             # of a front slot -- the size rule's physical punishment, the
                             # same one the one-arm shelf uses. Pair it with SMALL_COM_DROP
                             # below; neither half works alone.
                             #
                             # THE HISTORY BELOW MATTERS, because this value was twice
                             # reverted on evidence that was really measuring something
                             # else. 0.015 once scored 3/12 and 0.013 once scored 1/12, and
                             # both were read as "narrowing the ledge moves the plinth and
                             # the side walls, so the relay cannot reach past them". That
                             # conclusion was WRONG. Those runs were taken while this task
                             # had five separate motion bugs, since fixed -- most decisively
                             # that plan_execute never checked a leg ARRIVED (a wedged arm
                             # reported success and doomed every retry) and that every
                             # pregrasp after the first started from beside the shelf
                             # instead of from the neutral pose. Re-measured after the fixes:
                             # 12 of 12 AT 0.013, identical to the score at 0.020.
                             #
                             # General lesson worth keeping: a geometry change blamed for a
                             # score drop is only guilty if the rest of the pipeline was
                             # healthy when the measurement was taken.
                             #
                             # This has now been tried and reverted TWICE. First at 0.015:
                             # 3/12 against an 11/12 baseline. Then at 0.013, on the
                             # reasoning that the one-arm shelf had finally made the
                             # "a big in a front slot must fall" rule work at that width
                             # (via SMALL_COM_DROP -- bottom-weighting the small so it
                             # survives a ledge the big topples off) and that this scene
                             # should inherit the proven geometry. Measured result of that:
                             # 1 of 12, with big_blue_1/big_blue_2 reporting
                             # blocked_by:small_blue_1/2 and nearly every other placement
                             # not_seated.
                             #
                             # The reason the inheritance argument was wrong: the earlier
                             # warning here was never about STABILITY, it was about
                             # REACHABILITY. Narrowing the margin also moves the plinth and
                             # the side walls, changing what the arm can reach past on its
                             # way in, and SMALL_COM_DROP does nothing whatsoever for that.
                             # The one-arm shelf tolerates 0.013 (12-object run clean at
                             # that width); this scene does not, because the relay approach
                             # leaves far less room to manoeuvre. The two tasks have their
                             # own scene modules and their own constants precisely so they
                             # can differ -- that is the fix, not a shared value.
STANDOFF_DX = 0.310          # where every insert starts. Two-sided constraint: it
                             # must clear the shelf's nearest point (the front face,
                             # 0.350 m out) by more than the carried object's radius
                             # -- 0.350 - 0.310 - 0.020 = 0.020 m -- while staying
                             # far enough out to be reachable at all. Measured clean
                             # rates at the bottom tier's height (z~0.12): 0/20 at
                             # 0.245 m, 7/20 at 0.265, and 7-8/20 from 0.285 on.

BASE_H = 0.095               # top of the bottom tier's floor. See module docstring.
TIER_GAP = 0.130             # floor-to-roof clearance inside a tier. A big object is
                             # 0.090 m tall, leaving 0.040 m of vertical play -- room
                             # to carry it ABOVE the tier floor during the horizontal
                             # slide-in so it never scrapes. That scrape was a real
                             # bug: at the top tier the position controller sags
                             # ~0.019 m at full extension, and with only 0.025 m of
                             # play (a 0.115 m gap) the sagging object dragged on the
                             # floor, its friction pulling it back out of the grip
                             # (it ended 0.053 m short of the deep slot). Still far
                             # below the ~0.15 m a top-down grasp of a 0.090 m object
                             # would need, so the roof still forbids top entry.
BOARD_T = 0.008              # shelf board + wall thickness
WALL_IN = float(os.environ.get("DUALSHELF_WALL_IN", "0.165"))
                             # Env-overridable -- pair it with DUALSHELF_COL_DY.
                             # inner face of each side wall, from SHELF_CY. The original
                             # task used 0.135 -- just beyond the 0.120 m the open gripper
                             # reaches when inserting the outer column (consequence (2)
                             # above) -- and that was enough while the shelf sat on the
                             # left arm's forward axis, because the arm then met both
                             # columns head-on and symmetrically.
                             #
                             # This task offsets the shelf to SHELF_CY = -0.218 so both
                             # arms share a workspace, and the arm consequently always
                             # arrives from the +y side. That squeezes the +y COLUMN
                             # against the +y WALL: measured, the gripper straddling
                             # col1's front slot reached y = -0.093 against an inner wall
                             # face at -0.083 -- 0.0101 m of clearance, versus 0.128 m for
                             # col0. The insert failed there every time (object released
                             # short of the slot and dropped to the table, xy_err 0.042),
                             # and it failed with the neighbouring front slot EMPTY too,
                             # so it was the wall and not the neighbour.
                             # 0.165 restores ~0.040 m on the tight column.
WALL_OUT = WALL_IN + BOARD_T
WALL_FRONT_INSET = 0.012     # the side walls stop this far short of the boards'
                             # leading edge, leaving the mouth fully open so the
                             # gripper bar (which juts a few mm past the front lip on
                             # a deep insert) never meets a wall.
BOARD_DY = WALL_OUT          # floors/roofs run all the way out to cap the walls, so
                             # the shelf is a closed box, not cantilevered boards.
N_TIERS = 3

X_DEEP = LEFT_BASE[0] + DEEP_DX      # -0.044
X_FRONT = LEFT_BASE[0] + FRONT_DX    # -0.099
X_FACE = X_FRONT - FACE_MARGIN       # -0.119  (front edge of every board)
X_BACK_IN = X_DEEP + BIG_R + 0.012   # -0.012  (inner face of the back wall)
X_BACK_OUT = X_BACK_IN + BOARD_T     # -0.004  (outer face; boards end here)

# The shelf stands on a RECESSED pedestal, leaving a toe-kick under the bottom
# board. Two of the small objects sit beside the shelf at roughly the depth of its
# own deep slots, so grasping them swings the 0.150 m-wide gripper bar in under the
# shelf's front corner. A full-footprint plinth made those two picks nearly
# impossible (measured: 2/24 and 1/24 clean). The bar tops out 0.041 m above the
# TCP, i.e. z=0.076 at a small object's grip height, so a toe-kick 0.087 m tall
# clears it with 0.011 m to spare -- and BASE_H=0.095 also lifts the bottom tier's
# own deep slot out of its marginal 4/24.
PLINTH_TOP = BASE_H - BOARD_T        # 0.087 -- toe-kick height
PLINTH_X_FRONT = X_FACE + 0.045      # -0.074
PLINTH_DY = 0.062

# tier -> colour is a task RULE (which colour group belongs on which tier), not a
# visual marking: the shelf itself is left plain wood. The planner is told the
# mapping in the goal text; the evaluator scores against it.
TIER_COLOR_NAME = {0: "red", 1: "green", 2: "blue"}
TIER_IDS = ("tier1", "tier2", "tier3")        # bottom -> top
COLOR_TO_TIER = {v: k for k, v in TIER_COLOR_NAME.items()}

SHELF_BODIES = (
    ["shelf_plinth", "shelf_back", "shelf_side_left", "shelf_side_right"]
    + [f"shelf_board_{i}" for i in range(0, N_TIERS + 1)]   # board_0 = bottom floor
)


def tier_floor_z(tier: int) -> float:
    """World z of the surface objects rest on in `tier` (0=bottom)."""
    return BASE_H + tier * (TIER_GAP + BOARD_T)


def tier_roof_z(tier: int) -> float:
    """World z of the underside of the board above `tier`."""
    return tier_floor_z(tier) + TIER_GAP


def slot_xy(column: int, depth: str) -> tuple[float, float]:
    """Centre of a slot. `column` is 0 (-y side) or 1 (+y side); `depth` is
    "deep" or "front"."""
    x = X_DEEP if depth == "deep" else X_FRONT
    y = SHELF_CY + (COL_DY / 2 if column == 1 else -COL_DY / 2)
    return (x, y)


def slot_grip_z(tier: int, size: str) -> float:
    """Gripper-site height for placing a `size` object into `tier`."""
    return tier_floor_z(tier) + GRIP_H[size]


def standoff_xy(column: int, depth: str):
    """Where an insert starts from: on the slot's own approach line (base -> slot),
    pulled back to STANDOFF_DX. Returns (standoff_xy, approach_unit, slot_dist);
    `approach_unit` is the horizontal base->slot direction the insert -- and the
    retreat, reversed -- travels along.

    NOTE an axis-aligned approach (standoff directly in front of the slot, travelling
    +x along the shelf's own axis) was tried here and REVERTED. The reasoning was sound
    -- with SHELF_CY = -0.218 the slots sit 18.7-34.5 deg off the base's forward axis, so
    a radial approach enters the tier mouth at an angle -- but measured, it did not help
    the insert it was meant to fix (small_red_2: xy_err 0.0419 vs 0.0423 radial, i.e.
    unchanged) and it REGRESSED a deep insert that had been working (big_blue_2 went from
    seated to tipping over mid-slide). The off-axis entry is evidently not what breaks
    that insert; see the retreat instead.
    """
    sx, sy = slot_xy(column, depth)
    dx, dy = sx - LEFT_BASE[0], sy - LEFT_BASE[1]
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    return ((LEFT_BASE[0] + ux * STANDOFF_DX, LEFT_BASE[1] + uy * STANDOFF_DX),
            (ux, uy), n)


def shelf_aabb() -> tuple[float, float, float, float, float, float]:
    """(x_lo, x_hi, y_lo, y_hi, z_lo, z_hi) of the whole shelf. Used to check that
    a CARRIED object never gets dragged into it: has_self_collision only sees the
    ARM (against itself or a named body), never the thing clamped in its fingers --
    the exact blind spot near_wall exists to cover in the tidy task."""
    return (X_FACE, X_BACK_OUT, SHELF_CY - BOARD_DY, SHELF_CY + BOARD_DY,
            0.0, tier_floor_z(N_TIERS))


# ---- object layout ---------------------------------------------------------- #
# Every object starts in the LEFT arm's own reach annulus, as a polar (r, theta)
# around its base -- theta = 0 is the base's forward direction (+x), which is where
# the shelf sits, so objects fan out to either side of it.
#
# BIG objects are on the INNER ring (r=0.37), SMALL ones on the OUTER ring (0.45).
# That is not decoration: it makes the task's OWN rule ("all the big ones first")
# physically true on the table as well as in the shelf. Reaching an outer small
# object drives the gripper out through r~0.32-0.45, straight through where an inner
# big object stands -- so a planner that grabs a small one early doesn't just lose
# points, it knocks the big one over.
#
# The blocking is GLOBAL, not per-colour, and that is what fixes the task's ordering
# rule. Measured (clean grasp solutions out of 16 random restarts, avoiding the shelf
# and every other object), for each small object with different sets of bigs removed:
#
#                       no bigs removed   its own colour's bigs removed   all bigs removed
#     small_red_1             0/16                    0/16                     8/16
#     small_green_1           0/16                    0/16                     8/16
#     small_blue_1            0/16                    0/16                     7/16
#     ... (same for all six)
#
# Clearing a small's own colour buys nothing: the gripper bar is 0.150 m across, so a
# big object anywhere within ~12 deg of the approach ray is in the way, and with 2
# bigs per colour spread across the fan no colour ever owns its neighbours. Hence the
# rule the goal text states, and the scripted planner obeys, is the global one --
# EVERY big object before ANY small object. The shelf's own depth ordering (deep
# before front, within a tier) then follows for free.
#
# theta is bounded on BOTH sides. The outer bound is +-60 deg (the tidy task has a
# working placement at 50 deg off axis, and the table's y half-width caps the fan).
# The INNER bound is the shelf's own angular shadow: the shelf spans x in
# [-0.119, -0.004] directly ahead of the base, so from the base it subtends roughly
# +-14 deg, and any object inside that cone -- or close enough that the 0.150 m-wide
# gripper reaching it clips the overhanging boards -- is ungraspable. Measured the
# hard way: a first layout put two small objects at theta=+-19 deg on the outer
# ring, which lands them at x=-0.044 (0.075 m UNDER the board overhang); the lift
# jammed the gripper against shelf_board_0 and the object never left the table.
# So the bigs start no closer than 30 deg and the smalls no closer than 33 deg to
# the axis. shelf_clear() below is the actual invariant; these angles satisfy it.
# The shelf now occupies the -y half of the table (SHELF_CY = -0.218), so EVERY object
# spawns on the +y side. Indices 0 and 1 are MIRRORED to the right arm (RIGHT_SPAWNS
# below); 2..5 stay with the left. Colours and ids are unchanged from the single-arm task
# -- only positions move -- because the evaluator, planner and goal text key off colour.
#
# Angles are chosen against three constraints, all measured:
#   * APPROACH CORRIDOR. The handoff point sits at bearing +2.5 deg from LEFT_BASE and
#     FARTHER out (r 0.439) than either spawn ring (0.37 / 0.44), so anything at a similar
#     bearing stands between the arm and the staged object. The 0.150 m gripper bar fouls
#     within ~12 deg of the approach ray, so the innermost left spawn is held at 20 deg --
#     a 17.5 deg corridor. (Measured the hard way at 5.8 deg: the left arm could not get a
#     clean grasp at staging at all, and it took removing BOTH neighbours to recover.)
#   * TABLE EDGE. y stays inside +-0.370: the outermost small (0.39 @ 70 deg) lands at
#     y = 0.347, and the outermost big (0.37 @ 70 deg) at y = 0.329.
#
# ALL SIX BIGS SPAWN RIGHT; ALL SIX SMALLS SPAWN LEFT.
# The bigs are what must go in FIRST (they take the deep slots, and a front object seals
# the deep behind it). Putting every one of them in the RIGHT arm's exclusive zone -- the
# arm that cannot reach the shelf at all -- makes the relay the task's BOTTLENECK rather
# than a side-path: nothing can be shelved until six consecutive hand-offs have run.
# Bigs: r 0.37 (the right arm's proven pick ring), 5..70 deg in 13 deg steps. They start at
# 5 rather than 0 because shelf_clear() demands y >= -0.020 with the shelf at
# SHELF_CY = -0.218; a = 0 lands at y = -0.019 (margin 0.001), a = 5 gives 0.033.
# Smalls: r 0.39, 20..70 deg in 10 deg steps. Min pairwise gap over all twelve is 0.068 m.
#
# NOTE ON THE ORDERING RULE. In the one-arm shelf task "every big before any small" is
# enforced TWICE: by the shelf (a front object blocks the deep behind it) AND by the table
# (reaching an outer small sweeps the gripper through an inner big). Splitting the sizes
# across the two arms removes the TABLE half -- with no bigs on the left, the smalls are
# freely graspable from the start. The shelf half still holds, so the rule is still real,
# but its CHARACTER changes: placing a small early is no longer physically impossible, it
# is a silent and permanent mistake that seals that tier's deep slot. A harder test of
# planning, but a different one.
BIG_POLAR = [(0.37, 5.0), (0.37, 18.0), (0.37, 31.0),          # all six -> RIGHT arm
             (0.37, 44.0), (0.37, 57.0), (0.37, 70.0)]
BIG_COLORS = ["green", "red", "blue", "green", "blue", "red"]

SMALL_POLAR = [(0.39, 20.0), (0.39, 30.0), (0.39, 40.0),       # all six -> LEFT arm
               (0.39, 50.0), (0.39, 60.0), (0.39, 70.0)]
SMALL_COLORS = ["blue", "green", "red", "blue", "red", "green"]


def _polar(r: float, deg: float) -> tuple[float, float]:
    a = math.radians(deg)
    return (LEFT_BASE[0] + r * math.cos(a), LEFT_BASE[1] + r * math.sin(a))


# ---- dual-arm: give the RIGHT arm some work -------------------------------- #
# The shelf sits in the LEFT arm's exclusive zone by construction (SHELF_CY is the left
# base's own y, and every slot distance is radial from LEFT_BASE), so only the left arm
# can ever LOAD it. The right arm's role is therefore SUPPLY: these objects spawn where
# only the right arm can reach them, so getting them into the shelf requires a relay --
# RIGHT picks and stages -> LEFT picks from staging and inserts.
#
# It is EVERY BIG -- the six objects that must be shelved FIRST. Measured, all six are
# RIGHT-only (dR = 0.370, dL = 0.570..0.883) and all six pass shelf_clear():
#   big_green_1 (+0.100,+0.013)   big_green_2 (+0.203,+0.238)
#   big_red_1   (+0.117,+0.095)   big_blue_2  (+0.267,+0.291)
#   big_blue_1  (+0.152,+0.172)   big_red_2   (+0.342,+0.329)
# So the shelf cannot begin to be filled until six hand-offs have run; the relay is the
# task, not a garnish. The six smalls stay LEFT-only and go in directly.
#
# NOTE shelf_clear() is LEFT-ARM-CENTRIC: its `in_front` branch (x <= X_FACE - 0.005) can
# never hold for a +x spawn, so every right-side object must clear on `beside`
# (|y - SHELF_CY| >= 0.198). With the shelf at SHELF_CY = -0.218 that means y >= -0.020,
# which is what pins the lowest big to 5 deg rather than 0.
RIGHT_SPAWNS = {"big_green_1", "big_red_1", "big_blue_1",
                "big_green_2", "big_blue_2", "big_red_2",
                "small_blue_1", "small_blue_2"}   # the two BLUE blockers live here too


def _polar_right(r: float, deg: float) -> tuple[float, float]:
    """Mirror of `_polar` about x = 0: same (r, deg) fan, anchored on RIGHT_BASE and
    opening toward -x, so the angles keep their meaning (deg = 0 faces the shelf)."""
    a = math.radians(deg)
    return (RIGHT_BASE[0] - r * math.cos(a), RIGHT_BASE[1] + r * math.sin(a))


def spawn_side(object_id: str) -> str:
    """Which arm can reach this object where it STARTS. The Environment uses this to
    decide whether a placement needs the relay; the planner never sees it."""
    return "right" if object_id in RIGHT_SPAWNS else "left"


def shelf_clear(x: float, y: float) -> bool:
    """True if an object at (x, y) can be grasped and lifted without the gripper
    fouling the shelf. Satisfied one of two ways: the object is IN FRONT of the
    boards' leading edge (nearer the base in x), so a straight-up lift never rises
    into a board; OR it is far enough to the SIDE in y that neither the object nor
    the 0.150 m-wide gripper straddling it overlaps the shelf's y-span. An object
    that is both inside the board x-footprint AND within the y-span is under the
    overhang, and lifting it jams the gripper on the tier floor above."""
    in_front = x <= X_FACE - 0.005
    beside = abs(y - SHELF_CY) >= BOARD_DY + 0.055
    return in_front or beside


# ---- OBSTRUCTED LAYOUT (explicit, not a regular fan) ------------------------ #
# The starting state is deliberately NOT all-accessible. Two objects stand in front of
# objects that must be shelved BEFORE them, so the arm has to lift the blocker out of the
# way first and set it down somewhere harmless.
#
# The blocking mechanism is the one this task already measured: an object on the INNER
# ring fouls the 0.150 m gripper reaching the OUTER ring at the same bearing, at a radial
# gap of 0.070 (0/16 clean grasps in the original scan). The original shelf put bigs inner
# and smalls outer, which ALIGNS with "bigs first" and so never forced a detour. Here two
# pairs are INVERTED -- a SMALL inner, a BIG outer:
#
#     small_blue_1  (0.37 @  5 deg)  blocks  big_green_1 (0.44 @  5 deg)
#     small_green_1 (0.37 @ 27 deg)  blocks  big_red_1   (0.44 @ 32 deg)
#
# A small cannot be shelved until its tier's DEEP slot is filled, and those deeps belong to
# the very bigs it is blocking -- so the blocker cannot simply be put away. The only legal
# move is to relocate it on the table, and (measured) there is NO permanently free pocket
# on either side: 12 objects at 0.070 spacing saturate both reach annuli, while setting an
# object down safely needs 0.120 of clearance. The space has to be CREATED: shelve an
# unblocked big first, then move the blocker into the position it vacated. Sequencing the
# shelving against the clearing is the planning problem.
#
# (Verified for the first clear: shelving big_red_2 frees 0.37 @ 90 deg, which is 0.122
# from every remaining object and has nothing outside it to obstruct.)
# NOTE the fan starts at 25 deg, not 0. The relay's transport runs out along the bearing
# of the staging point (8.8 deg from the RIGHT base), so anything within ~12 deg of that
# ray gets swept by the carrying arm: a pair parked at 5 deg was displaced by the FIRST
# relay, which silently un-blocked the pair and made the obstruction disappear before the
# planner ever met it.
# THE BLUE TIER IS FULLY DEADLOCKED AT THE START, and that is what forces a detour.
#
# A small may be shelved as soon as EITHER deep in its tier is filled (the env offers a
# front slot behind any filled deep). So blocking just ONE of a colour's two bigs is not
# enough -- the planner simply shelves the other big, that fills a deep, and the blocker
# becomes directly placeable. (Measured: an earlier one-big-blocked layout never forced a
# single aside move.)
#
# So BOTH blue bigs sit on the outer ring, each blocked by one of the two blue smalls on
# the inner ring at the same bearing. Now, at the start:
#   * neither blue big is reachable (each has its blue small in front of it);
#   * neither blue small is shelvable (no blue deep is filled yet);
# -> the tier cannot advance at all until a blue small is lifted out of the way and set
# down elsewhere. That is the "aside" move, and it is unavoidable. The green and red bigs
# are free on the inner ring, so their tiers fill normally; only blue is knotted.
# SPREAD, the piece the one-arm shelf needed and this scene never had. There, widening the
# shelf ALONE scored 10/12 and only became 12/12 with the cylinders fanned wider to match --
# every partial version failed. Scaling the bearing (rather than adding a fixed offset)
# spreads the whole fan at once, so two neighbours can never be pushed onto each other.
# Defaults 1.0 = the shipped layout.
SPREAD = float(os.environ.get("DUALSHELF_ANG_SCALE", "1.0"))


def _fan(rows):
    return [(r, th * SPREAD, oid) for r, th, oid in rows]


RIGHT_OUTER = _fan([(0.44, 25.0, "big_blue_1"), (0.44, 45.0, "big_blue_2")])
RIGHT_INNER = _fan([(0.37, 25.0, "small_blue_1"),     # blocks big_blue_1
                    (0.37, 45.0, "small_blue_2"),     # blocks big_blue_2
                    (0.37, 62.0, "big_green_1"), (0.37, 78.0, "big_green_2"),
                    (0.37, 94.0, "big_red_1"), (0.37, 110.0, "big_red_2")])
LEFT_SPAWNS_POLAR = _fan([(0.38, 28.0, "small_green_1"), (0.38, 46.0, "small_green_2"),
                          (0.38, 64.0, "small_red_1"), (0.38, 82.0, "small_red_2")])

# Ground-truth record of the two INVERTED pairs: each small blocks the SAME-COLOUR big it
# shares a tier with. Documentation/tests only -- the Environment and the scripted control
# both compute blocking live from positions via obstructed_by(), so this is not on the
# control path (and must not drift into being relied on: a moved object changes the truth).
BLOCKS = {"small_blue_1": "big_blue_1", "small_blue_2": "big_blue_2"}


BLOCK_CONE_DEG = 12.0     # the 0.150 m gripper bar fouls anything within ~this of the ray
BLOCK_MIN_DR = 0.03       # ...and only if it is meaningfully NEARER the base
PLACE_GAP = 0.12          # measured: setting an object down closer than this topples the
                          # neighbour (the tidy-shelf park-spot lesson)


def _right_polar(x: float, y: float) -> tuple[float, float]:
    """(radius, bearing-deg) of a point about the RIGHT base, in the same convention
    _polar_right uses (bearing 0 points at the shelf)."""
    dx, dy = x - RIGHT_BASE[0], y - RIGHT_BASE[1]
    return math.hypot(dx, dy), math.degrees(math.atan2(dy, -dx))


def obstructed_by(target: str, positions: dict[str, tuple[float, float]]) -> list[str]:
    """Which objects stand between the RIGHT arm and `target`, given live `positions`.

    An object blocks if it is within BLOCK_CONE_DEG of the approach bearing AND at least
    BLOCK_MIN_DR nearer the base -- the gripper reaching past it fouls it. Only right-side
    objects can block: anything beyond the arm's own reach is never in the way.
    """
    if target not in positions:
        return []
    r_t, b_t = _right_polar(*positions[target])
    if r_t > 0.50:
        # a LEFT-side object: the left arm fetches it, so right-arm geometry says nothing
        # about whether it is reachable. Without this the whole left group reads as
        # "blocked" simply for being far from the right base.
        return []
    out = []
    for oid, p in positions.items():
        if oid == target:
            continue
        r_o, b_o = _right_polar(*p)
        if r_o > 0.50:                       # not in the right arm's workspace at all
            continue
        if r_o < r_t - BLOCK_MIN_DR and abs(b_o - b_t) < BLOCK_CONE_DEG:
            out.append(oid)
    return out


def aside_spots() -> list[tuple[float, float]]:
    """Candidate points for temporary right-arm parking."""
    return [_polar_right(r, th) for r, th, _ in RIGHT_OUTER + RIGHT_INNER]


def free_aside_spots(positions: dict[str, tuple[float, float]]) -> list[tuple[float, float]]:
    """Table positions a blocker can be set down in RIGHT NOW, given what is still out.

    A spot qualifies only if it is one of the layout's own right-side spawn positions that
    is currently EMPTY (so it is known-reachable and known-clear of the shelf), sits at
    least PLACE_GAP from everything still on the table, and does not itself obstruct any
    remaining object. There is deliberately no permanently-free pocket -- 12 objects
    saturate both annuli -- so this returns nothing until something has been shelved.
    """
    out = []
    for p in aside_spots():
        if any(math.hypot(p[0] - q[0], p[1] - q[1]) < PLACE_GAP for q in positions.values()):
            continue
        r_p, b_p = _right_polar(*p)
        if any(_right_polar(*q)[0] > r_p + BLOCK_MIN_DR
               and abs(_right_polar(*q)[1] - b_p) < BLOCK_CONE_DEG
               and _right_polar(*q)[0] <= 0.50
               for q in positions.values()):
            continue                          # standing here would block something else
        out.append(p)
    return out


# START-POSE RANDOMISATION -- same policy as the one-arm shelf, and the same clamps,
# which were arrived at there by measurement rather than taste:
#     +-0.020 m radius -> a real run scored 0/12 (objects pushed outside the reach band)
#     +-0.010 m        -> 11/12
#     +-0.005 m        -> 12/12 on seeds 1, 2, 3
# Jitter is polar about each object's OWN arm's base, so the bearing it gets approached
# from is preserved; the radius clamp is what keeps it inside the validated reach band.
LAYOUT_R_SIGMA = float(os.environ.get("DUALSHELF_LAYOUT_R_SIGMA", "0.0025"))
LAYOUT_TH_SIGMA = float(os.environ.get("DUALSHELF_LAYOUT_TH_SIGMA", "1.0"))
LAYOUT_R_MAX = float(os.environ.get("DUALSHELF_LAYOUT_R_MAX", "0.005"))
LAYOUT_TH_MAX = float(os.environ.get("DUALSHELF_LAYOUT_TH_MAX", "2.0"))
LAYOUT_MIN_SEP = float(os.environ.get("DUALSHELF_LAYOUT_MIN_SEP", "0.070"))


def sample_object_table(seed: int | None = None) -> list[tuple[str, str, str, float, float]]:
    """The 12 objects, nudged off their validated poses -- or the validated poses.

    `seed=None` returns the exact shipped layout, so recorded demos and every score
    measured against them stay reproducible. Rejection-sampled on `shelf_clear` (the task's
    own liftability predicate) and a minimum separation, with the polar clamps holding each
    object in the reach band its group was validated in."""
    if seed is None:
        return _build_object_table()
    rng = random.Random(seed)
    groups = [(RIGHT_OUTER, _polar_right), (RIGHT_INNER, _polar_right),
              (LEFT_SPAWNS_POLAR, _polar)]
    for _ in range(400):
        rows: list[tuple[str, str, str, float, float]] = []
        ok = True
        for spawns, to_xy in groups:
            for r0, th0, oid in spawns:
                for _try in range(200):
                    dr = max(-LAYOUT_R_MAX, min(LAYOUT_R_MAX, rng.gauss(0.0, LAYOUT_R_SIGMA)))
                    dth = max(-LAYOUT_TH_MAX, min(LAYOUT_TH_MAX, rng.gauss(0.0, LAYOUT_TH_SIGMA)))
                    x, y = to_xy(r0 + dr, th0 + dth)
                    if not shelf_clear(x, y):
                        continue
                    if any(math.hypot(x - px, y - py) < LAYOUT_MIN_SEP
                           for _i, _c, _s, px, py in rows):
                        continue
                    rows.append((oid, oid.split("_")[1], oid.split("_")[0], x, y))
                    break
                else:
                    ok = False
                    break
            if not ok:
                break
        if ok and len(rows) == 12:
            rows.sort(key=lambda t: (t[2] != "big", t[0]))
            return rows
    return _build_object_table()


def _build_object_table() -> list[tuple[str, str, str, float, float]]:
    """[(object_id, color_name, size, x, y)] -- the 12 movable objects."""
    rows: list[tuple[str, str, str, float, float]] = []
    for r, th, oid in RIGHT_OUTER + RIGHT_INNER:
        x, y = _polar_right(r, th)
        rows.append((oid, oid.split("_")[1], oid.split("_")[0], x, y))
    for r, th, oid in LEFT_SPAWNS_POLAR:
        x, y = _polar(r, th)
        rows.append((oid, oid.split("_")[1], oid.split("_")[0], x, y))
    # keep the canonical order (all bigs, then all smalls) so downstream indexing and the
    # alias permutation behave exactly as before
    rows.sort(key=lambda t: (t[2] != "big", t[0]))
    return rows


OBJECTS = _build_object_table()
OBJECT_COLOR = {oid: c for oid, c, _s, _x, _y in OBJECTS}
OBJECT_SIZE = {oid: s for oid, _c, s, _x, _y in OBJECTS}
RGBA = {"red": RED, "green": GREEN, "blue": BLUE}


def object_depth_for_size(size: str) -> str:
    """Which depth row a `size` object belongs in. This is the task's size rule, and
    it is also a physical fact: a front-slot object blocks the only path to the deep
    slot behind it, so the big ones have to go in first."""
    return "deep" if size == "big" else "front"


def object_depth(object_id: str) -> str:
    return object_depth_for_size(OBJECT_SIZE[object_id])


def slot_rest_xyz(object_id: str, tier: int, column: int, depth: str) -> tuple[float, float, float]:
    """Where `object_id` physically comes to rest once seated in that slot -- its
    centre, standing on the tier floor."""
    x, y = slot_xy(column, depth)
    _r, h = SIZES[OBJECT_SIZE[object_id]]
    return (x, y, tier_floor_z(tier) + h / 2)


def canonical_slot(object_id: str) -> tuple[int, int, str]:
    """(tier, column, depth) an object ends up in when the task is done correctly.
    Column comes from the trailing index in the name, so the two objects of a
    (colour, size) group land one per column. The Environment picks columns
    dynamically (first free), which for a correct run agrees with this; the
    Evaluator does not depend on which column, only on tier and depth."""
    tier = COLOR_TO_TIER[OBJECT_COLOR[object_id]]
    column = int(object_id.rsplit("_", 1)[1]) - 1
    return tier, column, object_depth(object_id)


BIG_COM_RISE = float(os.environ.get("DUALSHELF_BIG_COM_RISE", "0.040"))
                             # 0.040, raised from 0.030 once the TABLE rolling-friction fix
                             # was enabled for this task (build_model -> ad.retune_table).
                             # That fix stops a fallen cylinder wedging on one end, but it
                             # also lets a big settle squarely on the table before the
                             # grasp, so it gets picked up straighter, placed more
                             # accurately, and stood back up on its ledge -- the same
                             # accuracy-versus-punishment trade-off GRIP_OFF_COMP hits.
                             # Measured with the table fix on:
                             #   0.030 -> up_dot  1.000  stands (punishment gone)
                             #   0.040 -> up_dot -0.002  falls off AND lands flat
                             #   0.050 -> up_dot -1.000  falls but ends up inverted
                             # 0.040 is the value that gives BOTH the fall and a natural
                             # resting pose.
                             # 0.030, and it only works PAIRED with GRIP_OFF_COMP=0 in
                             # aloha_dualshelf_motion. On its own it does nothing (measured
                             # at 0.020 and 0.038: up_dot 0.954 and 0.951, a lean either
                             # way), which is what the previous note here concluded -- but
                             # the conclusion "it does nothing" was wrong, it was only ever
                             # HALF the fix. The other half is that this task compensates
                             # the release point for the grip offset and so sets a big down
                             # dead-centre, where a 7 mm overhang is stable. Remove that
                             # accuracy AND raise the centre of mass and the big finally
                             # leaves the tier: up_dot 0.275, z_err 0.1095 (an 11 cm drop to
                             # the table) versus 1.000 standing before.
                             # Plan 1 re-gated at 12/12 score 1.00, unchanged.
                             # m the BIG cylinder's centre of mass sits ABOVE its centre --
                             # top-heavy, the exact inverse of the bottom-weighting applied
                             # to the small below, and for the same reason: tipping is
                             # decided by radius / centre-of-mass HEIGHT, which can be moved
                             # without touching any dimension the gripper or the slots
                             # depend on.
                             #
                             # Needed because the narrow ledge alone does NOT topple a big
                             # in this task, even though it does in the one-arm one on
                             # identical geometry (up_dot 0.78 there vs 1.000 here). The
                             # difference is the release: the one-arm's retreat drags the
                             # object forward over the overhanging edge, while this task's
                             # shelf sits off to one side so its retreat pulls at an angle.
                             # Two attempts to reproduce that by changing the RELEASE failed
                             # and are worth not repeating: dropping the z compensation got
                             # up_dot to 0.953 (a lean, not a fall), and adding 0.015 m of
                             # extra release height made it MORE stable (1.000) because the
                             # object lands flat and settles instead of being dragged.
                             #
                             # A top-heavy big is unstable only where it is NOT fully
                             # supported. In a DEEP slot it sits square on the board and
                             # stays up; in a FRONT slot 7 mm of its base overhangs the
                             # leading edge and it goes over. That asymmetry is the size
                             # rule's punishment, and it comes from the object rather than
                             # from any special-casing of which placements are "mistakes".
SMALL_COM_DROP = float(os.environ.get("DUALSHELF_SMALL_COM_DROP", "0.024"))
                             # m the SMALL cylinder's centre of mass sits BELOW its centre,
                             # i.e. it is bottom-weighted like a weeble. The other half of
                             # the front-slot punishment: FACE_MARGIN above narrows the ledge
                             # enough to topple a BIG, and this keeps the SMALL upright on
                             # that same ledge. Neither works alone -- a ledge that drops the
                             # big drops the smalls too unless they are weighted low.
                             #
                             # Why moving MASS rather than a dimension: tipping resistance is
                             # radius / centre-of-mass HEIGHT, and the two cylinders were
                             # scaled copies (0.444 vs 0.433, within 2.5%), so no ledge width
                             # could ever separate them. Six attempts that changed a SIZE all
                             # failed, each breaking something else that depended on it.
                             # Height, radius, grip and footprint are untouched here; only
                             # the weight sits low.
                             #
                             # This was 0.0 until the ledge could be narrowed -- see the note
                             # on FACE_MARGIN for why that took until the task's five motion
                             # bugs were fixed. Mirrors aloha_shelf_scene.SMALL_COM_DROP.


def _movable(oid: str, color: str, size: str, x: float, y: float) -> ET.Element:
    r, h = SIZES[size]
    z = TABLE_TOP + h / 2 + 0.002
    # mass/friction copied from the tidy scene's glasses: the whole motion library's
    # grip ramps and settle times were tuned against these values.
    com_z = -SMALL_COM_DROP if size == "small" else BIG_COM_RISE
    return ET.fromstring(
        f'<body name="{oid}" pos="{x:.4f} {y:.4f} {z:.4f}">'
        f'<freejoint/><inertial mass="0.05" pos="0 0 {com_z:.4f}" '
        f'diaginertia="4e-5 4e-5 4e-5"/>'
        f'<geom type="cylinder" size="{r} {h/2}" rgba="{RGBA[color]} 1" '
        f'friction="1 0.5 0.5"/></body>')


def _box(name: str, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, rgba) -> ET.Element:
    cx, cy, cz = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2, (z_lo + z_hi) / 2
    hx, hy, hz = (x_hi - x_lo) / 2, (y_hi - y_lo) / 2, (z_hi - z_lo) / 2
    return ET.fromstring(
        f'<body name="{name}" pos="{cx:.4f} {cy:.4f} {cz:.4f}">'
        f'<geom type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba}" '
        f'contype="1" conaffinity="1"/></body>')


def _shelf_bodies() -> list[ET.Element]:
    """A closed wooden box: plinth + bottom floor + back wall + two side walls +
    one board roofing each tier. Open only at the front, which is the one face the
    side grip enters through. The side walls stand outside the gripper's outer-column
    sweep (see the gripper-geometry note above) and stop short of the front lip."""
    wood = "0.72 0.60 0.44 1"
    y_lo, y_hi = SHELF_CY - BOARD_DY, SHELF_CY + BOARD_DY
    top_z = tier_floor_z(N_TIERS)
    wall_front = X_FACE + WALL_FRONT_INSET
    parts = [
        _box("shelf_plinth", PLINTH_X_FRONT, X_BACK_OUT,
             SHELF_CY - PLINTH_DY, SHELF_CY + PLINTH_DY, 0.0, PLINTH_TOP, wood),
        _box("shelf_board_0", X_FACE, X_BACK_OUT, y_lo, y_hi,
             PLINTH_TOP, BASE_H, wood),                       # bottom tier's floor
        _box("shelf_back", X_BACK_IN, X_BACK_OUT, y_lo, y_hi, BASE_H, top_z, wood),
        _box("shelf_side_right", wall_front, X_BACK_OUT,
             SHELF_CY - WALL_OUT, SHELF_CY - WALL_IN, BASE_H, top_z, wood),
        _box("shelf_side_left", wall_front, X_BACK_OUT,
             SHELF_CY + WALL_IN, SHELF_CY + WALL_OUT, BASE_H, top_z, wood),
    ]
    for t in range(N_TIERS):
        # the board that ROOFS tier t (and floors tier t+1, or caps the shelf)
        parts.append(_box(f"shelf_board_{t+1}", X_FACE, X_BACK_OUT, y_lo, y_hi,
                          tier_roof_z(t), tier_roof_z(t) + BOARD_T, wood))
    return parts


def build_model(seed: int | None = None, output: Path = OUT_MODEL) -> Path:
    tree = ET.parse(ALOHA_DIR / "scene.xml")
    root = tree.getroot()
    wb = root.find("worldbody")
    # Explicitly ON for this task. The shared default is off because the same change cost
    # cube stacking 6/6 -> 3/6 and tidy-up 6/6 -> 4/6 (both rest objects on each other or
    # place to fine tolerances). A shelf task does neither, and the one-arm shelf takes it
    # without complaint -- while WITHOUT it this task shows exactly the artifact the one-arm
    # one used to: a cylinder toppled out of a front slot comes to rest propped on one end
    # with the other in the air, because rolling friction 0.5 (~1000x physical) stops it
    # settling onto its side. See aloha_dualarm_scene.retune_table for why the fix belongs
    # on the TABLE geom and not on the objects.
    ad.retune_table(root, roll=0.0001, priority=1)
    for b in _shelf_bodies():
        wb.append(b)
    for oid, color, size, x, y in sample_object_table(seed):
        wb.append(_movable(oid, color, size, x, y))
    from .stack_scene import _grasp_welds

    root.append(_grasp_welds(OBJECT_SIZE))
    tree.write(output)
    return output


# pose_neutral is identical for any model carrying the vendor arms + extra
# free-jointed bodies (it writes the keyframe into the ARM joints BY NAME and leaves
# every other qpos at its XML default). Reused, not re-implemented.
pose_neutral = ad.pose_neutral
