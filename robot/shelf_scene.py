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
OUT_MODEL = ALOHA_DIR / "shelf_scene.xml"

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
# 0.06 m tall) and DOES need its own closed width -- see GRIP in aloha_shelf_motion.
BIG_R, BIG_H = 0.020, 0.090
SMALL_R, SMALL_H = 0.013, 0.060
# THE SMALL CYLINDER IS ALREADY AT ITS MINIMUM HEIGHT. Do not shorten it.
#
# Tried: 0.045, to break the GEOMETRIC SIMILARITY that defeats every attempt at making the
# front-slot rule physical ("a big put in a front slot must fall; a small must not").
# Tipping resistance is slenderness, radius / centre-of-mass height:
#       big   0.020 / 0.045 = 0.444
#       small 0.013 / 0.030 = 0.433   <- within 2.5% of the big
# The two cylinders are essentially SCALED COPIES, so any test based on stability tips them
# at nearly the same threshold. That single fact is why a thin ledge drops the smalls along
# with the big, why a raised ridge did too, and why widening the big does not work (it
# widens its own base, so the ratio barely moves). See FACE_MARGIN and DEPTH_SEP.
#
# Shortening the small to 0.045 DID work for the shelf: slenderness 0.578, 1.3x the big's,
# and the big still toppled (up_dot 0.773) while the small sat fully supported. It failed
# for a different and unfixable reason -- the GRIPPER. Its fingers reach 0.025 m below the
# grip site, so GRIP_H["small"] cannot drop below 0.035 without scraping a shelf board on
# the way in. On a 0.060 m cylinder that is a comfortable mid-body grasp; on a 0.045 m one
# it is 78% of the way up, gripping near the rim, and the carry stops being reliable --
# measured on the tidy-the-messy-shelf task, which shares these objects: 8/8 (1.00) down to
# 3/8 (0.38), with objects arriving a whole tier out (z_err 0.23).
# So the height that makes the small tip-resistant is below the height the gripper can hold
# properly. 0.060 was chosen for exactly that reason and is the floor.
# BIG_R was 0.020, SMALL_R was 0.013 (briefly 0.010). The front-slot rule -- "only a small
# belongs here; a big put here falls off" -- is a competition for the same millimetres,
# because both sizes are released at the SAME slot centre and the board's leading edge is
# a single position:
#       small stays seated  <=>  FACE_MARGIN - SMALL_R  is comfortably positive
#       big topples         <=>  BIG_R - FACE_MARGIN    >=  ~7 mm  (measured)
# Squeezing FACE_MARGIN down to satisfy the second cost the first: measured 12/12 at
# FACE_MARGIN=0.020 but no fall, versus a reliable fall at 0.013 with tier1's small
# cylinder then dropping off the shelf itself (11/12). Shrinking SMALL_R to buy margin
# back did NOT fix it -- at 0.010 the small still fell, because tier1's real problem is
# that the arm cannot back away there without folding into itself, so it lifts from close
# to the shelf and nudges whatever it just released. A thin margin has nothing to absorb
# that nudge with.
# WIDENING THE BIG WAS TRIED AND FAILED -- recorded so it is not attempted again.
# The idea was to leave the shelf edge at its proven-safe 0.020 and make the big cylinder
# wide enough to overhang on its own. It fails three ways, all measured:
#   * It does not topple. Toppling is a RELEASE-DYNAMICS effect, not a static one (the
#     centre of mass sits FACE_MARGIN behind the edge, always over solid board, so nothing
#     tips merely by standing there). What matters is the FRACTION of the base left
#     unsupported -- and widening the object widens its own base too, so the effect partly
#     cancels. BIG_R=0.028 leaves 29% unsupported and seated perfectly; even 0.032 (37.5%,
#     past the 35% that toppled the 0.020 cylinder) still stood, merely perched 28 mm high.
#     The 35% figure came from moving the BOARD EDGE, and does not transfer to changing the
#     OBJECT, which also changes how the gripper holds and releases it.
#   * It breaks this task's own DEEP placements: at 0.028 several bigs stopped seating.
#   * It breaks the tidy-the-messy-shelf task outright -- 8/8 (1.00) to 0/8 (0.00) --
#     because aloha_tidyshelf_scene.py builds its scene from sh.OBJECTS/sh.SIZES, so these
#     radii ARE its objects, and its table park spots are tuned to the old size.
# Reverted to the proven configuration: BIG_R 0.020, SMALL_R 0.013, FACE_MARGIN 0.020,
# which measures a clean 12/12 here and leaves tidyshelf at 1.00.
# NOTE the coupling: aloha_tidyshelf_scene.py builds its scene from sh.OBJECTS/sh.SIZES,
# so these radii are ALSO the tidy-the-messy-shelf task's objects, and its table park
# spots are tuned to a measured shelf clearance. Re-verify that task after touching this.
# SMALL_R was 0.013. Widened the big/small RADIUS gap (7mm -> 10mm) because the
# front-slot rule ("only a small belongs here; a big put here falls") has no working
# FACE_MARGIN otherwise -- measured, not assumed:
#   * Both sizes are released at the SAME slot centre, so the board's front edge is
#     either behind both centres of mass or in front of both. Static geometry therefore
#     CANNOT discriminate by size here; the observed toppling is a dynamic release
#     effect that only appears once the contact patch is thin.
#   * That makes the two requirements compete for the same millimetres:
#         small stays seated  <=>  FACE_MARGIN - SMALL_R  >=  ~2mm
#         big topples         <=>  BIG_R - FACE_MARGIN    >=  ~7mm
#     With radii 7mm apart the window is EMPTY, and both halves were confirmed by full
#     12-object runs: FACE_MARGIN=0.020 gives a clean 12/12 but the big never falls,
#     FACE_MARGIN=0.013 topples the big reliably but drops BOTH tier1 smalls off the
#     shelf (10/12). Nothing in between satisfies both.
# At SMALL_R=0.010 the window opens: FACE_MARGIN=0.013 leaves a small +3mm of solid
# board while still overhanging a big by 7mm. GRIP_CLOSED["small"] in
# aloha_shelf_motion.py is derived from this radius and moves with it.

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
SHELF_CY = -0.019            # centred on the LEFT arm's forward axis (its base y),
                             # so the two columns are equidistant from the base and
                             # neither one is a harder reach than the other.
COL_DY = float(os.environ.get("SHELF_COL_DY", "0.150"))
                             # column spacing: the open gripper is 0.124 m across,
                             # so a release in one column keeps ~0.03 m off the
                             # neighbouring object's surface.
                             #
                             # WIDENING THIS WAS TRIED (0.150, with WALL_IN 0.175) and
                             # REVERTED -- recorded because the motivation was sound and
                             # the result was not. At 0.110 the columns sit at +/-0.055 and
                             # the gripper bar (|y| <= 0.075 from the TCP) reaches 0.130
                             # from the shelf centre against a wall at 0.135: a 5 mm gap.
                             # Widening turned that into 25 mm and genuinely bought room --
                             # searching 30 IK seeds per slot, the worst of the 24 insert
                             # poses could reach 15.1 mm of daylight at 0.150 versus 0.0 mm
                             # at 0.110 (i.e. at 0.110 at least one slot has NO pose clear
                             # of the wood at all).
                             #
                             # But MEASURED END TO END the wider shelf makes the arm hit it
                             # MORE, not less -- and the widening itself is the cause, not
                             # the clearance rule it was meant to enable. Running the wide
                             # shelf with that rule OFF gives the same regression:
                             #     shipped 0.110/0.135 : 0.53% of steps, 3.13 mm, 12/12
                             #     wide + 10 mm rule   : 5.62% of steps, 5.14 mm, 10/12
                             #     wide, rule OFF      : 6.20% of steps, 5.14 mm, 10/12
                             # THE TWO LOST PLACEMENTS ARE NOT A SHELF PROBLEM. Both failed
                             # at the GRASP, on the table, never reaching the shelf:
                             #   small_red_1 / small_blue_2: "grasp did not lift the object
                             #   (z 0.029->0.029)", xy_err 0.308 -- i.e. never moved.
                             # They are exactly the two objects at x=-0.096, which sit
                             # alongside the shelf at its own depth. Widening runs the boards
                             # out to |y-SHELF_CY| = 0.183 instead of 0.143, closing their
                             # gap to the shelf edge from 0.090 m to 0.050 m -- and the grasp
                             # pose has to clear the shelf (avoid_pick includes it), so there
                             # was no longer room to get the gripper in beside them.
                             # So a wider shelf is fine for the INSERT; it just eats the
                             # table space two cylinders were standing in. Widening again
                             # means moving those two objects outward (or widening less).
                             # The separate contact increase (finger vs shelf_board_0) was
                             # measured but its mechanism was NOT established -- do not
                             # repeat the earlier claim here that the approach "tilts".
                             # Env-overridable so the experiment stays cheap to repeat.
DEPTH_SEP = 0.055            # deep slot centre to front slot centre; the two objects'
                             # surfaces stay 0.022 m apart.
                             #
                             # TRIED AND REVERTED: 0.034, to make the front slot too
                             # shallow to hold a big BEHIND the deep object, so a big put
                             # there would be squeezed forward off the board by hard
                             # geometry rather than by marginal release dynamics. The
                             # arithmetic worked (small cleared the deep object by 1 mm and
                             # kept its full +7 mm board margin; a big overlapped it by
                             # 6 mm) but 1 mm is not enough room for the GRIPPER: the
                             # normal small insert stopped working entirely, never even
                             # reaching the slot. The front slot has to stay wide enough
                             # for the fingers, not just for the object.
                             #
                             # The geometric window itself was real -- small fits behind
                             # the deep object at X_FRONT <= -0.077, a big does not at
                             # X_FRONT > -0.084 -- so if the gripper were slimmer this
                             # would be the right mechanism. It is recorded here because
                             # it is the only approach that did NOT depend on the two
                             # cylinders being distinguishable by stability, which they
                             # are not: their slenderness is 0.444 vs 0.433, within 2.5%,
                             # so they are essentially scaled copies and any test that
                             # tips one tips the other. See FACE_MARGIN and BIG_R for the
                             # attempts that did depend on it, and why each failed.
DEEP_DX = 0.425              # slot distances from the LEFT base along its approach
FRONT_DX = DEEP_DX - DEPTH_SEP   # line (0.370). Both inside the clean reach band.
FACE_MARGIN = float(os.environ.get("SHELF_FACE_MARGIN", "0.013"))
                             # front slot centre to the boards' leading edge. Sized so a
                             # SMALL keeps +3mm of solid board under it while a BIG
                             # overhangs by 7mm and topples on release -- the physical
                             # form of "big goes deep, small goes front", which matters
                             # for planner_picks_slot mode where the LLM can actually
                             # choose to put a BIG here. See SMALL_R's comment for why
                             # the object radii (not this number alone) are what make
                             # both halves satisfiable at once; at the original radii
                             # NO value of this worked. Env-overridable only to keep
                             # A/B runs cheap -- the literal default is the real value.
                             #
                             # Rejected alternative, recorded so it isn't retried: a
                             # raised RIDGE at the front edge (a step only a small
                             # clears). It did topple the big, but it also silently
                             # corrupted DEEP-slot inserts two tiers away -- objects
                             # arrived 57mm short and disturbed, vs 8mm and clean
                             # without it -- because at the upper tiers the arm sags at
                             # full extension and the carried object rides low enough to
                             # catch on anything protruding above the floor. Nothing may
                             # stand proud of a tier floor in the insert path.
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
WALL_IN = float(os.environ.get("SHELF_WALL_IN", "0.175"))
                             # inner face of each side wall, from SHELF_CY. Must track
                             # COL_DY: it needs to stay COL_DY/2 + 0.075 (the gripper bar's
                             # half-width) clear of the centre, so widening one means
                             # widening the other. See COL_DY for the widening experiment
                             # and why it was reverted. Original note:
                             # Just
                             # beyond the 0.120 m the open gripper reaches when
                             # inserting the outer column (see consequence (2) above).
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
    retreat, reversed -- travels along."""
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
BIG_POLAR = [(0.37, 56.0), (0.37, 43.0), (0.37, 30.0),
             (0.37, -30.0), (0.37, -43.0), (0.37, -56.0)]
BIG_COLORS = ["green", "red", "blue", "green", "blue", "red"]

# SMALL_ANG_SPREAD swings every small further AROUND from the shelf's centreline (the shelf
# sits at bearing ~0 from the base), and SMALL_R_EXTRA pushes them further OUT. Both default
# to 0, i.e. the shipped layout.
#
# They exist because the smalls' start poses are what block a WIDER shelf. Widening measured
# 12/12 -> 10/12, and auditing the two lost placements showed neither ever reached the shelf:
# both failed at the GRASP with xy_err 0.308, meaning the object never moved. They are the
# two smalls nearest the shelf's centreline (bearing +-32 deg, x=-0.096), which stand
# alongside it -- widening runs the boards out to |y-SHELF_CY|=0.183 from 0.143 and closes
# their gap to the shelf edge from 0.090 m to 0.050 m, at which point the gripper no longer
# fits beside them. So a wider shelf never hurt the INSERT; it ate the table space these two
# were standing in. Move them and the widening becomes testable on its own merits.
SMALL_ANG_SPREAD = float(os.environ.get("SHELF_SMALL_ANG_SPREAD", "0.0"))   # degrees
SMALL_R_EXTRA = float(os.environ.get("SHELF_SMALL_R_EXTRA", "0.0"))         # m
# ...applied ONLY to smalls inside this bearing, i.e. the ones actually near the shelf.
# Spreading ALL of them was measured and is wrong: at 8 deg the outermost pair goes from
# 48 to 56 deg, which puts it at y=0.346 against a table half-width of 0.370 -- about 11 mm
# of margin -- and small_green_2 fell off the table (z_err 0.983). The inner pair is the
# only one that blocks a wider shelf, so it is the only one that should move.
SMALL_SPREAD_MAX_ANG = float(os.environ.get("SHELF_SMALL_SPREAD_MAX_ANG", "36.0"))

_SMALL_POLAR_BASE = [(0.44, 48.0), (0.44, 40.0), (0.44, 32.0),
                     (0.44, -32.0), (0.44, -40.0), (0.44, -48.0)]


#: Multiply every small's BEARING by this. A scale spreads the whole fan at once and so
#: cannot collide two of them, unlike adding a fixed offset to only the inner pair -- that
#: was measured putting small_red_1 (32+8=40 deg) exactly on top of small_green_1 (40 deg).
#: It does push the outermost further out, which needs table room: at 1.15 the outer small
#: reaches |y|=0.39, past the shipped table's 0.37 half-width, so raise ALOHA_TABLE_HALF_Y
#: with it. Default 1.0 = the shipped fan.
SMALL_ANG_SCALE = float(os.environ.get("SHELF_SMALL_ANG_SCALE", "1.18"))
BIG_ANG_SCALE = float(os.environ.get("SHELF_BIG_ANG_SCALE", "1.12"))


def _spread(r: float, th: float) -> tuple[float, float]:
    if abs(th) > SMALL_SPREAD_MAX_ANG:
        th = th * SMALL_ANG_SCALE
        return (r, th)                       # clear of the shelf already; only scaled
    return (r + SMALL_R_EXTRA,
            th * SMALL_ANG_SCALE + (SMALL_ANG_SPREAD if th >= 0 else -SMALL_ANG_SPREAD))


SMALL_POLAR = [_spread(r, th) for r, th in _SMALL_POLAR_BASE]
BIG_POLAR = [(r, th * BIG_ANG_SCALE) for r, th in BIG_POLAR]
SMALL_COLORS = ["blue", "green", "red", "blue", "red", "green"]


def _polar(r: float, deg: float) -> tuple[float, float]:
    a = math.radians(deg)
    return (LEFT_BASE[0] + r * math.cos(a), LEFT_BASE[1] + r * math.sin(a))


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


# --------------------------------------------------------------------------- #
# START-POSE RANDOMISATION
# --------------------------------------------------------------------------- #
# Jitter is applied in POLAR coordinates about the arm's own base, not in x/y, because
# that is the parameterisation the layout was designed in: every object sits at a chosen
# radius (inside the arm's clean-reach band) and bearing (the angle it gets approached
# from). Nudging r and theta therefore keeps each object in the same posture band it was
# validated in, whereas an x/y nudge of the same size silently rotates it around the base
# and can walk it out of that band -- which is exactly the failure the colour-match task's
# randomiser had to add a bearing constraint to prevent (see aloha_dualarm_scene).
# The RADIUS clamp is the constraint that actually matters, and it is not about spacing.
# Seed 1 at +-0.020 m produced a layout LOOSER than the shipped one on every spacing metric
# (76 mm minimum centre separation versus 61 mm, 9.7 deg minimum same-arc bearing versus
# 8.0) and still died at step 0 with "no collision-free path to the pregrasp", 0/12. What it
# did do was push the radii to 0.357..0.455 where the shipped layout spans 0.370..0.440 --
# outside the reach band this scene was measured in (see the clean-IK scans in the module
# docstring; the arm folds into itself below ~0.34 m and thins out past ~0.46). So the
# radial clamp is held tight enough to stay inside the validated band, and the bearing does
# the visible work of making each layout different.
# Tuning history, measured with REAL runs (a geometry sweep is not evidence here -- 200
# seeds passed one while seed 1 scored 0/12):
#     r_max 0.020, th_max 5.0  -> seed 1  0/12   (radii 0.357..0.455, outside the band)
#     r_max 0.010, th_max 3.0  -> seed 1 11/12   (two smalls missed their FRONT slots)
#     r_max 0.005, th_max 2.0  -> current
# The smalls are what fail first, and that is expected: a small's front slot has ~0 mm of
# spare board (FACE_MARGIN 0.013 against SMALL_R 0.013), so it only seats because it is
# bottom-weighted. Moving its START pose changes the pick, the carry and the approach
# angle, and the knife-edge slot has no tolerance left to absorb that.
LAYOUT_R_SIGMA = float(os.environ.get("SHELF_LAYOUT_R_SIGMA", "0.0015"))   # m
LAYOUT_TH_SIGMA = float(os.environ.get("SHELF_LAYOUT_TH_SIGMA", "0.6"))    # degrees
LAYOUT_R_MAX = float(os.environ.get("SHELF_LAYOUT_R_MAX", "0.003"))        # m, hard clamp
LAYOUT_TH_MAX = float(os.environ.get("SHELF_LAYOUT_TH_MAX", "1.2"))        # deg, hard clamp
LAYOUT_MIN_SEP = float(os.environ.get("SHELF_LAYOUT_MIN_SEP", "0.075"))    # m, centre-to-centre
# Minimum bearing gap between two objects ON THE SAME ARC, i.e. of the same size. This is
# the APPROACH CORRIDOR constraint, and it is the one that separation alone misses: the
# bigs sit on an inner arc (r=0.37, 13 deg apart) and the smalls on an outer one (r=0.44,
# 8 deg apart), so two objects of the same size drifting toward the same bearing means the
# nearer one stands in the gripper's path to the other. Measured: at +-5 deg of jitter,
# seed 1 produced exactly that and the run died at step 0 -- "no collision-free path to the
# pregrasp", 0/12.
#
# Deliberately NOT applied between a big and a small. A small at 32 deg already sits behind
# a big at 30 deg in the shipped layout; that blocking is intended, and the task resolves it
# by picking every big first. Forbidding it would reject the validated layout itself.
LAYOUT_MIN_ARC_SEP = float(os.environ.get("SHELF_LAYOUT_MIN_ARC_SEP", "7.0"))   # degrees


def _jitter_polar(rng, r0: float, th0: float) -> tuple[float, float]:
    dr = max(-LAYOUT_R_MAX, min(LAYOUT_R_MAX, rng.gauss(0.0, LAYOUT_R_SIGMA)))
    dth = max(-LAYOUT_TH_MAX, min(LAYOUT_TH_MAX, rng.gauss(0.0, LAYOUT_TH_SIGMA)))
    return r0 + dr, th0 + dth


def sample_object_table(seed: int | None = None) -> list[tuple[str, str, str, float, float]]:
    """The 12 objects, each nudged off its validated pose -- or the validated poses.

    Rejection-sampled so a scrambled start is still a SOLVABLE one. Every object must:
      1. satisfy `shelf_clear` -- i.e. still be liftable without the gripper fouling the
         shelf. This is the task's own existing predicate, not a new rule invented here.
      2. keep >= LAYOUT_MIN_SEP from every other object, so the gripper (0.150 m across
         when open) has room to straddle one without knocking its neighbour.
      3. stay within the polar clamps, which hold it in its validated reach/approach band.

    `seed=None` returns the exact validated layout, so every recorded demo and all the
    scores measured against it stay reproducible."""
    if seed is None:
        return _build_object_table()
    rng = random.Random(seed)
    base = list(zip(BIG_POLAR, BIG_COLORS, ["big"] * len(BIG_POLAR))) + \
        list(zip(SMALL_POLAR, SMALL_COLORS, ["small"] * len(SMALL_POLAR)))

    for _ in range(400):
        rows: list[tuple[str, str, str, float, float]] = []
        bearings: list[tuple[str, float]] = []      # (size, bearing) accepted so far
        counts: dict[tuple[str, str], int] = {}
        ok = True
        for (r0, th0), color, size in base:
            for _try in range(200):
                r, th = _jitter_polar(rng, r0, th0)
                x, y = _polar(r, th)
                if not shelf_clear(x, y):
                    continue
                if any(math.hypot(x - px, y - py) < LAYOUT_MIN_SEP
                       for _i, _c, _s, px, py in rows):
                    continue
                # Same-arc bearing gap: keeps the approach corridor to each object open.
                if any(sz == size and abs(th - b) < LAYOUT_MIN_ARC_SEP
                       for sz, b in bearings):
                    continue
                n = counts[(color, size)] = counts.get((color, size), 0) + 1
                rows.append((f"{size}_{color}_{n}", color, size, x, y))
                bearings.append((size, th))
                break
            else:
                ok = False
                break
        if ok:
            return rows
    # Never emit a layout that failed its own constraints -- an unsolvable scene would be
    # scored as though the planner had failed it.
    return _build_object_table()


def _build_object_table() -> list[tuple[str, str, str, float, float]]:
    """[(object_id, color_name, size, x, y)] -- the 12 movable objects."""
    rows: list[tuple[str, str, str, float, float]] = []
    counts: dict[tuple[str, str], int] = {}
    for (r, th), color in zip(BIG_POLAR, BIG_COLORS):
        n = counts[(color, "big")] = counts.get((color, "big"), 0) + 1
        x, y = _polar(r, th)
        rows.append((f"big_{color}_{n}", color, "big", x, y))
    for (r, th), color in zip(SMALL_POLAR, SMALL_COLORS):
        n = counts[(color, "small")] = counts.get((color, "small"), 0) + 1
        x, y = _polar(r, th)
        rows.append((f"small_{color}_{n}", color, "small", x, y))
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


# MuJoCo's friction triple is [SLIDING, TORSIONAL, ROLLING] -- three different things that
# a single "1 0.5 0.5" hides. The inherited value gave a cylinder a ROLLING friction of 0.5,
# where physically plausible values are 1e-4..1e-2, so a cylinder knocked onto its side
# stopped dead the instant it landed instead of rolling. That is why the punished big in
# plan 2 just lies there next to the shelf.
#
# Only the ROLLING term is loosened. SLIDING stays at 1.0 because this task carries objects
# by grip friction alone (there is no weld anywhere in the shelf motion code), and TORSIONAL
# stays at 0.5 so a gripped cylinder cannot spin about the pinch axis and arrive rotated.
# A cylinder standing on its flat end does not roll regardless -- rolling resistance only
# comes into play once it is on its side, which is exactly the case we want to look real.
SLIDE_FRICTION = float(os.environ.get("SHELF_SLIDE_FRICTION", "1.0"))
TORSION_FRICTION = float(os.environ.get("SHELF_TORSION_FRICTION", "0.5"))
ROLL_FRICTION = float(os.environ.get("SHELF_ROLL_FRICTION", "0.5"))
# ROLLING FRICTION WAS 0.5, AND THAT IS WHY A TOPPLED CYLINDER LAY THERE PROPPED ON ONE
# END instead of flat -- reported from the viewer as "one edge touches the table and the
# other is floating, is there an invisible object?". There was not; it had exactly one
# contact, with the table.
#
# The trap: these object geoms declare condim=3, and at condim=3 MuJoCo ignores the
# torsional and rolling terms -- so reading the OBJECT alone says rolling friction cannot
# matter. It does, because a contact takes the MAX condim of the two geoms, and the TABLE
# is condim=6. Dumping the real contact settles it:
#     cylinder(condim3) <-> table(condim6)  =>  contact dim 6, friction [1, 1, .5, .5, .5]
# i.e. rolling friction 0.5 fully active, ~1000x a physical value (1e-4..1e-2). A cylinder
# that cannot roll cannot settle onto its side; it wedges at whatever angle it landed and
# creeps, taking 800 s of sim time to move 9 degrees.
#
# Measured, dropping a big off a front slot and letting it settle:
#     0.5     -> up_dot -0.3318, ends 29.9 mm apart   (visibly propped up)
#     0.0001  -> up_dot +0.0020, ends  0.2 mm apart   (flat)
# SLIDING stays 1.0 (this task carries objects by grip friction alone, with no weld) and
# TORSIONAL stays 0.5 so a gripped cylinder cannot spin about the pinch axis.
#: Rolling friction the TABLE imposes, via geom priority. This is where the leaning-cylinder
#: bug actually lives, and fixing it here rather than on the objects is what keeps the rest
#: of the task untouched. Where the object's own 0.5 is live:
#:    object <-> table    condim 6  -> yes, and it wedges a fallen cylinder on one end
#:    object <-> fingers  condim 6  -> yes, and the GRIP and the plan-2 topple depend on it
#:    object <-> shelf    condim 3  -> no, rolling is ignored there entirely
#: So lowering it on the OBJECT fixes the lean but also changes the grip, which measurably
#: stopped the plan-2 bigs toppling. A priority geom on the table supplies the contact
#: parameters outright for object-vs-table only, leaving the fingers and shelf alone.
TABLE_ROLL_FRICTION = float(os.environ.get("SHELF_TABLE_ROLL_FRICTION", "0.0001"))
TABLE_PRIORITY = int(os.environ.get("SHELF_TABLE_PRIORITY", "1"))

CONDIM = int(os.environ.get("SHELF_CONDIM", "3"))
#: Correct cylinder inertia instead of the inherited isotropic "4e-5 4e-5 4e-5" (which is a
#: SPHERE's, and left smalls resisting rotation about their own axis 16x too strongly). It
#: is the physically right value, but it barely moved the leaning-cylinder artifact it was
#: tried on (28.8 mm of end-to-end tilt vs 29.9 mm), so it is OFF until a full task run
#: confirms it does not disturb grasp/carry dynamics that were tuned against the old value.
TRUE_INERTIA = os.environ.get("SHELF_TRUE_INERTIA", "0") not in ("0", "false", "False")
# A tilted cylinder touches a flat table along its END RIM -- geometrically a single point,
# and one contact point cannot level a body. Measured: a cylinder dropped off a front slot
# lands at ~19 deg and then rotates toward flat at a CONSTANT 0.0104 up_dot per 50k steps
# with |vel| pinned at 0.00011 and its 0.23 mm penetration never resolving -- 800 s of sim
# time and still leaning, which is a solver creep, not settling. `margin` makes contacts
# register before the geoms actually touch, so a near-flat cylinder gets contacts along its
# length instead of one at the rim. MEASURED: 0.008 does produce 3 contacts and cuts the
# creep velocity from 0.00011 to 0.00004, but it does NOT level the cylinder (29.3 mm of
# tilt vs 28.8) and it makes every object HOVER by the margin -- resting z rises from
# 0.0323 to 0.0406, which looks worse on camera than the lean does. Left at 0.
GEOM_MARGIN = float(os.environ.get("SHELF_GEOM_MARGIN", "0.0"))

# THE CAUSE OF THE LEANING-CYLINDER ARTIFACT. A `cylinder` primitive resting tilted on a
# plane touches along its END RIM, and MuJoCo generates a SINGLE contact point for that.
# One point cannot level a body, so the end sinks ~1.4 mm into the table and the cylinder
# is held there: measured stable at 19.6 deg, absorbing a 0.5 rad/s angular nudge and
# returning to the same lean, with the contact normal force exactly equal to the weight
# (0.4905 N) and -- the giveaway -- ZERO rotational constraint force, despite that force
# acting 35.7 mm from the centre of mass, which should be 0.0175 N.m of toppling torque.
# `box` is here to A/B that diagnosis: MuJoCo generates up to 4 contacts for box-plane, so
# if multi-point contact is really the missing ingredient a box settles flat immediately.
COLLISION_SHAPE = os.environ.get("SHELF_COLLISION_SHAPE", "cylinder")


def _shape_size(r: float, h: float) -> str:
    """Geom size string for whichever collision primitive is selected."""
    if COLLISION_SHAPE == "box":
        return f"{r} {r} {h/2}"
    return f"{r} {h/2}"
# solref is [timeconst, dampratio]; dampratio 1.0 is critically damped. Bounciness was the
# next suspect and it is not the answer either -- 1.0 / 0.3 / 0.1 all leave the toppled
# cylinder within 40-115 mm of where it fell.
#
# ALL of these were swept because a viewer asked why the punished cylinder does not roll
# off the table. It does not, and no contact parameter will make it: a topple is a ROTATION
# ABOUT THE SHELF LIP, so the centre of mass travels almost straight DOWN. There is no
# mechanism turning the fall into forward motion, and the ~5-11 cm it does move is all the
# horizontal momentum the pivot imparts. Making it roll further needs horizontal ENERGY
# (the arm actually striking it) or less DISTANCE to cover (the shelf nearer a table edge),
# not different friction. Values below are the validated ones; the knobs stay for sweeping.
SOLREF_T = float(os.environ.get("SHELF_SOLREF_T", "0.02"))
SOLREF_D = float(os.environ.get("SHELF_SOLREF_D", "1.0"))

TABLE_HALF_Y = float(os.environ.get("SHELF_TABLE_HALF_Y", "0.46"))
                        # broader than the vendor 0.37, because the cylinders are fanned
                        # wider (SMALL_ANG_SCALE / BIG_ANG_SCALE) to keep the arm clear of
                        # the shelf, and the original table had no room for that -- the
                        # outermost small already sat 24 mm from the edge and spreading it
                        # threw one on the floor.
BIG_COM_RISE = float(os.environ.get("SHELF_BIG_COM_RISE", "0.030"))
                        # m the BIG cylinder's centre of mass sits ABOVE its centre --
                        # top-heavy, the exact inverse of SMALL_COM_DROP below and for the
                        # same reason: tipping is decided by radius / centre-of-mass HEIGHT,
                        # which moves without touching a single dimension the gripper or the
                        # slots depend on.
                        #
                        # DEFAULT 0 because the shipped geometry does not need it -- a big
                        # released in a front slot already topples. It exists for the wider
                        # -shelf / spaced-cylinder configuration, where the arm picks more
                        # cleanly, therefore places more accurately, therefore sets the big
                        # down dead-centre where a 7 mm overhang is stable, and the
                        # punishment quietly stops firing (measured: 1 of 3 bigs falling
                        # instead of 3 of 3, while the SCORE still read 2/8 both times --
                        # the cascade rule makes the score blind to this, so always check
                        # per-object up_dot). The dual-arm shelf hit exactly this and needed
                        # the same lever; see aloha_dualshelf_scene.BIG_COM_RISE.
SMALL_COM_DROP = float(os.environ.get("SHELF_SMALL_COM_DROP", "0.024"))
                             # m the SMALL cylinder's centre of mass sits BELOW its centre.
                             #
                             # Raised from 0.018 to 0.024 after a full 12-object run scored
                             # 11/12 on exactly one object. At FACE_MARGIN 0.013 with
                             # SMALL_R 0.013 a small's front edge sits EXACTLY on the
                             # board's leading edge -- zero margin -- so a small that
                             # arrives even slightly tilted has nothing to spare. Measured:
                             # small_red_1 was released at up_dot 0.9932 (a 6.7 deg tilt)
                             # and toppled off; small_red_2, into the identical row one
                             # column over, arrived upright and seated fine.
                             #
                             # Nothing caught it because nothing had gone wrong in the
                             # arm's terms: plex.disturbed() tolerates up_tol=0.02 and that
                             # tilt is 0.0068, so the placement read as undisturbed and the
                             # cylinder simply fell over afterwards, on its own. The escape
                             # legs were not the culprit -- an added settle-before-deciding
                             # pass changed the outcome not at all (byte-identical trace),
                             # which is what proved the object had been protected all along.
                             # At 0.024 the CoM sits 6 mm above the base (ratio 2.167,
                             # 4.9x the big's 0.444), enough to self-right from that tilt.
                             # This only ever makes the SMALL more stable, and the small is
                             # never the object that is supposed to fall.
                             # This is what finally makes the front-slot rule physical, and
                             # it works where six geometric attempts failed (see FACE_MARGIN,
                             # SMALL_H, BIG_R, DEPTH_SEP) because it changes the only
                             # quantity that actually decides tipping WITHOUT touching any
                             # dimension something else depends on.
                             #
                             # Tipping resistance is radius / centre-of-mass HEIGHT. The two
                             # cylinders were scaled copies -- 0.444 vs 0.433, within 2.5% --
                             # so no ledge, ridge or slot width could separate them. Every
                             # fix for that tried to change a SIZE, and each one collided
                             # with something: shrinking the small broke the gripper's reach
                             # (its fingers hang 0.025 m below the grip site, so a shorter
                             # body gets gripped near its rim), widening the big destroyed
                             # tidyshelf outright, narrowing the slot left no room for the
                             # fingers.
                             # Moving the MASS down touches none of that: same 0.060 m
                             # height, same 0.013 m radius, same grip, same footprint, same
                             # table park spots -- so tidyshelf, which shares these objects,
                             # sees an identical scene. Only the weight sits low, like a
                             # weeble. At 0.018 m the small's ratio becomes 1.083 against
                             # the big's 0.444: 2.4x harder to tip, from one number.
                             # Physically ordinary, too -- a bottom-weighted object.


def _movable(oid: str, color: str, size: str, x: float, y: float) -> ET.Element:
    r, h = SIZES[size]
    z = TABLE_TOP + h / 2 + 0.002
    # mass/friction copied from the tidy scene's glasses: the whole motion library's
    # grip ramps and settle times were tuned against these values.
    com_z = -SMALL_COM_DROP if size == "small" else BIG_COM_RISE
    # INERTIA. The inherited "4e-5 4e-5 4e-5" is isotropic -- a SPHERE's inertia, applied
    # to both cylinder sizes regardless of their dimensions. For a solid cylinder the
    # correct values are m(3r^2+h^2)/12 about the two transverse axes and m*r^2/2 about its
    # own axis, which for these objects means:
    #     big   3.875e-5  3.875e-5  1.000e-5   (model had Izz 4x too large)
    #     small 1.625e-5  1.625e-5  2.500e-6   (model had Izz 16x too large)
    # A cylinder that resists turning about its own axis 16x more than it should is a
    # cylinder that does not roll or settle the way one looks like it should.
    m = 0.05
    if TRUE_INERTIA:
        ixx = m * (3 * r * r + h * h) / 12.0
        izz = m * r * r / 2.0
        inertia = f"{ixx:.6e} {ixx:.6e} {izz:.6e}"
    else:
        inertia = "4e-5 4e-5 4e-5"
    return ET.fromstring(
        f'<body name="{oid}" pos="{x:.4f} {y:.4f} {z:.4f}">'
        f'<freejoint/><inertial mass="{m}" pos="0 0 {com_z:.4f}" '
        f'diaginertia="{inertia}"/>'
        f'<geom type="{COLLISION_SHAPE}" size="{_shape_size(r, h)}" rgba="{RGBA[color]} 1" '
        f'condim="{CONDIM}" solref="{SOLREF_T} {SOLREF_D}" margin="{GEOM_MARGIN}" '
        f'friction="{SLIDE_FRICTION} {TORSION_FRICTION} {ROLL_FRICTION}"/></body>')


def _box(name: str, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, rgba) -> ET.Element:
    cx, cy, cz = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2, (z_lo + z_hi) / 2
    hx, hy, hz = (x_hi - x_lo) / 2, (y_hi - y_lo) / 2, (z_hi - z_lo) / 2
    # LEAVE THE BOARDS' CONTACT PARAMETERS ALONE. Tried giving them priority + condim=6 so
    # the shelf could keep a high rolling friction while the table got a low one, and it
    # broke placement immediately -- the very first insert failed, the cylinder ending up
    # 0.40 m below its tier. The reason is that boards default to condim=3, so an
    # object-vs-board contact has ALWAYS ignored rolling friction; forcing condim=6 here
    # switched it on for the first time and made every seat unstable. Rolling friction was
    # only ever live against the TABLE, which is condim=6 -- so that is where it has to be
    # fixed. See build_model, which retunes the table geom instead.
    return ET.fromstring(
        f'<body name="{name}" pos="{cx:.4f} {cy:.4f} {cz:.4f}">'
        f'<geom type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba}" '
        f'contype="1" conaffinity="1"/></body>')


def _shelf_bodies(face_margin: float | None = None) -> list[ET.Element]:
    """A closed wooden box: plinth + bottom floor + back wall + two side walls +
    one board roofing each tier. Open only at the front, which is the one face the
    side grip enters through. The side walls stand outside the gripper's outer-column
    sweep (see the gripper-geometry note above) and stop short of the front lip.

    `face_margin` overrides the module's FACE_MARGIN for THIS shelf only, so a task that
    shares these objects can still have a different front ledge. Only the boards' leading
    edge moves; the SLOT CENTRES do not, because X_FRONT is defined from the base's
    approach distance and is independent of the margin. So an object placed in a given
    slot lands in exactly the same place either way -- only the amount of board in front
    of it changes.

    This exists because the front ledge is the one shelf dimension the two tasks that use
    this scene genuinely disagree about. The shelf task wants it NARROW (0.013): that is
    what makes a big cylinder overhang and topple out of a front slot, which is its size
    rule's whole physical punishment. Tidy-the-messy-shelf wants it WIDE (0.020): its
    objects are not bottom-weighted, its scoring has nothing to do with toppling, and the
    narrow ledge measurably costs it -- 7/8 at 0.013 against 8/8 at 0.020, A/B tested on
    the same seed. Neither is wrong; they are different tasks. Parameterising the one
    dimension they disagree on is cheaper and far less fragile than forking the scene, and
    it keeps the objects, slots, tiers and reach geometry identical between them."""
    fm = FACE_MARGIN if face_margin is None else float(face_margin)
    x_face = X_FRONT - fm
    plinth_x_front = x_face + 0.045
    wall_front = x_face + WALL_FRONT_INSET
    wood = "0.72 0.60 0.44 1"
    y_lo, y_hi = SHELF_CY - BOARD_DY, SHELF_CY + BOARD_DY
    top_z = tier_floor_z(N_TIERS)
    parts = [
        _box("shelf_plinth", plinth_x_front, X_BACK_OUT,
             SHELF_CY - PLINTH_DY, SHELF_CY + PLINTH_DY, 0.0, PLINTH_TOP, wood),
        _box("shelf_board_0", x_face, X_BACK_OUT, y_lo, y_hi,
             PLINTH_TOP, BASE_H, wood),                       # bottom tier's floor
        _box("shelf_back", X_BACK_IN, X_BACK_OUT, y_lo, y_hi, BASE_H, top_z, wood),
        _box("shelf_side_right", wall_front, X_BACK_OUT,
             SHELF_CY - WALL_OUT, SHELF_CY - WALL_IN, BASE_H, top_z, wood),
        _box("shelf_side_left", wall_front, X_BACK_OUT,
             SHELF_CY + WALL_IN, SHELF_CY + WALL_OUT, BASE_H, top_z, wood),
    ]
    for t in range(N_TIERS):
        # the board that ROOFS tier t (and floors tier t+1, or caps the shelf)
        parts.append(_box(f"shelf_board_{t+1}", x_face, X_BACK_OUT, y_lo, y_hi,
                          tier_roof_z(t), tier_roof_z(t) + BOARD_T, wood))
    return parts


def _retune_table(root) -> bool:
    """Give the table geom priority and a sane rolling friction. See TABLE_ROLL_FRICTION.

    The table ships at condim=6, so it is the one surface where the objects' inherited
    rolling friction of 0.5 (about 1000x a physical value) actually applies -- and a
    cylinder that cannot roll cannot settle onto its side, so a toppled one stays wedged on
    one end with the other in the air. Marking the table `priority` makes ITS parameters
    define the contact, so this is fixed without touching the objects, which would also
    change how they behave in the gripper."""
    if TABLE_PRIORITY <= 0:
        return False
    for geom in root.iter("geom"):
        if geom.get("name") == "table":
            geom.set("priority", str(TABLE_PRIORITY))
            geom.set("condim", "6")
            geom.set("friction", f"{SLIDE_FRICTION} {TORSION_FRICTION} {TABLE_ROLL_FRICTION}")
            return True
    return False


def build_model(seed: int | None = None, output: Path = OUT_MODEL) -> Path:
    # LEFT-ARM-ONLY scene: this task never moves the right arm, so shipping it means a
    # second robot standing motionless beside the shelf for the whole run. The variant is
    # generated from the real scene by scripts/_gen_left_only_scene.py (re-run that after
    # editing models/aloha/aloha.xml or its actuator/keyframe includes) -- removing an arm
    # also means trimming the neutral keyframe, which MuJoCo sizes against the model and
    # rejects outright if it does not match.
    tree = ET.parse(ALOHA_DIR / "scene_left_only.xml")
    root = tree.getroot()
    wb = root.find("worldbody")
    _retune_table(root)
    ad.widen_table(root, half_y=TABLE_HALF_Y)   # room to space the cylinders apart
    for b in _shelf_bodies():
        wb.append(b)
    for oid, color, size, x, y in sample_object_table(seed):
        wb.append(_movable(oid, color, size, x, y))
    from .stack_scene import _grasp_welds

    root.append(_grasp_welds(OBJECT_SIZE, arms=("left",)))
    tree.write(output)
    return output


# pose_neutral is identical for any model carrying the vendor arms + extra
# free-jointed bodies (it writes the keyframe into the ARM joints BY NAME and leaves
# every other qpos at its XML default). Reused, not re-implemented.
pose_neutral = ad.pose_neutral
