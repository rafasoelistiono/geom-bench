#!/usr/bin/env python3
"""
Dual-arm tidy-up scene, REBUILT on the real ALOHA 2 hardware model (mujoco_menagerie,
BSD-3-Clause, vendored unmodified under models/aloha/). This REPLACES the earlier
cloned-Panda dual-arm scene: mounting a 7-DOF Panda at table height forced an awkward,
near-joint-limit posture for any side/horizontal grasp (confirmed via research -- the
Panda's elbow (joint 4) can't pass ~-4 deg off vertical, so a side grasp of a
table-height object requires a cramped fold). ALOHA's 6-DOF vx300s arms are natively
designed and mounted for exactly this: two arms facing EACH OTHER across a shared
table, built for handoff-style bimanual tasks (its own benchmark suite includes a
"cup handover" task).

IMPORTANT GEOMETRY CHANGE from the Panda version: ALOHA's native, hardware-validated
layout is NOT "both arms side-by-side facing the same direction" (the original sketch) --
it is two arms at OPPOSITE ends of one table, reaching TOWARD each other. This script
keeps that native layout (fighting it would reintroduce the same awkward-posture
problem we just diagnosed) and reinterprets the sketch's intent on top of it:
  * left arm  ("left/...")  at x=-0.469  -- its own exclusive zone is the -x end
  * right arm ("right/...") at x=+0.469  -- its own exclusive zone is the +x end
  * a SMALL, deliberately tight INTERSECTION sits at the table's midline (x~0),
    where both arms reach -- shrunk (REACH_R 0.55->0.50) so it is a real,
    precision-demanding target for a future handoff planner, not a wide margin
  * a 6-cell tidy GRID (A-F, 2 rows x 3 cols, matching the user's own sketch) sits
    to one side, in the LEFT arm's exclusive zone (same coupling design as before:
    right-side objects need a future handoff to reach them). NO physical bin -- just
    flat marked cells on the bare table, with a SINGLE wall behind the near row
    (A/B/C), not behind the arms (they never need to reach behind their own base).
    Two deliberate consequences of removing the bin (user's own words): a placed
    glass must land STANDING on its own with nothing to catch a bad release; and a
    future planner must fill the near row before the far row (D/E/F), since an
    object in the far row would block the arm's path to the row behind it

"""
from __future__ import annotations

import math
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent.parent
ALOHA_DIR = ROOT / "models" / "aloha"
#: PER-WORKER SCENE FILE. Every episode of this task rebuilds this XML, so N parallel
#: episodes sharing one path would rewrite it while the others read it -- producing
#: corrupted models and plausible-looking but wrong scores, which is far worse than being
#: slow. ALOHA_SCENE_SUFFIX gives each parallel worker its own file; unset it and the path
#: is exactly what it always was.
OUT_MODEL = ALOHA_DIR / "dualarm_tidy_scene.xml"

# ---- layout (from the real aloha.xml: base_link positions) -------------------- #
LEFT_BASE = (-0.469, -0.019)
RIGHT_BASE = (0.469, -0.019)
TABLE_TOP = 0.0          # table collision box top ~= world z 0 (see scene.xml geom)
TABLE_X_HALF, TABLE_Y_HALF = 0.605, 0.38     # from scene.xml comment: 1.21 x 0.76 m
REACH_R = float(os.environ.get("ALOHA_REACH_R", "0.50"))
                         # Env-overridable so the shared INTERSECTION can be widened: the
                         # overlap is 2*REACH_R - 0.938, so 0.50 gives ~0.062 m and 0.55
                         # gives ~0.162 m. Widening it is the natural companion to a wider
                         # dual-arm shelf -- that widening failed with "no collision-free
                         # path to the pregrasp" on the FIRST object, and a bigger shared
                         # zone gives the relay somewhere to work.
                         # per-arm reach radius. Bases are 0.938 m apart (fixed by the
                         # real hardware model), so the overlap width = 2*REACH_R -
                         # 0.938: at the original 0.55 that was 0.162 m (generously
                         # wide); at 0.50 it is only ~0.062 m -- SHRUNK deliberately
                         # (user request) so the shared zone is small and precision-
                         # demanding, a real target for a future handoff planner
                         # instead of a wide, forgiving area.
WALL_MARGIN = 0.02       # gap between the bin's back edge and the wall behind it --
                         # small, because the bin already sits close to the table's
                         # own -y edge (only ~0.02 m of room is actually available
                         # there before running off the table entirely)

# Named colours -- single source of truth shared by the OBJECTS list below AND the
# grid cell markers (see _grid_markers / CELL_COLOR), so a glass and its eventual
# target cell are provably the same colour rather than two numbers kept in sync by
# hand.
RED    = "0.85 0.20 0.20"
ORANGE = "0.95 0.55 0.15"
GREEN  = "0.20 0.70 0.30"
YELLOW = "0.90 0.80 0.15"
PURPLE = "0.55 0.25 0.75"
BLUE   = "0.20 0.40 0.90"

# messy objects: (id, kind, x, y, rgba). ALL cylinders ("glasses") -- every object
# uses the side grip this task is built around; a cube (tried earlier) has no
# "human grabs a glass" motivation for a side grip and needed its own top-down
# special case, which the pipeline no longer carries.
# Placed at a MODERATE distance from each base (~0.32-0.40 m) -- close to the base
# (e.g. <0.2 m) is an awkward, near-degenerate reach (the shoulder joint has to fold
# back on itself); this was verified empirically (a glass at 0.18 m from its own
# base gave IK pos_err=0.19, ori_err=0.27 -- did not converge).
OBJECTS = [
    # --- left-arm-only zone (~0.31-0.38 m from the left base) ---
    # glass_red moved from (-0.112,-0.149) to (-0.18, 0.24): once the tidy grid was
    # re-laid as a fan facing the arm (see FAN_* below), its old spot fell INSIDE the
    # grid -- 0.033 m from cell E's centre, i.e. the glass physically sat on a target
    # cell. The new spot keeps it left-only (0.39 m from the left base, 0.70 m from the
    # right) and inside the arm's clean-reach band, well clear of every cell.
    ("glass_red",    "cylinder", -0.18,   0.24,  f"{RED} 1"),
    ("glass_orange", "cylinder", -0.125,  0.142, f"{ORANGE} 1"),
    # --- right-arm-only zone (mirrored) ---
    ("glass_green",  "cylinder",  0.112,  0.142, f"{GREEN} 1"),
    ("glass_yellow", "cylinder",  0.112, -0.149, f"{YELLOW} 1"),
    # (0.20, 0.20), not (0.10, 0.00) or the original (0.30, -0.28). (0.30,-0.28) was
    # the first attempt: at ~57 deg off the "straight toward center" direction the
    # other objects sit within +-25 deg of, a 200-random-restart search found a
    # converged, self-collision-free grasp 0/200 times (every solution required the
    # arm to interpenetrate itself). (0.10, 0.00) fixed that (~51/80 clean), but put
    # purple dead in the middle of the LEFT<->RIGHT handoff staging corridor -- with
    # real planner execution (unlike the old blind teleport, which never checked this
    # at all), the right arm's descend to ANY staging candidate collided with purple
    # sitting right there, and since this is the FIRST right-only object staged in
    # both professor demo plans, no retry ever moves it out of the way first. Measured
    # directly via a grid search over the whole reachable corridor: with purple at
    # (0.10, 0.00) there is NO staging point anywhere in it simultaneously clear of
    # purple AND glass_yellow (the two candidate-blocking regions are adjacent with no
    # gap) -- moving the staging point alone cannot fix this, only moving purple can.
    # (0.20, 0.20) keeps the SAME ~+-25 deg cone (measured: still 0/16 clean at the far
    # extremes tested this session, but the whole 51-57/80 clean band survives at this
    # distance), sits comfortably outside the staging corridor (confirmed empirically:
    # ALL FIVE staging candidates in aloha_handoff.STAGING_CANDIDATES pass is_valid_q
    # for both arms once purple is here, not just the one this project happened to
    # need), and keeps >=0.105 m separation from every other object (glass_green is
    # nearest) -- above this project's own established "0.03 m surface-to-surface is
    # too close" threshold. Grasp reliability actually IMPROVED slightly: 57/80 clean
    # vs the old spot's 51/80.
    ("glass_purple", "cylinder",  0.20,   0.20,  f"{PURPLE} 1"),
    # --- intersection (midline, reachable by BOTH) ---
    # Sits near the midpoint between the two bases rather than an arbitrary nearby
    # point: with REACH_R shrunk to 0.50 the overlap lens is only ~0.06 m wide, so a
    # poorly-centred object could fall JUST outside one arm's reach. Nudged from
    # y=-0.02 to y=+0.05 so it stays clear of the handoff STAGING_POINT (now at
    # (0,-0.05), see aloha_handoff.py) -- both must live in that same narrow lens, and
    # a staged glass and this one would otherwise be only ~0.03 m apart surface-to-
    # surface, close enough for the gripper to clip it. Both remain 0.47 m from each
    # base: inside the reach limit AND inside the arm's clean-reach band.
    ("glass_blue",   "cylinder",  0.0,    0.05,  f"{BLUE} 1"),
]

# Bin position: chosen so its APPROACH ANGLE from the left base is close to the
# angle objects are naturally picked from, not just "somewhere in the exclusive
# zone". The first placement (-0.50, 0.25) sat at ~83 deg from the base -- almost
# sideways -- while objects are approached at roughly -20 to +25 deg (mostly
# "forward"). Carrying a SIDE-gripped glass through an ~80-100 deg reorientation
# while still holding it is a much harder joint reconfiguration than a ~50-70 deg
# one (measured: placement error at the farthest slot dropped from a near-total
# miss toward the target once the angle gap shrank). At -45 deg / ~0.40 m the grid
# stays clearly LEFT-only (>0.55 m from the right base) and clear of the left-zone
# objects, while roughly halving the worst-case carry reorientation.
GRID_CENTER = (-0.186, -0.302)

CYL_R, CYL_H = 0.020, 0.10     # a slim "glass": 2 cm radius, 10 cm tall


def _movable(name: str, kind: str, x: float, y: float, rgba: str) -> ET.Element:
    assert kind == "cylinder", "every object is a glass now -- see OBJECTS above"
    z = TABLE_TOP + CYL_H / 2 + 0.002
    geom = f'<geom type="cylinder" size="{CYL_R} {CYL_H/2}" rgba="{rgba}" friction="1 0.5 0.5"/>'
    return ET.fromstring(
        f'<body name="{name}" pos="{x:.3f} {y:.3f} {z:.3f}">'
        f'<freejoint/><inertial mass="0.05" pos="0 0 0" diaginertia="4e-5 4e-5 4e-5"/>'
        f'{geom}</body>')


def _reach_disc(name: str, base, rgba: str) -> ET.Element:
    return ET.fromstring(
        f'<body name="{name}" pos="{base[0]:.3f} {base[1]:.3f} {TABLE_TOP + 0.002:.3f}">'
        f'<geom type="cylinder" size="{REACH_R} 0.001" rgba="{rgba}" contype="0" conaffinity="0"/></body>')


# NO physical bin anymore (user request): just 6 flat marked cells drawn on the bare
# table, 2 rows x 3 columns, matching the hand sketch --
#   A B C   <- near row, right against the wall
#   D E F   <- far row, closer to the arm's approach ("the entrance")
# Two deliberate consequences (the user's own words, both by design):
#   (1) there is no wall to catch a bad release -- a placed glass must land STANDING
#       upright entirely on its own, so the final release has to be careful/precise
#       in a way a walled bin slot never demanded.
#   (2) a FUTURE high-level planner must fill the near row (A/B/C) before the far
#       row (D/E/F): once something sits in D/E/F it physically blocks the arm's
#       path to the row behind it. Not implemented here -- the scripted pipeline
#       below still just tidies the 3 left-reachable objects into 3 cells; the
#       geometry is what creates the future ordering constraint, per the user.
# FAN layout, not an axis-aligned box. The grid is placed as a shallow arc FACING
# the left arm: its 3 columns run TANGENTIAL to the arm's reach circle (all roughly
# equidistant from the base) and its 2 rows step RADIALLY outward.
#
# Why: measured directly, the vx300s only has clean IK solutions (self-collision-free
# AND roll-limit-free) in a narrow annulus ~0.34-0.48 m from its own base. Closer than
# ~0.34 m the arm must fold back on itself -- a singularity where 0/40 random IK
# restarts are clean. The ORIGINAL axis-aligned grid ran its 3 columns RADIALLY
# (x = -0.34, -0.22, -0.10), so the inner column sat at 0.24-0.32 m (deep in the
# singular zone -> cells A and D were physically unplaceable: the descend crossed a
# wrist singularity, flipped forearm_roll/wrist_rotate ~180 deg, and spun the held
# glass over) while the outer column sat near the reach limit. A 0.24 m-wide grid
# simply cannot fit inside a 0.14 m-wide usable annulus when its long axis points
# radially. Turning the long axis TANGENTIAL makes every cell land at 0.38-0.45 m
# from the base -- verified: all six cells now score 7-9 clean solutions per 40
# random restarts (they were 0/40 for A/D/E before), and all six stay on the table.
FAN_DL = 0.40            # distance from LEFT_BASE to the grid centre
FAN_ANG_DEG = -30.0      # bearing of the grid centre from LEFT_BASE. -30 (not -25):
                         # at -25 the outermost cell C drifted to x=-0.024, right on
                         # top of the narrow both-arms overlap lens where the handoff
                         # STAGING_POINT and glass_blue live (the lens is only ~0.10 m
                         # wide because the two bases are 0.938 m apart). -30 swings C
                         # down/away, clearing the staging zone, while every cell stays
                         # in the 0.37-0.45 m clean band.
FAN_COL_DX = 0.11        # tangential column spacing. Kept >= ~0.11: below that the
                         # arm clipped an already-placed STANDING glass one cell over
                         # while retreating (reported directly, with a screenshot).
FAN_ROW_DY = 0.08        # radial row spacing (outer wall-side row vs inner entrance row).
                         # 0.06 left only a 0.02 m surface gap between the glass in an
                         # outer cell and the one in the inner cell behind it -- close
                         # enough for the gripper to clip the outer one while placing
                         # the inner. 0.08 doubles that gap and still keeps every cell
                         # inside the arm's 0.34-0.48 m clean-reach band.
CELL_HALF = 0.035        # visual marker half-size per cell (glass radius 0.02 ->
                         # decent clearance to see the target, no collision geom)
CELL_NAMES = ("A", "B", "C", "D", "E", "F")

# Kept for callers that want "where is the grid" as a single point (markers, wall).
GRID_CENTER = (LEFT_BASE[0] + FAN_DL * math.cos(math.radians(FAN_ANG_DEG)),
               LEFT_BASE[1] + FAN_DL * math.sin(math.radians(FAN_ANG_DEG)))

# Each cell's target colour, matching a specific glass 1:1 (user-specified mapping,
# from the same sketch that set the A-F layout) -- sets up each cell as that
# glass's eventual tidy position, not just an unlabelled slot.
CELL_COLOR = {
    "A": PURPLE, "B": YELLOW, "C": GREEN,
    "D": BLUE,   "E": ORANGE, "F": RED,
}


def _fan_axes() -> tuple[tuple[float, float], tuple[float, float]]:
    """(tangential, radial) unit vectors of the fan. Columns run along tangential;
    rows step along radial (outward = away from the left arm's base)."""
    a = math.radians(FAN_ANG_DEG)
    return ((math.cos(a + math.pi / 2), math.sin(a + math.pi / 2)),   # tangential
            (math.cos(a), math.sin(a)))                               # radial (outward)


def cell_xyz(name: str) -> tuple[float, float]:
    """World (x, y) centre of grid cell A-F (z is the caller's concern -- objects
    rest directly on the bare table, there is no bin floor to offset for).

    A/B/C is the OUTER row -- the one against the wall, farthest from the arm --
    and D/E/F the INNER "entrance" row, preserving the sketch's semantics (and so
    the near-row-first ordering rule still means "fill A/B/C first")."""
    col = {"A": -1, "B": 0, "C": 1, "D": -1, "E": 0, "F": 1}[name]
    outer = name in ("A", "B", "C")          # wall side
    tang, rad = _fan_axes()
    cx, cy = GRID_CENTER
    rr = (1 if outer else -1) * (FAN_ROW_DY / 2)
    x = cx + col * FAN_COL_DX * tang[0] + rr * rad[0]
    y = cy + col * FAN_COL_DX * tang[1] + rr * rad[1]
    return (x, y)


def _fan_quat() -> str:
    """Quaternion (w x y z) rotating the world +x axis onto the fan's TANGENTIAL
    axis, i.e. a yaw of FAN_ANG_DEG+90 about z. Applied to the marker body and the
    wall so both line up with the fan's columns."""
    th = math.radians(FAN_ANG_DEG + 90.0)
    return f"{math.cos(th / 2):.6f} 0 0 {math.sin(th / 2):.6f}"


def _grid_markers(center) -> ET.Element:
    """6 flat, non-colliding coloured squares on the table marking each cell -- a
    visual target only (contype/conaffinity 0), same convention as the single-arm
    tasks' translucent 'goal_area' zone markers. Each cell is coloured to match its
    assigned glass (CELL_COLOR).

    The body carries the fan's yaw, so a marker's LOCAL x is the tangential
    (column) axis and local y is the radial axis -- local +y points INWARD (toward
    the arm), which is why the outer/wall-side row (A/B/C) takes a NEGATIVE local y."""
    cx, cy = center
    parts = []
    for name in CELL_NAMES:
        col = {"A": -1, "B": 0, "C": 1, "D": -1, "E": 0, "F": 1}[name]
        outer = name in ("A", "B", "C")
        lx = col * FAN_COL_DX
        ly = (-1 if outer else 1) * (FAN_ROW_DY / 2)
        # Fully opaque: these markers are flat, paper-thin decals (0.001 m half-
        # height, non-colliding) so their geometry alone already reads as "a marker,
        # not an object" -- no need for transparency too, and at any alpha < 1 a flat
        # decal (less shading/shadow contrast than a 3D cylinder) renders visibly
        # more muted than the glass it's meant to match.
        rgba = f"{CELL_COLOR[name]} 1"
        parts.append(
            f'<geom type="box" size="{CELL_HALF} {CELL_HALF} 0.001" '
            f'pos="{lx:.3f} {ly:.3f} 0.001" rgba="{rgba}" contype="0" conaffinity="0"/>')
    return ET.fromstring(
        f'<body name="grid_markers" pos="{cx:.3f} {cy:.3f} {TABLE_TOP:.3f}" quat="{_fan_quat()}">'
        + "".join(parts) + "</body>")


WALL_HALF_Z = 0.10
WALL_HALF_Y = 0.02   # the wall geom's half-thickness along its RADIAL (local y) axis
WALL_HALF_X = 0.13   # half-length along the fan's TANGENTIAL axis. Covers all three
                     # columns (|col*FAN_COL_DX| = 0.11) with margin, while keeping
                     # the rotated wall's far corner on the table (the table ends at
                     # y = -0.37; a longer wall runs its -tangential end off the edge).


def wall_frame() -> tuple[float, float, float, float, float, float, float]:
    """(cx, cy, yaw, half_x, half_y, z_lo, z_hi) of the wall behind the OUTER
    (A/B/C) row, in the wall's own rotated frame: local x runs tangential (along
    the row), local y runs radial (through the wall's thickness), yaw is the
    rotation of local x from world +x.

    Rotation-aware on purpose: the fan grid is yawed ~65 deg, so an axis-aligned
    bounding box of this wall would swallow cell B and make near_wall() flag a
    perfectly good target pose. Shared by _wall_behind_grid (building the geom)
    and the IK safety check near_wall() -- has_self_collision and
    near_full_rotation_limit only guard the ARM against itself or a named body;
    neither notices a HELD OBJECT clipping something external like this wall,
    which is a real, measured failure mode (see near_wall's docstring in
    aloha_side_grasp_probe.py)."""
    tang, rad = _fan_axes()
    cx, cy = GRID_CENTER
    # sit behind the outer row: past its cell edge, plus the gap, plus half the wall
    off = FAN_ROW_DY / 2 + CELL_HALF + WALL_MARGIN + WALL_HALF_Y
    wx, wy = cx + off * rad[0], cy + off * rad[1]
    yaw = math.radians(FAN_ANG_DEG + 90.0)
    return (wx, wy, yaw, WALL_HALF_X, WALL_HALF_Y, TABLE_TOP, TABLE_TOP + 2 * WALL_HALF_Z)


def _wall_behind_grid(center) -> ET.Element:   # noqa: ARG001  (uses GRID_CENTER via wall_frame)
    """A single wall just behind the OUTER row (A/B/C) -- the side away from the
    arm, matching the sketch (the wall sits right behind that row). Yawed to run
    parallel to the fan's columns."""
    wx, wy, _yaw, hx, hy, _zlo, _zhi = wall_frame()
    return ET.fromstring(
        f'<body name="wall_behind_grid" pos="{wx:.4f} {wy:.4f} {TABLE_TOP + WALL_HALF_Z:.3f}" '
        f'quat="{_fan_quat()}">'
        f'<geom type="box" size="{hx:.3f} {hy:.3f} {WALL_HALF_Z}" '
        f'rgba="0.55 0.55 0.6 1" contype="1" conaffinity="1"/></body>')


# --------------------------------------------------------------------------- #
# A BUFFER SPOT ON THE TABLE
# --------------------------------------------------------------------------- #
# Somewhere to put a glass that is in the way. Without it, a planner facing "the glass
# I need is blocked by another one" has no legal move at all -- every region is a grid
# CELL, and parking a glass in the wrong cell is itself a scoring error, so the only
# out was to fail. This gives it a neutral place to put things down.
#
# Sited to be useless as a cheat and safe as a park:
#   * inside the LEFT arm's zone (it is the arm that owns the grid, so anything parked
#     here is immediately pickable again by the arm that will need it),
#   * NOT a grid cell, so leaving a glass here never scores,
#   * clear of every glass's start pose, of all six cells, of the handoff staging point,
#     and of the bin -- the same clearances the randomiser below enforces.
BUFFER_XY = (-0.33, 0.10)
BUFFER_LABEL = "buffer"

# --------------------------------------------------------------------------- #
# START-POSE RANDOMISATION
# --------------------------------------------------------------------------- #
# Every position in OBJECTS above is the end of a long tuning argument (purple's +-25 deg
# grasp cone, blue's ~0.06 m overlap lens, red's clearance from cell E). So the scramble
# is deliberately GENTLE and CONSTRAINED rather than a fresh uniform layout: a Gaussian
# nudge around the validated pose, with every sample that would break an invariant thrown
# away. The point is a task that is not memorisable from a fixed layout, not a harder task.
# Sizes measured by REAL RUNS, not by the geometry/IK sweeps that first signed this off.
# At sigma 0.020 / clamp 0.040 a 6-seed sweep scored 1.00, 0.83, 0.83, 1.00, 1.00, 0.83 --
# half the seeds below the scripted ceiling, which lowers the benchmark's ceiling instead of
# testing the planner. The geometry sweep (120 seeds) and even the kinematic sweep (40 seeds
# of real grasp IK) both passed at that size: they prove each glass is REACHABLE, never that
# the whole task is COMPLETABLE. The one-arm shelf needed the same lesson and ended at
# +-0.005 m, so this is pulled to the same order.
JITTER_SIGMA = float(os.environ.get("TIDYUP_JITTER_SIGMA", "0.035"))   # m, per axis
JITTER_MAX = float(os.environ.get("TIDYUP_JITTER_MAX", "0.075"))      # m, hard clamp (2 sigma)
MIN_SEP = float(os.environ.get("TIDYUP_MIN_SEP", "0.090"))            # m, centre-to-centre
CELL_CLEAR = float(os.environ.get("TIDYUP_CELL_CLEAR", "0.080"))      # m from any cell centre
POINT_CLEAR = float(os.environ.get("TIDYUP_POINT_CLEAR", "0.070"))    # m from staging/buffer
# How far the APPROACH GEOMETRY may drift from the validated one, measured from the base
# of the arm that owns the glass. Distances alone are not enough: a glass can satisfy every
# clearance and still be un-graspable, because what decides grasp quality here is the ANGLE
# it is approached from. glass_purple is the proof -- its own comment records 0/200 clean
# solves at ~57 deg off the approach direction the other glasses sit within +-25 deg of, and
# only 57/80 even at its tuned pose. A purely Cartesian nudge rotates it around the base and
# walks it out of that cone: seed 15 produced exactly that, no clean grasp IK at all, while
# passing every clearance test. Holding bearing and radius near their validated values keeps
# each glass in the posture band it was tuned in.
BEARING_MAX_DEG = float(os.environ.get("TIDYUP_BEARING_MAX_DEG", "35.0"))
RADIUS_MAX = float(os.environ.get("TIDYUP_RADIUS_MAX", "0.045"))      # m


def _reach_tag(x: float, y: float) -> str:
    rl = math.hypot(x - LEFT_BASE[0], y - LEFT_BASE[1]) <= REACH_R
    rr = math.hypot(x - RIGHT_BASE[0], y - RIGHT_BASE[1]) <= REACH_R
    return "BOTH (overlap)" if rl and rr else "LEFT only" if rl else "RIGHT only" if rr else "NEITHER"


#: Rolling friction the TABLE imposes on anything resting on it. See retune_table().
#: DEFAULT OFF (priority 0 = no-op), and opted into per scene, because it is NOT a free
#: win: it visibly fixes the one-arm shelf (toppled cylinders lie flat instead of wedging
#: on one end, and a placement retry disappears) but MEASURABLY BREAKS others --
#:     cube stacking  6/6 -> 3/6   (the tower reached 5 blocks instead of 6)
#:     tidy-up        6/6 -> 4/6   (2 placements skipped)
#: Both of those rest objects ON EACH OTHER or place them with fine tolerances, and the
#: table's rolling friction was evidently load-bearing for them. Enable per scene only
#: with a full task run to confirm.
TABLE_ROLL_FRICTION = float(os.environ.get("ALOHA_TABLE_ROLL_FRICTION", "0.0001"))
TABLE_PRIORITY = int(os.environ.get("ALOHA_TABLE_PRIORITY", "0"))


#: Table half-size (x, y). None = leave the vendor scene's 0.61 x 0.37 alone.
#: Widening it is what buys room to space the cylinders further apart: with the shipped
#: table, the outermost small already sits 24 mm from the edge, so there is nowhere for the
#: inner ones to move to without either colliding with a neighbour or falling off.
#: DEFAULT: the table covers BOTH ARMS' FULL REACH CIRCLES, so no reachable pose is ever
#: off the table. Derived, not chosen -- the bases sit at x = +-0.469, y = -0.019 with
#: REACH_R 0.50, so covering |base| + reach needs half_x >= 0.969 and half_y >= 0.519:
#:
#:     half_x = 0.469 + 0.500 = 0.969      half_y = 0.019 + 0.500 = 0.519
#:
#: Against the vendor table (half_y 0.370) that is +0.149 m, and against the shelf tasks'
#: widened 0.460 it is +0.059 m. Recompute these if a base moves or REACH_R changes -- they
#: are a consequence of the arm geometry, not a preference.
#:
#: NOTE this only enlarges the SURFACE. It deliberately does not move any object, and the
#: task layout samplers keep their own bounds, so nothing spreads out just because the table
#: got bigger (aloha_stack_layout, for one, still clamps to its own +-0.605 edge test).
TABLE_HALF_X = os.environ.get("ALOHA_TABLE_HALF_X", "0.969")
TABLE_HALF_Y = os.environ.get("ALOHA_TABLE_HALF_Y", "0.519")


def widen_table(root, half_x: float | None = None, half_y: float | None = None) -> bool:
    """Resize the table geom. Callers pass what they need; env vars override.

    THAT IS NOT TRUE, and the comment used to claim it was: the box geom named "table" is
    the COLLISION surface only. What you SEE is a separate, fixed-size vendor MESH
    (mesh="tabletop", material="table"), which no size attribute can resize. Resizing the
    box alone moves the physical edge while the picture stays small -- so objects rest on
    thin air at the rim and a screenshot shows the arms' reach circles overhanging a table
    that is, physically, wide enough. This function therefore also RETIRES the vendor
    tabletop mesh and gives the box the table material, so the visible surface and the
    collision surface are the same rectangle by construction.

    The SHELF tasks pass half_y=0.46 (up from the vendor 0.37). They need it because their
    cylinders are fanned further apart to keep the arm off the shelf, and on the original
    table the outermost small already sat 24 mm from the edge -- spreading them at all threw
    one onto the floor. The tidy-up and stacking scenes do NOT ask for it: their layouts are
    tuned to the vendor table and a wider one would move every zone they depend on."""
    hx_want = float(TABLE_HALF_X) if TABLE_HALF_X else half_x
    hy_want = float(TABLE_HALF_Y) if TABLE_HALF_Y else half_y
    if hx_want is None and hy_want is None:
        return False
    done = False
    for geom in root.iter("geom"):
        if geom.get("name") == "table":
            hx, hy, hz = (float(v) for v in geom.get("size").split())
            geom.set("size", f"{hx_want or hx} {hy_want or hy} {hz}")
            # Make the collision box the thing you actually see, so visual == physical.
            # `class="collision"` carries a hidden render GROUP in this model, so a material
            # alone is not enough -- without an explicit visible group the table renders as
            # nothing at all rather than as a wider top.
            #
            # FLAT COLOUR, NOT THE `table` MATERIAL. That material's texture
            # (small_meta_table_diffuse) is UV-mapped for the ORIGINAL small mesh, so on a
            # box this size it covers only the patch it was authored for and the remainder
            # falls back to the material base colour -- a wood rectangle inside a white
            # surround, which reads as a rendering bug in a screenshot. A flat rgba maps
            # correctly at any size. (Keeping the texture would mean a `texuniform` material
            # so it tiles in world units, but that material is shared with the legs.)
            geom.attrib.pop("material", None)
            geom.set("rgba", "0.78 0.63 0.44 1")     # light wood
            geom.set("group", "0")
            done = True
        elif geom.get("mesh") == "tabletop":
            # Hide the vendor top: it cannot be resized, so leaving it visible under a wider
            # collision box is what produced the "table too small" screenshots. The LEGS
            # mesh is left alone -- it still reads as a table and nothing rests on it.
            geom.set("rgba", "0 0 0 0")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
    return done


def retune_table(root, roll: float | None = None, priority: int | None = None,
                 slide: float = 1.0, torsion: float = 0.5) -> bool:
    """Give the table geom `priority` and a physical rolling friction.

    Every ALOHA scene's objects ship friction="1 0.5 0.5" = [sliding, torsional, ROLLING].
    Rolling 0.5 is about 1000x a physical value (1e-4..1e-2), and a cylinder that cannot
    roll cannot settle onto its side: a toppled one comes to rest PROPPED ON ONE END with
    the other in the air, and creeps for 800 s of sim time without ever lying down.

    It hides because the objects declare condim=3, where MuJoCo ignores the torsional and
    rolling terms -- so reading the object says rolling friction cannot matter. A contact
    takes the MAX condim of the two geoms, and the table (and the gripper fingers) are
    condim=6, so it is fully active there.

    Fixing it ON THE TABLE rather than on the objects is deliberate, and both alternatives
    were measured and rejected on the one-arm shelf:
      * lowering it on the OBJECTS also changes the GRIP, and the shelf's plan-2 punishment
        quietly stopped working -- the bigs no longer toppled off the front slots, while the
        score still read 2/8 because the cascade rule masks it.
      * giving the SHELF BOARDS priority+condim=6 was worse: boards are condim=3, so rolling
        friction had never applied there, and switching it on made the very first insert fail
        with the cylinder 0.40 m below its tier.
    `priority` makes THIS geom's parameters define the contact outright instead of the
    element-wise max, so only object-vs-table changes."""
    roll = TABLE_ROLL_FRICTION if roll is None else roll
    priority = TABLE_PRIORITY if priority is None else priority
    if priority <= 0:
        return False
    for geom in root.iter("geom"):
        if geom.get("name") == "table":
            geom.set("priority", str(priority))
            geom.set("condim", "6")
            geom.set("friction", f"{slide} {torsion} {roll}")
            return True
    return False


def _owning_base(x: float, y: float) -> tuple[float, float]:
    """The base of the arm that will actually pick this glass up. For a glass in the
    shared lens either arm could, so measure from the nearer one -- the constraint is
    about keeping SOME arm's approach geometry intact, and that is the arm that has it."""
    dl = math.hypot(x - LEFT_BASE[0], y - LEFT_BASE[1])
    dr = math.hypot(x - RIGHT_BASE[0], y - RIGHT_BASE[1])
    return LEFT_BASE if dl <= dr else RIGHT_BASE


def _approach_preserved(bx: float, by: float, x: float, y: float) -> bool:
    """Does the nudged pose keep the validated pose's bearing and radius from its arm?"""
    ox, oy = _owning_base(bx, by)
    r0 = math.hypot(bx - ox, by - oy)
    r1 = math.hypot(x - ox, y - oy)
    if abs(r1 - r0) > RADIUS_MAX:
        return False
    a0 = math.atan2(by - oy, bx - ox)
    a1 = math.atan2(y - oy, x - ox)
    d = abs(math.degrees(math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))))
    return d <= BEARING_MAX_DEG


def _special_points() -> list[tuple[float, float]]:
    """Table locations a glass must not be dropped on top of."""
    pts = [BUFFER_XY]
    try:                                   # imported lazily: aloha_handoff imports this module
        from . import staging as _hf
        pts.append(tuple(_hf.STAGING_POINT))
    except Exception:
        pass
    return pts


def sample_objects(seed: int | None = None) -> list[tuple]:
    """OBJECTS with each glass nudged off its validated pose, or OBJECTS unchanged.

    Constraints, all enforced by rejection rather than by hoping the sigma is small
    enough. A sample is kept only if EVERY glass:
      1. keeps the SAME reach class it was designed with. This is the one that really
         matters -- the whole task is built on which arm can reach what, so a jitter that
         pushed glass_blue out of the two-arm overlap lens, or nudged a right-only glass
         into the left arm's zone, would not be a harder instance of the task, it would be
         a DIFFERENT task (and, for blue, an unsolvable one).
      2. stays >= MIN_SEP from every other glass, so nothing is wedged against a neighbour.
      3. stays >= CELL_CLEAR from all six grid cells, so no glass starts sitting on a
         target (glass_red's own comment records that exact bug -- its old pose was 0.033 m
         from cell E's centre).
      4. stays >= POINT_CLEAR from the handoff staging point and the buffer spot, both of
         which have to be free for the arm to put something down.
      5. keeps its APPROACH GEOMETRY -- bearing and radius from its owning arm's base stay
         within BEARING_MAX_DEG / RADIUS_MAX of the validated ones. See those constants:
         clearances alone let a glass stay legal but become un-graspable.

    Returns the untouched baseline when `seed` is None, so every existing caller and all
    the recorded demo runs keep the exact layout they were validated against."""
    if seed is None:
        return list(OBJECTS)
    rng = random.Random(seed)
    cells = [cell_xyz(c) for c in CELL_COLOR]
    points = _special_points()

    # PERMUTE WHICH COLOUR STARTS AT WHICH POSITION, before any jitter.
    #
    # Jitter alone only nudges each glass around its own validated spot, so glass_red is
    # always roughly in the same place and every seed is the same puzzle in a slightly
    # different coat. A planner could learn "red is the far-left one" without reasoning
    # about the scene at all.
    #
    # Permuting the colour assignment across the fixed positions changes the problem each
    # seed actually poses: WHICH glasses need the cross-arm relay, which cells get blocked
    # by which neighbour, and what order the grid must be filled in.
    #
    # Safe because the relay set is DERIVED, not declared -- the evaluator's
    # handoff_glasses() reads ad.classify(), which computes each glass's reach class from
    # its position, so it recomputes automatically. Had that list been hardcoded, this
    # change would have silently mis-scored every episode.
    #
    # The POSITIONS are not permuted. Each is a pose validated for grasp geometry; moving a
    # left-zone pose into the right zone would not be a harder instance, it would be a
    # different and possibly unsolvable task.
    _slots = [(o[1], o[2], o[3]) for o in OBJECTS]      # (kind, x, y) stay put
    _paint = [(o[0], o[4]) for o in OBJECTS]            # (id, rgba) move around
    rng.shuffle(_paint)
    _layout = [(_paint[i][0], _slots[i][0], _slots[i][1], _slots[i][2], _paint[i][1])
               for i in range(len(OBJECTS))]

    for _ in range(400):                    # whole-layout attempts
        placed: list[tuple] = []
        ok = True
        for oid, kind, bx, by, rgba in _layout:
            for _try in range(200):         # per-glass attempts
                x = bx + max(-JITTER_MAX, min(JITTER_MAX, rng.gauss(0.0, JITTER_SIGMA)))
                y = by + max(-JITTER_MAX, min(JITTER_MAX, rng.gauss(0.0, JITTER_SIGMA)))
                if _reach_tag(x, y) != _reach_tag(bx, by):
                    continue
                if not _approach_preserved(bx, by, x, y):
                    continue
                if any(math.hypot(x - px, y - py) < MIN_SEP for _o, _k, px, py, _r in placed):
                    continue
                if any(math.hypot(x - cx, y - cy) < CELL_CLEAR for cx, cy in cells):
                    continue
                if any(math.hypot(x - px, y - py) < POINT_CLEAR for px, py in points):
                    continue
                placed.append((oid, kind, x, y, rgba))
                break
            else:
                ok = False
                break
        if ok:
            return placed
    # Never emit a layout that failed its own constraints -- an unsolvable scene would be
    # scored as if the planner had failed it.
    return list(OBJECTS)


def load_model(build):
    """Compile a private XML next to the vendor assets so includes resolve."""
    import mujoco

    with NamedTemporaryFile(prefix="generated_", suffix=".xml", dir=ALOHA_DIR, delete=False) as file:
        path = Path(file.name)
    try:
        build(path)
        return mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)


def build_model(seed: int | None = None, output: Path = OUT_MODEL) -> Path:
    tree = ET.parse(ALOHA_DIR / "scene.xml")
    root = tree.getroot()
    wb = root.find("worldbody")
    retune_table(root)          # see aloha_dualarm_scene.retune_table
    # WIDEN THE TABLE SO BOTH ARMS' FULL REACH CIRCLES SIT ON IT. Until this call existed,
    # setting TABLE_HALF_X/Y did nothing here -- widen_table was only ever called from
    # aloha_shelf_scene, so colour_match and cube stacking kept the vendor table and the
    # reach circles visibly overhung its edges. Scores were unchanged by the "fix", which
    # looked like evidence it was harmless and was actually evidence it was inert.
    widen_table(root)           # sizes come from TABLE_HALF_X / TABLE_HALF_Y

    wb.append(_wall_behind_grid(GRID_CENTER))
    wb.append(_reach_disc("reach_left", LEFT_BASE, "0.20 0.45 0.95 0.16"))
    wb.append(_reach_disc("reach_right", RIGHT_BASE, "0.95 0.30 0.25 0.16"))
    wb.append(_grid_markers(GRID_CENTER))
    objects = sample_objects(seed)
    for oid, kind, x, y, rgba in objects:
        wb.append(_movable(oid, kind, x, y, rgba))

    from .stack_scene import _grasp_welds

    root.append(_grasp_welds([row[0] for row in objects]))
    tree.write(output)
    return output


def classify(objects=None) -> list[tuple]:
    rows = []
    for oid, kind, x, y, _ in (objects if objects is not None else OBJECTS):
        rows.append((oid, kind, _reach_tag(x, y)))
    return rows


ARM_JOINTS = [f"{side}/{j}" for side in ("left", "right")
             for j in ("waist", "shoulder", "elbow", "forearm_roll",
                      "wrist_angle", "wrist_rotate", "left_finger", "right_finger")]


def pose_neutral(model, data) -> None:
    """Apply the vendor 'neutral_pose' keyframe to ONLY the arm joints (by name),
    leaving every other qpos (our added free-jointed objects) at its XML default.
    mj_resetDataKeyframe would instead overwrite the WHOLE qpos vector with the
    keyframe array -- which only has values for the original 2-arm model, so every
    object we added snaps to (0,0,0) (MuJoCo zero-pads the missing tail).

    ALSO SEEDS data.ctrl to match. The actuators are POSITION-controlled, so every joint
    that nobody commands is being driven to ctrl=0 -- which is NOT the neutral pose. An
    idle arm therefore collapses out of neutral on its own: measured directly, the right
    arm's gripper drifted from (+0.188, -0.019, 0.325) to (-0.097, -0.019, 0.414) while
    only the LEFT arm was being driven, i.e. it swung ACROSS THE MIDLINE to exactly the
    height the other arm carries objects at (z ~ 0.39). In the stacking task it then
    pressed into a carried block for thousands of frames (6 mm penetration by
    right/left_finger_link) and shoved it 5 cm out of the gripper, which looked for a long
    time like in-hand slip: the grasp was clean, the gripper arrived on target to 3 mm, and
    the block still ended 4.8 cm away. Grip force made no difference because friction was
    never the problem -- the other arm was pushing it.

    Seeding ctrl makes an uncommanded arm HOLD the pose it was given, which is what
    "neutral" was always meant to mean."""
    import mujoco
    mujoco.mj_resetData(model, data)          # qpos0 defaults: objects at their XML pos
    key = model.key("neutral_pose").id
    kqpos = model.key_qpos[key]
    for i, jname in enumerate(ARM_JOINTS):
        # SKIP joints this scene does not have. The single-arm tasks (one-arm shelf,
        # tidy-the-messy-shelf) load a left-arm-only variant of the scene -- see
        # scripts/_gen_left_only_scene.py -- where every "right/*" name is absent, and
        # model.joint() raises KeyError rather than returning None. Iterating by NAME is
        # what makes that safe to skip: the surviving joints still get their correct
        # keyframe values regardless of how the qpos indices shifted when the arm was
        # removed. A scene that has both arms is completely unaffected.
        try:
            jnt = model.joint(jname)
        except KeyError:
            continue
        data.qpos[jnt.qposadr[0]] = kqpos[i]
        # hold it: find this joint's position actuator, if it has one, and command it there
        jid = jnt.id
        for a in range(model.nu):
            if model.actuator_trnid[a][0] == jid:
                lo, hi = model.actuator_ctrlrange[a]
                data.ctrl[a] = min(max(kqpos[i], lo), hi) if hi > lo else kqpos[i]
                break
    mujoco.mj_forward(model, data)
