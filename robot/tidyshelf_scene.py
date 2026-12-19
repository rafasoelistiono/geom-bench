#!/usr/bin/env python3
"""
"Tidy the messy shelf" scene -- the SAME 3-tier wooden shelf and the SAME 12 objects as
the shelf task (4 per tier: 2 big in the DEEP slots, 2 small in the FRONT slots), but
the shelf starts MESSY and the job is to REARRANGE it into the tidy arrangement.

The messy start is RANDOMISED (seeded): all 12 objects are shuffled across the 12 slots,
so colours are scattered across tiers AND sizes land at the wrong depths (bigs stuck in
front slots, smalls buried in deep ones). The arm has to reorganise the shelf completely.

The shelf therefore starts FULL, which is what makes it a real planning problem: there is
no free slot to move anything into, so the FIRST move must be to take something OUT onto
the TABLE. The table is the only buffer with no blocking of its own -- and it is needed
regardless, because a tier is order-inverted: its FRONT objects must come out before its
DEEP ones (a front blocks the deep behind it), yet deeps must go back IN before fronts.

Reuses aloha_shelf_scene's geometry, shelf bodies, objects and table positions (each
object's table spot is that task's supply position, so it is provably pickable again).

"""
from __future__ import annotations

import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from . import shelf_scene as sh

ALOHA_DIR = ROOT / "models" / "aloha"
OUT_MODEL = ALOHA_DIR / "tidyshelf_scene.xml"

OBJECTS = [row[0] for row in sh.OBJECTS]              # all 12, same as the shelf task
COLUMNS = (0, 1)

FACE_MARGIN = float(os.environ.get("TIDYSHELF_FACE_MARGIN", "0.020"))
# This task's OWN front-ledge width, deliberately NOT inherited from the shelf task.
#
# Everything else here is shared with aloha_shelf_scene on purpose -- same 12 cylinders,
# same slots, same tiers, same reach geometry -- but the two tasks genuinely disagree
# about this one dimension:
#   * the shelf task narrowed it to 0.013 so that a BIG cylinder put in a FRONT slot
#     overhangs the board's leading edge and topples. That fall is its size rule's entire
#     physical punishment, and it only works because that task's small cylinders are
#     bottom-weighted (sh.SMALL_COM_DROP) and so survive the same ledge.
#   * THIS task's cylinders are built by its own _movable() below with a centred mass, so
#     they get no such protection, and nothing here is scored on toppling anyway.
#
# Measured, A/B on the same seed: 7 of 8 tidy at 0.013 versus 8 of 8 at 0.020. So the
# shelf task's punishment was quietly costing this task a point. Keeping a separate value
# is what stops one task's physics from being tuned at another's expense.

# How many objects start OUT on the table is not fixed: the scramble walk (below) decides
# it, and can never leave more out there than there are parking spots. Whatever it leaves
# out is also what leaves the shelf some free slots, and those are what the arm rearranges
# through -- an in-shelf slot->slot move is the reliable primitive.

# Dedicated PARKING spots, as (radius, angle) around the LEFT base. NOT the shelf task's
# own table positions: those sit only 0.076-0.09 m apart, which is fine for that task (it
# only ever PICKS from the table) but far too tight to PLACE into -- measured, each park
# nudged its neighbours a couple of cm until one walked off the table edge onto the floor.
#
# The shelf stands directly in front of the left base, right inside the arm's clean reach
# annulus, so parking has to go out to the SIDES and the room left over is genuinely
# tight. Each spot satisfies, all measured rather than assumed:
#   * >= 0.14 m from the shelf's footprint -- the OPEN gripper has to fit around the
#     object. Measured: 0.159 m works, 0.049 m (an earlier +-28 deg ring) does not, and
#     it fails silently -- the IK still solves CLEAN to the same 0.004 m residual as a
#     good spot and the fingers still close, but they close beside the object and it
#     never lifts. Do not trust a clean IK here; trust the clearance;
#   * >= 0.12 m apart, the tidy task's proven placing gap;
#   * >= 0.06 m inside the table edge, so a nudge cannot walk one onto the floor;
#   * radius within 0.36-0.46 m, the arm's clean-IK band.
# Four is what fits at those margins. That count is also the task's buffer size -- see
# _random_layout, which may never strand more objects out here than there are spots.
# Ordered most-clearance-first, since the Environment hands out the first free spot.
PARK_SPOTS_POLAR = ((0.36, 66.0), (0.36, -53.0), (0.38, 45.0), (0.44, -40.0))


def park_spots() -> list[tuple[float, float]]:
    import math
    return [(sh.LEFT_BASE[0] + r * math.cos(math.radians(a)),
             sh.LEFT_BASE[1] + r * math.sin(math.radians(a))) for r, a in PARK_SPOTS_POLAR]


def all_slots() -> list[tuple[int, int, str]]:
    return [(t, c, dp) for t in range(sh.N_TIERS) for c in COLUMNS for dp in ("deep", "front")]


def object_color(oid: str) -> str:
    return sh.OBJECT_COLOR[oid]


def object_size(oid: str) -> str:
    return sh.OBJECT_SIZE[oid]


def _index(oid: str) -> int:
    """1 or 2 -- the trailing index of e.g. big_red_2, used to give the colour's two
    objects the two different columns."""
    return int(oid.rsplit("_", 1)[1])


def target_tier(oid: str) -> int:
    return sh.COLOR_TO_TIER[object_color(oid)]


def target_depth(oid: str) -> str:
    return "deep" if object_size(oid) == "big" else "front"


def table_xy(oid: str):
    """The object's spot on the table (the shelf task's own supply position -- proven
    pickable, since that task picks all 12 from there)."""
    for row in sh.OBJECTS:
        if row[0] == oid:
            return (row[3], row[4])
    raise KeyError(oid)


def is_tidy_slot(oid: str, slot) -> bool:
    """True if `slot` is a correct home for `oid` (its colour's tier, the depth its size
    dictates -- either column will do)."""
    return slot is not None and slot[0] == target_tier(oid) and slot[2] == target_depth(oid)


SCRAMBLE_MOVES = 20      # how far the random walk drags the shelf away from tidy
MIN_MISPLACED = 8        # ... and how messy the result must actually be. HIGH on purpose:
                         # the tidy score credits an object that STARTS home for free, so a
                         # shallow mess (few misplaced) hands a blind cheater that free credit
                         # -- measured at MIN_MISPLACED=6 the cheater floor was 0.38 (even a
                         # random planner 0.35). Requiring >=10 of 12 misplaced leaves <=2
                         # objects home, collapsing the free credit so the score reflects
                         # reasoning (the deeper walk keeps it solvable; the scripted control
                         # still solves it well within budget -- see _test_tidyshelf_seeds).
MAX_BIGS_IN_FRONT = 2    # how many bigs may START in a front slot (see _displace_bigs)
MIN_BIGS_IN_FRONT = 1    # ... and at least this many, so every seed carries the wrinkle


def _tidy_layout() -> dict[str, tuple[int, int, str] | None]:
    return {o: (target_tier(o), _index(o) - 1, target_depth(o)) for o in OBJECTS}


def _legal_moves(occ, on_table):
    """Every (object, destination) the ARM could actually do right now, under exactly the
    rules the Environment enforces. destination is a tier index, or None for the table."""
    def slot_of(o):
        return next((s for s, x in occ.items() if x == o), None)

    def extractable(o):
        s = slot_of(o)
        return s is None or s[2] == "front" or occ[(s[0], s[1], "front")] is None

    def room(tier, o):
        if object_size(o) == "big":
            return any(occ[(tier, c, "deep")] is None and occ[(tier, c, "front")] is None
                       for c in COLUMNS)
        return any(occ[(tier, c, "deep")] is not None and occ[(tier, c, "front")] is None
                   for c in COLUMNS)

    out = []
    bigs_on_table = any(object_size(o) == "big" for o in on_table)
    for o in OBJECTS:
        if not extractable(o):
            continue
        # a small waiting on the table is unreachable while bigs are parked out there
        if o in on_table and object_size(o) == "small" and bigs_on_table:
            continue
        for t in range(sh.N_TIERS):
            if slot_of(o) is not None and slot_of(o)[0] == t:
                continue
            if room(t, o):
                out.append((o, t))
        if o not in on_table and len(on_table) < len(PARK_SPOTS_POLAR):
            out.append((o, None))
    return out


def _apply(occ, on_table, o, dest):
    for s, x in list(occ.items()):
        if x == o:
            occ[s] = None
    on_table.discard(o)
    if dest is None:
        on_table.add(o)
        return
    if object_size(o) == "big":
        c = next(c for c in COLUMNS
                 if occ[(dest, c, "deep")] is None and occ[(dest, c, "front")] is None)
        occ[(dest, c, "deep")] = o
    else:
        c = next(c for c in COLUMNS
                 if occ[(dest, c, "deep")] is not None and occ[(dest, c, "front")] is None)
        occ[(dest, c, "front")] = o


def _gather_bigs(occ, on_table, rng, want: int) -> None:
    """Park a few extractable bigs onto the table, so _displace_bigs has material to work
    with -- the walk on its own usually strands only 0-1 bigs out there. These are ordinary
    LEGAL moves (chosen from _legal_moves), so they preserve solvability like any other
    step of the walk."""
    for _ in range(8):
        if sum(object_size(o) == "big" for o in on_table) >= want:
            return
        cands = [m for m in _legal_moves(occ, on_table)
                 if m[1] is None and object_size(m[0]) == "big"]
        if not cands:
            return
        _apply(occ, on_table, *rng.choice(cands))


def _displace_bigs(occ, on_table, rng, want: int) -> int:
    """Move up to `want` bigs from the TABLE into free FRONT slots.

    This is the extra difficulty: the tidier can never PLACE a big in a front (size->depth
    is enforced), so a big that STARTS in one is pure obstruction. It seals the deep behind
    it, it squats in a front slot some small needs, and the only thing that can be done
    with it is take it out. It also cannot be "fixed in place" the way a misplaced deep
    sometimes can -- every one of these costs a move plus somewhere to put it.

    It stays SOLVABLE by construction, which is the whole reason the mess is built out of
    legal moves rather than shuffled. Take a solvable state S in which big B sits on a
    table spot T, and move B into a free front F. From the result, ONE legal move gets
    back to S: extract B (a front object is always extractable) and park it at T (free --
    B just left it, so the table's count is unchanged). So the harder state is solvable
    whenever S was. Several displacements stay independent: each big vacates its own spot,
    so each can go back. Note this argues only that a solution EXISTS -- the planner still
    has to find it, which is the point of the benchmark.
    """
    done = 0
    for b in sorted(o for o in on_table if object_size(o) == "big"):
        if done >= want:
            break
        free_fronts = [s for s in all_slots() if s[2] == "front" and occ[s] is None]
        if not free_fronts:
            break
        occ[rng.choice(free_fronts)] = b
        on_table.discard(b)
        done += 1
    return done


def _random_layout(seed: int) -> dict[str, tuple[int, int, str] | None]:
    """The randomised mess: start from the TIDY shelf and apply SCRAMBLE_MOVES random
    LEGAL moves (the very rules the arm plays by). Colours end up spread across tiers and
    sizes land at the wrong depths -- but because the mess was REACHED by legal moves, it
    is reversible with the same buffer the tidier has. A uniform shuffle gives no such
    guarantee: it happily produces states needing ~7 objects parked at once, and only
    ~4 fit on the table far enough apart to set down safely.

    Then _displace_bigs puts up to MAX_BIGS_IN_FRONT of them into FRONT slots -- a place
    the tidier is not allowed to put them back, so they are pure obstruction. That step
    keeps the guarantee (see its own proof).

    Re-rolls until the result is a real mess (>= MIN_MISPLACED objects away from home AND
    >= MIN_BIGS_IN_FRONT bigs blocking a front), so a lucky walk cannot hand the planner a
    nearly-tidy shelf."""
    for attempt in range(200):
        rng = random.Random((seed + 1) * 1000 + attempt)
        occ = {s: None for s in all_slots()}
        on_table: set[str] = set()
        for o, s in _tidy_layout().items():
            occ[s] = o
        for _ in range(SCRAMBLE_MOVES):
            moves = _legal_moves(occ, on_table)
            if not moves:
                break
            _apply(occ, on_table, *rng.choice(moves))
        _gather_bigs(occ, on_table, rng, MAX_BIGS_IN_FRONT)
        n_front = _displace_bigs(occ, on_table, rng, MAX_BIGS_IN_FRONT)
        layout: dict[str, tuple[int, int, str] | None] = {o: None for o in on_table}
        layout.update({x: s for s, x in occ.items() if x is not None})
        if (sum(not is_tidy_slot(o, layout[o]) for o in OBJECTS) >= MIN_MISPLACED
                and n_front >= MIN_BIGS_IN_FRONT):
            return layout
    return layout   # pragma: no cover


_SEED = 0
_MESSY = _random_layout(_SEED)


def set_layout_seed(seed: int) -> None:
    """Pick the scramble. Call BEFORE build_model(); the Environment does this on reset
    so --seed gives a different messy shelf (and the same seed reproduces it exactly)."""
    global _SEED, _MESSY
    _SEED = int(seed)
    _MESSY = _random_layout(_SEED)


def layout_seed() -> int:
    return _SEED


def messy_slot(oid: str):
    """(tier, column, depth) the object starts in, or None if it starts out on the table."""
    return _MESSY[oid]


def starts_on_table(oid: str) -> bool:
    return _MESSY[oid] is None


def table_start_spots() -> dict[str, tuple[float, float]]:
    """Which parking spot each on-the-table object starts at (one per spot, in order)."""
    spots = park_spots()
    return {o: spots[i] for i, o in enumerate(sorted(o for o in OBJECTS if starts_on_table(o)))}


def _movable(oid: str, x: float, y: float, z: float) -> ET.Element:
    r, h = sh.SIZES[object_size(oid)]
    rgba = sh.RGBA[object_color(oid)]
    return ET.fromstring(
        f'<body name="{oid}" pos="{x:.4f} {y:.4f} {z:.4f}">'
        f'<freejoint/><inertial mass="0.05" pos="0 0 0" diaginertia="4e-5 4e-5 4e-5"/>'
        f'<geom type="cylinder" size="{r} {h/2}" rgba="{rgba} 1" friction="1 0.5 0.5"/></body>')


def build_model(seed: int | None = None, output: Path = OUT_MODEL) -> Path:
    # LEFT-ARM-ONLY scene -- see the twin note in aloha_shelf_scene.build_model. This task
    # only ever moves the left arm, and the variant is generated from the real scene by
    # scripts/_gen_left_only_scene.py.
    tree = ET.parse(ALOHA_DIR / "scene_left_only.xml")
    root = tree.getroot()
    wb = root.find("worldbody")
    for b in sh._shelf_bodies(face_margin=FACE_MARGIN):   # the SAME closed wooden shelf
        wb.append(b)
    layout = _random_layout(0 if seed is None else seed)
    starts = dict(zip(sorted(o for o in OBJECTS if layout[o] is None), park_spots()))
    for oid in OBJECTS:
        h = sh.SIZES[object_size(oid)][1]
        slot = layout[oid]
        if slot is None:                       # left out on the table, at a parking spot
            x, y = starts[oid]
            wb.append(_movable(oid, x, y, sh.TABLE_TOP + h / 2 + 0.002))
        else:
            t, c, dp = slot
            x, y = sh.slot_xy(c, dp)
            wb.append(_movable(oid, x, y, sh.tier_floor_z(t) + h / 2 + 0.001))
    from .stack_scene import _grasp_welds

    root.append(_grasp_welds(OBJECTS, arms=("left",)))
    tree.write(output)
    return output


pose_neutral = sh.pose_neutral
