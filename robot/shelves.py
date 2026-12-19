"""Ground shelf slots and apply the placement rules for each shelf scene."""

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from symbolic import Action
from . import dualshelf_scene, shelf_scene, tidyshelf_scene
from .shelf_motion import move_cylinder
from .simulation import SimulationTask


SHELF_RULES = ("Put each cylinder in the tier matching its colour. Big cylinders go in deep "
               "slots and small cylinders go in front slots. Fill each deep slot before its "
               "front slot. A cylinder in front of a deep slot blocks extraction as well.")
STAGING = (-0.040, 0.060)
Point = tuple[float, float]
ObjectPositions = Mapping[str, Sequence[float]]


class Slot(NamedTuple):
    tier: int
    column: int
    depth: str


class ShelfTask(SimulationTask):
    name = "shelf"
    benchmark_task_id = "aloha_shelf"
    max_steps = 20
    goals = ("Organize the cylinders in the shelf.", f"Organize the cylinders in the shelf. {SHELF_RULES}")
    arms = ("left",)
    reach_radius = 0.52
    geometry = shelf_scene
    scene_source = shelf_scene
    parking_arms: dict[str, str] = {}

    def __init__(self, seed: int | None, viewer: bool):
        self.object_ids = tuple(self.geometry.OBJECT_SIZE)
        self.slots = {
            f"{tier_id}_col{column}_{depth}": Slot(tier, column, depth)
            for tier, tier_id in enumerate(self.geometry.TIER_IDS)
            for column in (1, 2)
            for depth in ("front", "deep")
        }
        self.slot_labels = {slot: label for label, slot in self.slots.items()}
        super().__init__(seed, viewer, lambda output: self.scene_source.build_model(seed, output))

    def _regions(self) -> dict[str, Any]:
        color_by_tier = {tier: color for color, tier in self.geometry.COLOR_TO_TIER.items()}
        regions = {
            label: {"position": self._slot_position(slot), "color": color_by_tier[slot.tier], "depth": slot.depth}
            for label, slot in self.slots.items()
        }
        regions.update(self._parking_regions())
        return regions

    def _parking_regions(self) -> dict[str, Any]:
        return {}

    def _slot_position(self, slot: Slot, half_height: float = 0.0) -> list[float]:
        return [*self.geometry.slot_xy(slot.column, slot.depth), self.geometry.tier_floor_z(slot.tier) + half_height]

    def _slot_of(self, name: str) -> Slot | None:
        position = self._position(name)
        size = self.geometry.OBJECT_SIZE[name]
        half_height = self.geometry.SIZES[size][1] / 2
        distance, slot = min(
            (math.dist(position, self._slot_position(slot, half_height)), slot) for slot in self.slots.values()
        )
        return slot if distance < 0.044 else None

    def _observe_objects(self) -> list[dict[str, Any]]:
        objects = []
        for name in self.object_ids:
            position = self._position(name)
            size = self.geometry.OBJECT_SIZE[name]
            radius, height = self.geometry.SIZES[size]
            objects.append({
                "id": name,
                "class": "cylinder",
                "color": self.geometry.OBJECT_COLOR[name],
                "size": size,
                "width": 2 * radius,
                "height": height,
                "position": position.tolist(),
                "region": self.slot_labels.get(self._slot_of(name), "table"),
                "reachable_by": self._reachable_arms(position),
            })
        return objects

    def execute(self, action: Action) -> dict[str, Any]:
        self.report.start(action)
        source = self._slot_of(action.object)
        destination = self.slots.get(action.region)
        invalid = self._rejection_reason(action, source, destination)
        if invalid:
            return self.report.reject(invalid)

        parking_point = None
        if destination is None:
            parking_point = self._free_parking_point(action)
            if parking_point is None:
                return self.report.reject("no_free_parking_spot")
        return move_cylinder(self.model, self.data, self.ik_data, action, source, destination, parking_point,
                             geometry=self.geometry, report=self.report, viewer=self.viewer)

    def _rejection_reason(self, action: Action, source: Slot | None, destination: Slot | None) -> str | None:
        expected_arm = self.parking_arms.get(action.region, "left")
        if action.arm != expected_arm or action.arm not in self.arms:
            return "arm_cannot_serve_region"
        if not self._reach(self._position(action.object), action.arm):
            return "object_out_of_reach"
        if source is not None and source == destination:
            return "already_in_slot"

        occupied = {self._slot_of(name) for name in self.object_ids if name != action.object}
        for slot in (source, destination):
            if slot is not None and slot.depth == "deep" and Slot(slot.tier, slot.column, "front") in occupied:
                return "front_blocks_deep_slot"
        if destination is not None and destination in occupied:
            return "slot_occupied"
        return None

    def _free_parking_point(self, action: Action) -> Point | None:
        others = {name: self._position(name)[:2] for name in self.object_ids if name != action.object}
        for spot in self._parking_candidates(action.region, others):
            if self._reach(spot, action.arm) and all(math.dist(spot, xy) >= 0.073 for xy in others.values()):
                return spot
        return None

    def _parking_candidates(self, region: str, others: ObjectPositions) -> Iterable[Point]:
        return ()

    def evaluate(self) -> dict[str, Any]:
        correct, used_slots = [], set()
        for name in self.object_ids:
            slot = self._slot_of(name)
            if slot is None or slot in used_slots:
                continue
            color = self.geometry.OBJECT_COLOR[name]
            if (slot.tier == self.geometry.COLOR_TO_TIER[color]
                    and slot.depth == self.geometry.object_depth(name) and self._upright(name)):
                correct.append(name)
                used_slots.add(slot)
        return self._evaluation(correct, len(self.object_ids))


class DualShelfTask(ShelfTask):
    name = "dualshelf"
    benchmark_task_id = "aloha_dualshelf"
    goals = (
        "Organize the cylinders from both sides in the shelf.",
        f"Organize the cylinders from both sides in the shelf. {SHELF_RULES} "
        "Only the left arm serves the shelf. Use staging to relay "
        "right-side cylinders, and aside to move a blocking cylinder.",
    )
    arms = ("left", "right")
    geometry = dualshelf_scene
    scene_source = dualshelf_scene
    parking_arms = {"staging": "right", "aside": "right"}

    def _parking_regions(self) -> dict[str, Any]:
        return {
            "staging": {"position": [*STAGING, self.geometry.TABLE_TOP]},
            "aside": {
                "position": [*self.geometry.aside_spots()[0], self.geometry.TABLE_TOP],
                "description": "Reference point. Execution chooses a free right-arm parking spot.",
            },
        }

    def _parking_candidates(self, region: str, others: ObjectPositions) -> Iterable[Point]:
        if region == "staging":
            return (STAGING,)
        if region == "aside":
            return self.geometry.free_aside_spots(others)
        return ()


class TidyShelfTask(ShelfTask):
    name = "tidyshelf"
    benchmark_task_id = "aloha_tidyshelf"
    max_steps = 30
    goals = (
        "Tidy the shelf and the cylinders on the table.",
        f"Tidy the shelf and the cylinders on the table. {SHELF_RULES} "
        "Temporarily move an obstructing cylinder to table before reorganizing its tier.",
    )
    scene_source = tidyshelf_scene

    def _parking_regions(self) -> dict[str, Any]:
        return {"table": {
            "position": [*tidyshelf_scene.park_spots()[0], self.geometry.TABLE_TOP],
            "description": "Reference point. Execution chooses a free parking spot on the table.",
        }}

    def _parking_candidates(self, region: str, others: ObjectPositions) -> Iterable[Point]:
        return tidyshelf_scene.park_spots() if region == "table" else ()
