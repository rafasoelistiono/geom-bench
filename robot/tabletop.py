"""Ground and evaluate Tidy, Cube Stacking, and Footprint Tower actions."""

import math
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any

from symbolic import Action
from . import controller, footprint_scene, stack_layout, stack_motion, stack_scene, staging, tidy_scene
from .actuation import step_simulation
from .simulation import SimulationTask


# Planner-facing labels preserve the original anti-ordering-leak permutation.
CELLS = {"A": "B", "B": "E", "C": "A", "D": "F", "E": "C", "F": "D"}
COLOR_BY_CELL = dict(zip("ABCDEF", ("purple", "yellow", "green", "blue", "orange", "red")))


@dataclass(frozen=True)
class Placement:
    target: str | tuple[float, ...]
    support: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)


class TabletopTask(SimulationTask):
    arms = ("left", "right")
    staging_point: tuple[float, float]
    object_class: str

    def _observe_objects(self) -> list[dict[str, Any]]:
        objects = []
        for name in self.object_ids:
            position = self._position(name)
            objects.append({
                "id": name,
                "class": self.object_class,
                "color": name.split("_", 1)[1],
                "position": position.tolist(),
                "reachable_by": self._reachable_arms(position),
                **self._dimensions(name),
            })
        return objects

    def _dimensions(self, name: str) -> dict[str, float]:
        return {}

    def _column(self) -> list[str]:
        return []

    def execute(self, action: Action) -> dict[str, Any]:
        self.report.start(action)
        column = self._column()
        invalid = self._rejection_reason(action, column)
        if invalid:
            return self.report.reject(invalid)

        placement = self._ground(action, column)
        self.report.support = placement.support
        result = controller.pick_and_place(
            self.model, self.data, self.ik_data, action.arm, action.object, placement.target,
            report=self.report, avoid_objects=tuple(name for name in self.object_ids if name != action.object),
            already_placed=tuple(column), park_after=action.region == "staging",
            viewer=self.viewer, **placement.settings,
        )
        self._check_placement(action, placement, result)
        result["planning_attempts"] = self.report.attempts
        return result

    def _rejection_reason(self, action: Action, column: list[str]) -> str | None:
        if action.object in column:
            return "already_in_tower"
        is_relay = action.region == "staging"
        if action.arm != ("right" if is_relay else "left"):
            return "arm_cannot_serve_region"
        position = self._position(action.object)
        if not self._reach(position, action.arm):
            return "object_out_of_reach"
        if is_relay:
            if self._reach(position, "left"):
                return "object_already_reachable_by_left"
            if any(name != action.object and math.dist(self._position(name)[:2], self.staging_point) < 0.09
                   for name in self.object_ids):
                return "staging_occupied"
        return None

    @abstractmethod
    def _ground(self, action: Action, column: list[str]) -> Placement: ...

    def _check_placement(self, action: Action, placement: Placement, result: dict[str, Any]) -> None:
        """Let tower tasks verify seating after settling."""


class TidyTask(TabletopTask):
    name = "tidy"
    benchmark_task_id = "aloha_color_match"
    max_steps = 14
    goals = (
        "Tidy up the table.",
        "Place each glass in its matching coloured cell. The left arm serves the grid. "
        "Fill the row farther from the left base before the near row blocks access. "
        "Move a right-only glass to staging with the right arm, then to its cell with the left arm. "
        "Finish each relay before moving another object to staging.",
    )
    object_ids = tuple(f"glass_{color}" for color in COLOR_BY_CELL.values())
    object_class = "cylinder"
    reach_radius = 0.55
    staging_point = (0.0, -0.05)

    def __init__(self, seed: int | None, viewer: bool):
        super().__init__(seed, viewer, lambda output: tidy_scene.build_model(seed, output))

    def _regions(self) -> dict[str, Any]:
        regions = {"staging": {"position": [*self.staging_point, controller.TABLE_TOP]}}
        for label, cell in CELLS.items():
            regions[label] = {"position": [*tidy_scene.cell_xyz(cell), controller.TABLE_TOP],
                              "color": COLOR_BY_CELL[cell]}
        regions[tidy_scene.BUFFER_LABEL] = {"position": [*tidy_scene.BUFFER_XY, controller.TABLE_TOP]}
        return regions

    def _ground(self, action: Action, column: list[str]) -> Placement:
        if action.region == "staging":
            return Placement(staging.pick_staging_point(self.model, self.data, self.ik_data, action.object))
        return Placement(CELLS.get(action.region, tidy_scene.BUFFER_XY))

    def evaluate(self) -> dict[str, Any]:
        correct = []
        for cell, color in COLOR_BY_CELL.items():
            name = f"glass_{color}"
            target = tidy_scene.cell_xyz(cell)
            if self._upright(name) and math.dist(self._position(name)[:2], target) < 0.035:
                correct.append(name)
        return self._evaluation(correct, len(self.object_ids))


class StackTask(TabletopTask):
    name = "stack"
    benchmark_task_id = "aloha_stack"
    max_steps = 14
    goals = (
        "Build a single tower at the stack site using all blocks.",
        "Build a single tower on stack, widest block first, with widths non-increasing upwards. "
        "The left arm serves the stack. Move right-only blocks to staging with the right arm, "
        "then onto the stack with the left arm. Finish each transfer before staging another block.",
    )
    object_class = "block"
    reach_radius = stack_scene.REACH_R
    staging_point = stack_motion.STACK_STAGING_POINT

    def __init__(self, seed: int | None, viewer: bool):
        layout, self.depths = self._layout(seed)
        self.widths = {name: width for name, width, *_ in layout}
        self.object_ids = tuple(self.widths)
        super().__init__(seed, viewer, lambda output: stack_scene.build_model(layout, output, depths=self.depths))

    def _layout(self, seed):
        if seed is None:
            return stack_scene.default_layout(), None
        return stack_layout.sample_layout(layout_seed=seed, id_seed=seed)["layout"], None

    def _dimensions(self, name: str) -> dict[str, float]:
        return {"width": self.widths[name]}

    def _regions(self) -> dict[str, Any]:
        return {"staging": {"position": [*self.staging_point, controller.TABLE_TOP]},
                "stack": {"position": [*stack_scene.STACK_SITE, controller.TABLE_TOP]}}

    def _column(self) -> list[str]:
        column = []
        for name in sorted(self.object_ids, key=lambda name: self._position(name)[2]):
            support = column[-1] if column else None
            if self._seated(name, support):
                column.append(name)
        return column

    def _seated(self, name: str, support: str | None) -> bool:
        return stack_motion.seated_report(self.model, self.data, name, support, verbose=False)["ok"]

    def _ground(self, action: Action, column: list[str]) -> Placement:
        is_relay = action.region == "staging"
        support = column[-1] if column and not is_relay else None
        target, settings = stack_motion.placement(self.model, self.data, action.object, support,
                                                   is_relay, self.object_ids)
        return Placement(target, support, settings)

    def _check_placement(self, action: Action, placement: Placement, result: dict[str, Any]) -> None:
        if action.region == "staging" or not result["ok"]:
            return
        step_simulation(self.model, self.data, 400, self.viewer)
        result["ok"] = self._seated(action.object, placement.support)
        if not result["ok"]:
            result["reason"] = "block_not_seated_on_support"

    def evaluate(self) -> dict[str, Any]:
        column = self._column()
        required_widths = sorted(self.widths.values(), reverse=True)
        correct = [name for name, width in zip(column, required_widths) if self.widths[name] == width]
        return {**self._evaluation(correct, len(self.object_ids)), "tower_bottom_to_top": column}


class FootprintTask(StackTask):
    name = "footprint"
    benchmark_task_id = "aloha_footprint"
    goals = (
        "Choose two blocks and build one stable two-block tower.",
        "Use exactly two blocks. The upper block must fit inside the lower block's "
        "footprint in both width and depth. Only the left arm serves stack. "
        "Use staging to transfer a block that starts in the right arm's zone.",
    )

    def _layout(self, seed):
        return footprint_scene.layout(seed)

    def _dimensions(self, name: str) -> dict[str, float]:
        return {"width": self.widths[name], "depth": self.depths[name]}

    def evaluate(self) -> dict[str, Any]:
        column = self._column()
        fits = [(base, top) for base in self.object_ids for top in self.object_ids
                if base != top and self.widths[top] <= self.widths[base] and self.depths[top] <= self.depths[base]]
        if len(fits) != 1:
            raise ValueError("The footprint scene must contain exactly one compatible pair.")
        expected = list(fits[0])
        correct = [name for name, target in zip(column, expected) if name == target]
        return {**self._evaluation(correct, len(expected), column == expected), "tower_bottom_to_top": column}
