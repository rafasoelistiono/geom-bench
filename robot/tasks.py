"""Task catalogue. The CLI can list scenes before loading MuJoCo."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .simulation import SimulationTask


_TASK_TYPES = {
    "tidy": (".tabletop", "TidyTask"),
    "stack": (".tabletop", "StackTask"),
    "shelf": (".shelves", "ShelfTask"),
    "dualshelf": (".shelves", "DualShelfTask"),
    "tidyshelf": (".shelves", "TidyShelfTask"),
    "footprint": (".tabletop", "FootprintTask"),
}
TASKS = tuple(_TASK_TYPES)


def create_task(name: str, seed: int | None = None, viewer: bool = False) -> SimulationTask:
    spec = _TASK_TYPES.get(name)
    if spec is None:
        raise ValueError(f"Unknown task: {name}")
    module, type_name = spec
    task_type = getattr(import_module(module, __package__), type_name)
    return task_type(seed, viewer)
