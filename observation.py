"""Build the planner's observation from a snapshot of the initial scene."""

from typing import Any

from symbolic import ACTION_VOCABULARY


def build_observation(scene: dict[str, Any], goal: str) -> dict[str, Any]:
    """Use planar arm bases and XYZ coordinates in metres for named regions."""
    return {
        "task_id": scene["benchmark_task_id"],
        "goal": goal,
        "step": 0,
        "max_steps": scene["max_steps"],
        "held_object": None,
        "robot": {
            "arms": {
                name: {"base": arm["base_position"][:2], "reach_radius": arm["reach_radius"]}
                for name, arm in scene["arms"].items()
            },
        },
        "objects": scene["objects"],
        "regions": {name: region["position"] for name, region in scene["regions"].items()},
        "action_vocabulary": [ACTION_VOCABULARY],
    }


def region_properties(scene: dict[str, Any]) -> dict[str, Any]:
    """Keep color and dynamic-region information alongside the XYZ-only observation."""
    properties = {}
    for name, region in scene["regions"].items():
        details = {field: value for field, value in region.items() if field != "position"}
        if details:
            properties[name] = details
    return properties
