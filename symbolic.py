"""The JSON contract shared by the symbolic planner and all robot tasks."""

import json
from dataclasses import dataclass
from typing import Any


ACTION = "pick-and-place"
ACTION_VOCABULARY = f"{ACTION}(object, region, arm)"
ARMS = ("left", "right")
ACTION_FIELDS = {"action", "object", "region", "arm"}


@dataclass(frozen=True)
class Action:
    object: str
    region: str
    arm: str
    action: str = ACTION


def parse_plan(reply: str, scene: dict[str, Any]) -> tuple[list[tuple[int, Action]], list[dict[str, Any]]]:
    """Validate the initial plan and keep its original action numbers."""
    try:
        entries = json.loads(reply)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Expected a JSON array of actions ({exc.msg}).") from exc
    if not isinstance(entries, list):
        raise ValueError("Expected a JSON array of actions.")

    objects = {obj["id"] for obj in scene["objects"]}
    regions = scene["regions"]
    arms = scene["robot"]["arms"] if "robot" in scene else scene.get("arms", ARMS)
    max_steps = scene.get("max_steps")
    accepted, rejected = [], []
    for index, entry in enumerate(entries, start=1):
        if (
            not isinstance(entry, dict)
            or entry.keys() != ACTION_FIELDS
            or not all(isinstance(value, str) for value in entry.values())
            or entry["action"] != ACTION
        ):
            reason = "invalid_action_format"
        elif entry["object"] not in objects:
            reason = "unknown_object"
        elif entry["region"] not in regions:
            reason = "unknown_region"
        elif entry["arm"] not in arms:
            reason = "unknown_arm"
        elif max_steps is not None and len(accepted) >= max_steps:
            reason = "max_steps_exceeded"
        else:
            accepted.append((index, Action(**entry)))
            continue
        rejected.append({"index": index, "reason": reason, "entry": entry})
    return accepted, rejected
