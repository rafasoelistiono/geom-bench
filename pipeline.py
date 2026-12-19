"""One scene, one symbolic plan, and one ordered execution episode."""

import json
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Protocol

from observation import build_observation, region_properties
from symbolic import ACTION, ARMS, Action, parse_plan

SYSTEM_PROMPT = f"""You are the high-level planner for a tabletop manipulation robot.
You receive the scene and goal once, before anything moves. Plan the entire task now. You will not be asked again or see any action results.

Return only a JSON list of action objects in execution order, with no prose, Markdown, or code fences.
Each action has the form {{"action":"{ACTION}","object":"<id>","region":"<id>","arm":"{'|'.join(ARMS)}"}}.
Use only actions from action_vocabulary and object, region, and arm IDs listed in the observation.
Each action picks one object and places it in a named region. Plan at most max_steps actions.
Compare horizontal distance to the arm base with reach_radius when choosing an arm.
Reason from the goal and the scene before choosing an action order.
"""
USER_INSTRUCTIONS = """Plan the entire task now, before anything moves. You will not be asked again or see any action results.
Respond with only a JSON list of action objects in execution order."""


PlanSource = Callable[[str, str], str]
ActionObserver = Callable[[dict[str, Any]], None]


class EpisodeTask(Protocol):
    """The episode runner uses only these capabilities of a scene."""

    def observe(self) -> dict[str, Any]: ...

    def execute(self, action: Action) -> dict[str, Any]: ...

    def evaluate(self) -> dict[str, Any]: ...

    def motion_summary(self, outcomes: list[dict[str, Any]]) -> dict[str, Any]: ...


def run_episode(task: EpisodeTask, goal: str, plan_once: PlanSource,
                on_action: ActionObserver | None = None) -> dict[str, Any]:
    """Ask for one plan and execute its accepted actions in order."""
    initial_scene = task.observe()
    observation = build_observation(initial_scene, goal)
    system_message = SYSTEM_PROMPT
    properties = region_properties(initial_scene)
    if properties:
        system_message += f"\nRegion properties: {json.dumps(properties, allow_nan=False)}\n"
    system_message += f"\nObservation : {json.dumps(observation, indent=2, allow_nan=False)}"
    user_message = f"Goal: {observation['goal']}\n\n{USER_INSTRUCTIONS}"
    reply = plan_once(system_message, user_message)
    buffer, rejected = parse_plan(reply, observation)

    outcomes = []
    for index, action in buffer:
        result = task.execute(action)
        outcome = {"index": index, "action": asdict(action), **result}
        outcomes.append(outcome)
        if on_action is not None:
            on_action(outcome)

    return {
        "task": initial_scene["task_id"],
        "seed": initial_scene.get("seed"),
        "goal": goal,
        "initial_observation": observation,
        "region_properties": properties,
        "actions": outcomes,
        "rejected_actions": rejected,
        "evaluation": task.evaluate(),
        "motion": task.motion_summary(outcomes),
    }
