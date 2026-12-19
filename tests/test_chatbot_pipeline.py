import json
from types import SimpleNamespace

import numpy as np
import pytest

from chatbot import main
from llm import LLM
from metrics.report import summarize_motion
from pipeline import run_episode
from robot.actuation import SimulationCheckpoint
from robot.tasks import create_task
from symbolic import parse_plan


def test_one_plan_preserves_action_order_and_skips_failures():
    scene = {
        "task_id": "test", "benchmark_task_id": "test_benchmark", "max_steps": 2,
        "objects": [{"id": "glass"}],
        "regions": {"staging": {"position": [0, 0, 0]}, "cell": {"position": [0.2, 0, 0]}},
        "arms": {"left": {"base_position": [-0.4, 0, 0], "reach_radius": 0.5},
                 "right": {"base_position": [0.4, 0, 0], "reach_radius": 0.5}},
    }
    calls, executed = [], []

    class Scene:
        def observe(self):
            return scene

        def execute(self, action):
            executed.append((action.region, action.arm))
            return {"ok": action.region != "staging"}

        def evaluate(self):
            return {"success": False}

        def motion_summary(self, outcomes):
            return {"attempted": len(outcomes)}

    def complete(system, user):
        calls.append((system, user))
        return json.dumps([{"action": "pick-and-place", "object": "glass",
                            "region": "staging", "arm": "right"},
                           {"action": "pick-and-place", "object": "unknown",
                            "region": "cell", "arm": "left"},
                           {"action": "pick-and-place", "object": "glass",
                            "region": "cell", "arm": "left"},
                           {"action": "pick-and-place", "object": "glass",
                            "region": "cell", "arm": "left"}])

    result = run_episode(Scene(), "Put the glass in its cell.", complete)
    assert len(calls) == 1
    system, user = calls[0]
    assert json.loads(system.split("\nObservation : ")[1]) == result["initial_observation"]
    assert user.startswith("Goal: Put the glass in its cell.\n")
    assert executed == [("staging", "right"), ("cell", "left")]
    assert [item["index"] for item in result["actions"]] == [1, 3]
    assert [(item["index"], item["reason"]) for item in result["rejected_actions"]] == [
        (2, "unknown_object"), (4, "max_steps_exceeded"),
    ]
    assert result["motion"]["attempted"] == 2


@pytest.mark.parametrize(("name", "task_id", "objects", "arms", "max_steps"), [
    ("tidy", "aloha_color_match", 6, 2, 14), ("stack", "aloha_stack", 6, 2, 14),
    ("shelf", "aloha_shelf", 12, 1, 20), ("dualshelf", "aloha_dualshelf", 12, 2, 20),
    ("tidyshelf", "aloha_tidyshelf", 12, 1, 30), ("footprint", "aloha_footprint", 5, 2, 14),
])
def test_detailed_prompt_contains_the_initial_observation(name, task_id, objects, arms, max_steps):
    task = create_task(name, seed=0)
    try:
        goal = task.goal(detailed=True)
        snapshot = task.observe()

        def complete(system, user):
            assert user.startswith(f"Goal: {goal}\n")
            assert "Observation :" not in user
            observation = json.loads(system.split("\nObservation : ")[1])
            assert set(observation) == {
                "task_id", "goal", "step", "max_steps", "held_object", "robot",
                "objects", "regions", "action_vocabulary",
            }
            assert observation["task_id"] == task_id
            assert observation["goal"] == goal
            assert observation["max_steps"] == max_steps
            assert observation["step"] == 0 and observation["held_object"] is None
            assert observation["action_vocabulary"] == ["pick-and-place(object, region, arm)"]
            assert len(observation["robot"]["arms"]) == arms
            for arm, values in observation["robot"]["arms"].items():
                assert values == {"base": snapshot["arms"][arm]["base_position"][:2],
                                  "reach_radius": snapshot["arms"][arm]["reach_radius"]}
            assert len(observation["objects"]) == objects
            assert observation["objects"] == snapshot["objects"]
            assert observation["regions"] == {
                label: region["position"] for label, region in snapshot["regions"].items()
            }
            assert all(len(xyz) == 3 for xyz in observation["regions"].values())
            if name == "tidy":
                assert '"B": {"color": "orange"}' in system
            if name in {"dualshelf", "tidyshelf"}:
                assert "Reference point. Execution chooses a free" in system
            return "[]"

        report = run_episode(task, goal, complete)
        assert report["task"] == name and report["seed"] == 0
        assert report["evaluation"]["success"] is False
        if name == "tidy":
            assert report["region_properties"]["B"]["color"] == "orange"
    finally:
        task.close()


@pytest.mark.parametrize(("provider", "route", "payload"), [
    ("openai", "chat/completions", {"choices": [{"message": {"content": "[]"}}]}),
    ("anthropic", "messages", {"content": [{"type": "text", "text": "[]"}]}),
])
def test_provider_adapters_send_one_request(monkeypatch, provider, route, payload):
    """Exercise both HTTP contracts without credentials or network access."""
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(ok=True, is_redirect=False, json=lambda: payload)

    assert LLM(post)("system prompt", "user goal") == "[]"
    (url, request), = calls
    assert url == f"https://example.invalid/v1/{route}"
    assert request["json"]["model"] == "test-model"
    assert request["json"]["messages"][-1] == {"role": "user", "content": "user goal"}
    assert request["allow_redirects"] is False
    if provider == "openai":
        assert request["headers"]["Authorization"] == "Bearer test-key"
        assert request["json"]["messages"][0] == {"role": "system", "content": "system prompt"}
    else:
        assert request["headers"]["x-api-key"] == "test-key"
        assert request["json"]["system"] == "system prompt"


def test_observe_does_not_load_a_plan_source(monkeypatch, capsys):
    def unexpected_plan_source(_path):
        pytest.fail("Observation should not configure an LLM or read a plan file.")

    monkeypatch.setattr("chatbot._plan_source", unexpected_plan_source)
    main(["tidy", "--observe", "--detailed"])
    detailed = json.loads(capsys.readouterr().out)
    main(["tidy", "--observe"])
    minimal = json.loads(capsys.readouterr().out)
    assert detailed["task_id"] == "aloha_color_match"
    assert minimal["goal"] == "Tidy up the table."
    assert detailed["goal"].startswith("Place each glass")
    assert detailed == {**minimal, "goal": detailed["goal"]}


def test_checkpoint_restores_joints_and_grasp_constraints():
    task = create_task("tidy")
    try:
        positions = task.data.qpos.copy()
        constraints = task.model.eq_data.copy()
        active_constraints = task.data.eq_active.copy()
        before_move = SimulationCheckpoint(task.model, task.data)

        task.data.qpos[0] += 0.1
        task.model.eq_data[0, 0] += 0.1
        task.data.eq_active[0] = not active_constraints[0]
        before_move.restore()

        np.testing.assert_array_equal(task.data.qpos, positions)
        np.testing.assert_array_equal(task.model.eq_data, constraints)
        np.testing.assert_array_equal(task.data.eq_active, active_constraints)
    finally:
        task.close()


def test_parser_checks_the_arms_exposed_by_the_scene():
    scene = {"objects": [{"id": "glass"}], "regions": {"cell": [0, 0, 0]}, "robot": {"arms": {"left": {}}}}
    action = {"action": "pick-and-place", "object": "glass", "region": "cell", "arm": "right"}

    accepted, rejected = parse_plan(json.dumps([action, dict(action, arm="left")]), scene)

    assert [(index, move.arm) for index, move in accepted] == [(2, "left")]
    assert rejected == [{"index": 1, "reason": "unknown_arm", "entry": action}]


def test_motion_summary_weights_waypoints_within_each_arm():
    def segment(count, clearance):
        return {"status": "FEASIBLE", "waypoints": [None] * count,
                "clearance_mean_m": clearance, "clearance_min_m": clearance,
                "joint_length_rad": 1.0, "tcp_length_m": 0.1, "sparc": -1.5}

    summary = summarize_motion([
        {"action": {"arm": "left"}, "motion_feasible": True,
         "planning_attempts": [segment(3, 0.1), segment(1, 0.3)]},
        {"action": {"arm": "right"}, "motion_feasible": False,
         "planning_attempts": [segment(2, 0.4), {"status": "NO_PATH"}]},
    ])

    assert summary["clearance_mean_m"] == pytest.approx((0.15 + 0.4) / 2)
    assert summary["failure_attempt_ratio"] == pytest.approx(1 / 4)
    assert summary["motion_plan_existence"] == pytest.approx(1 / 2)
