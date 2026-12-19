"""Run the Chatbot Geometric pipeline on one tabletop scene."""

import argparse
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from observation import build_observation
from pipeline import PlanSource, run_episode
from robot import TASKS


ROOT = Path(__file__).resolve().parent


def print_action(outcome: dict[str, Any]) -> None:
    action = outcome["action"]
    status = "OK" if outcome["ok"] else outcome["reason"]
    print(f'{outcome["index"]}. {action["object"]} → {action["region"]} ({action["arm"]}): {status}')


def _argument_parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=TASKS, help="tabletop scene to run")
    cli.add_argument("--goal", help="replace the default natural-language goal")
    cli.add_argument("--detailed", action="store_true", help="include the task constraints in the default goal")
    cli.add_argument("--seed", type=int, help="select a deterministic initial layout")
    cli.add_argument("--viewer", action="store_true", help="show MuJoCo motion and keep the final scene open")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--observe", action="store_true", help="print the initial scene without calling an LLM")
    mode.add_argument("--plan", type=Path, help="execute a saved JSON plan without calling an LLM")
    return cli


def _plan_source(plan_path: Path | None) -> PlanSource:
    if plan_path is not None:
        reply = plan_path.read_text(encoding="utf-8-sig")

        def saved_plan(_system: str, _user: str) -> str:
            return reply

        return saved_plan

    from dotenv import load_dotenv
    from llm import LLM

    load_dotenv(ROOT / ".env", interpolate=False)
    return LLM()


def _save_report(report: dict[str, Any]) -> Path:
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = output / f"{report['task']}-{timestamp}.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return destination


def _print_summary(report: dict[str, Any], destination: Path) -> None:
    outcome = report["evaluation"]
    print(f'Goal achieved: {outcome["success"]} ({outcome["placed"]}/{outcome["total"]})')
    if report["rejected_actions"]:
        print(f'Rejected JSON entries: {len(report["rejected_actions"])}')
    print(f"Result: {destination}")


def main(argv: Sequence[str] | None = None) -> None:
    cli = _argument_parser()
    args = cli.parse_args(argv)
    try:
        from robot.tasks import create_task

        plan_once = None if args.observe else _plan_source(args.plan)
        with closing(create_task(args.task, args.seed, args.viewer)) as task:
            goal = args.goal or task.goal(args.detailed)
            if plan_once is None:
                observation = build_observation(task.observe(), goal)
                print(json.dumps(observation, indent=2, allow_nan=False))
                return

            task.require_motion_planner()
            if args.viewer:
                print("MuJoCo viewer opened. Switch to the MuJoCo window to watch the motion.", flush=True)
            report = run_episode(task, goal, plan_once, print_action)
            _print_summary(report, _save_report(report))
            if args.viewer and task.viewer.is_running():
                print("Close the MuJoCo window to return to PowerShell.", flush=True)
                task.wait_for_viewer()
    except (OSError, ValueError, ImportError) as exc:
        cli.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
