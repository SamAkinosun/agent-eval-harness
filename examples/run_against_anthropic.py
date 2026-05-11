"""Example: run the bundled task suite against the real Anthropic API.

Requires ANTHROPIC_API_KEY in the environment. The script prints the
pretty report; pass --csv or --json to capture machine-readable output.

Usage:
    PYTHONPATH=src python3 examples/run_against_anthropic.py
    PYTHONPATH=src python3 examples/run_against_anthropic.py --model claude-haiku-4-5
"""

import argparse
import os
import sys
from pathlib import Path

from agent_eval.agents import AnthropicAgent
from agent_eval.report import format_csv, format_json, format_pretty
from agent_eval.runner import run_eval
from agent_eval.tasks import load_tasks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--format", choices=("pretty", "csv", "json"), default="pretty")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    tasks = load_tasks(repo_root / "tasks")
    agent = AnthropicAgent(api_key=api_key, model=args.model)
    run = run_eval(agent, tasks)

    if args.format == "pretty":
        print(format_pretty(run, color=False))
    elif args.format == "csv":
        print(format_csv(run))
    else:
        print(format_json(run))
    return 0 if run.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
