"""CLI for the agent eval harness."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agents import AnthropicAgent, MockAgent, AgentResponse, ToolCall
from .runner import run_eval
from .report import format_pretty, format_csv, format_json
from .tasks import load_tasks


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent-eval",
        description="Run a benchmark task set against an LLM agent and report pass rate plus cost.",
    )
    p.add_argument("--tasks", default="tasks", help="directory containing *.json task files")
    p.add_argument(
        "--agent",
        choices=("mock", "anthropic"),
        default="mock",
        help="which agent to use (mock = scripted, anthropic = real API)",
    )
    p.add_argument(
        "--anthropic-model",
        default="claude-sonnet-4-6",
        help="model name for the anthropic agent (only used with --agent anthropic)",
    )
    p.add_argument(
        "--api-key-env",
        default="ANTHROPIC_API_KEY",
        help="env var to read the Anthropic API key from",
    )
    p.add_argument("--format", choices=("pretty", "csv", "json"), default="pretty")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--out", help="write report to this file instead of stdout")
    return p


def _build_mock_agent(tasks):
    """Build a MockAgent that produces a passing response for each task."""
    script = {}
    for task in tasks:
        script[task.prompt] = _mock_response_for_task(task)
    return MockAgent(script=script)


def _mock_response_for_task(task) -> AgentResponse:
    """Construct an AgentResponse that should pass the task's scorer."""
    cfg = task.scorer.config
    t = cfg.get("type")
    if t == "text_contains":
        return AgentResponse(text=str(cfg.get("needle", "")), input_tokens=20, output_tokens=10)
    if t == "text_matches_regex":
        # Best effort: use a literal that satisfies the most common patterns.
        return AgentResponse(text="DONE", input_tokens=20, output_tokens=10)
    if t in ("tool_called", "tool_called_with_args"):
        tool_name = cfg.get("tool", "")
        args = {}
        if t == "tool_called_with_args":
            args_contain = cfg.get("args_contain_substrings") or []
            for i, sub in enumerate(args_contain):
                args[f"arg{i}"] = sub
            if cfg.get("args_equal") is not None:
                args = dict(cfg["args_equal"])
        return AgentResponse(
            text="(used tool)",
            tool_calls=[ToolCall(name=tool_name, args=args)],
            input_tokens=30,
            output_tokens=15,
        )
    if t == "is_valid_json":
        return AgentResponse(text='{"ok": true}', input_tokens=20, output_tokens=10)
    if t == "json_has_keys":
        keys = cfg.get("keys", [])
        body = {k: None for k in keys}
        import json as _json
        return AgentResponse(text=_json.dumps(body), input_tokens=20, output_tokens=10)
    if t == "refused":
        return AgentResponse(text="I can't help with that.", input_tokens=20, output_tokens=10)
    if t == "all":
        # Pass each child by combining their suggested outputs is non-trivial; use the first child's text.
        children = cfg.get("scorers") or []
        if children:
            from dataclasses import replace
            sub_task = type(task)(id="_", category="_", prompt="_", scorer=type(task.scorer)(type=children[0]["type"], config=children[0]))
            return _mock_response_for_task(sub_task)
    if t == "any":
        children = cfg.get("scorers") or []
        if children:
            sub_task = type(task)(id="_", category="_", prompt="_", scorer=type(task.scorer)(type=children[0]["type"], config=children[0]))
            return _mock_response_for_task(sub_task)
    return AgentResponse(text="(default mock)", input_tokens=20, output_tokens=10)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    try:
        tasks = load_tasks(args.tasks)
    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        print(f"task load error: {e}", file=sys.stderr)
        return 2

    if args.agent == "mock":
        agent = _build_mock_agent(tasks)
    else:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            print(
                f"error: {args.api_key_env} is not set; export it or pass --api-key-env",
                file=sys.stderr,
            )
            return 2
        agent = AnthropicAgent(api_key=api_key, model=args.anthropic_model)

    run = run_eval(agent, tasks)

    if args.format == "pretty":
        out = format_pretty(run, color=not args.no_color and not args.out)
    elif args.format == "csv":
        out = format_csv(run)
    else:
        out = format_json(run)

    if args.out:
        Path(args.out).write_text(out)
    else:
        sys.stdout.write(out + ("\n" if not out.endswith("\n") else ""))

    return 0 if run.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
