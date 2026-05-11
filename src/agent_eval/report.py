"""Pretty + CSV + JSON report formatters."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict

from .runner import RunResult


def format_pretty(run: RunResult, color: bool = True) -> str:
    pad_id = max((len(r.task_id) for r in run.results), default=10)
    pad_cat = max((len(r.category) for r in run.results), default=8)

    lines = []
    for r in run.results:
        status = _color("PASS", "green", color) if r.passed else _color("FAIL", "red", color)
        lines.append(f"{status}  {r.task_id:<{pad_id}}  [{r.category:<{pad_cat}}]  {r.detail}")
    lines.append("")
    lines.append(f"{run.passed}/{run.total} passed ({100 * run.pass_rate:.1f}%)")
    by_cat = run.by_category()
    for cat in sorted(by_cat):
        s = by_cat[cat]
        lines.append(f"  {cat}: {int(s['passed'])}/{int(s['total'])} ({100 * s['pass_rate']:.1f}%)")
    if run.total_input_tokens or run.total_output_tokens:
        lines.append(
            f"tokens: {run.total_input_tokens} in, {run.total_output_tokens} out"
        )
    if run.total_latency_ms:
        lines.append(f"latency: {run.total_latency_ms:.1f} ms total")
    return "\n".join(lines)


def format_csv(run: RunResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "task_id",
            "category",
            "passed",
            "detail",
            "response_text",
            "tool_calls",
            "input_tokens",
            "output_tokens",
            "latency_ms",
            "error",
        ]
    )
    for r in run.results:
        writer.writerow(
            [
                r.task_id,
                r.category,
                "true" if r.passed else "false",
                r.detail,
                _truncate(r.response_text, 500),
                json.dumps(r.tool_calls),
                r.input_tokens,
                r.output_tokens,
                f"{r.latency_ms:.2f}",
                r.error,
            ]
        )
    return buf.getvalue()


def format_json(run: RunResult) -> str:
    payload: Dict[str, Any] = {
        "summary": {
            "total": run.total,
            "passed": run.passed,
            "failed": run.failed,
            "pass_rate": run.pass_rate,
            "by_category": run.by_category(),
            "total_input_tokens": run.total_input_tokens,
            "total_output_tokens": run.total_output_tokens,
            "total_latency_ms": run.total_latency_ms,
        },
        "results": [
            {
                "task_id": r.task_id,
                "category": r.category,
                "passed": r.passed,
                "detail": r.detail,
                "response_text": r.response_text,
                "tool_calls": r.tool_calls,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "latency_ms": r.latency_ms,
                "error": r.error,
            }
            for r in run.results
        ],
    }
    return json.dumps(payload, indent=2)


_COLORS = {"green": "\x1b[32m", "red": "\x1b[31m", "reset": "\x1b[0m"}


def _color(text: str, name: str, enabled: bool) -> str:
    if not enabled:
        return text
    return f"{_COLORS.get(name, '')}{text}{_COLORS['reset']}"


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[:n] + "..."
