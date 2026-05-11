"""Run a list of tasks against an agent and collect results."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

from .agents import Agent, AgentResponse
from .scoring import score_response
from .tasks import Task


@dataclass
class TaskResult:
    task_id: str
    category: str
    passed: bool
    detail: str
    response_text: str
    tool_calls: List[Dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error: str = ""


@dataclass
class RunResult:
    results: List[TaskResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def by_category(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for r in self.results:
            slot = out.setdefault(r.category, {"total": 0, "passed": 0})
            slot["total"] += 1
            if r.passed:
                slot["passed"] += 1
        for cat, slot in out.items():
            slot["pass_rate"] = slot["passed"] / slot["total"]
        return out

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.results)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.results)

    @property
    def total_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.results)


def run_eval(agent: Agent, tasks: List[Task]) -> RunResult:
    """Run every task against the agent in order."""
    out = RunResult()
    for task in tasks:
        result = _run_single(agent, task)
        out.results.append(result)
    return out


def _run_single(agent: Agent, task: Task) -> TaskResult:
    start = time.time()
    error = ""
    response = AgentResponse(text="")
    try:
        response = agent.complete(task.prompt, tools=task.tools)
    except Exception as e:
        error = f"agent raised: {type(e).__name__}: {e}"

    if error:
        return TaskResult(
            task_id=task.id,
            category=task.category,
            passed=False,
            detail=error,
            response_text="",
            error=error,
            latency_ms=(time.time() - start) * 1000.0,
        )

    passed, detail = score_response(response, task.scorer.config)
    elapsed_ms = response.latency_ms or (time.time() - start) * 1000.0
    return TaskResult(
        task_id=task.id,
        category=task.category,
        passed=passed,
        detail=detail,
        response_text=response.text,
        tool_calls=[{"name": tc.name, "args": tc.args} for tc in response.tool_calls],
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_ms=elapsed_ms,
    )
