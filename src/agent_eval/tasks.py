"""Task definitions and loader.

A task is a JSON file with:
  - id (string, unique within a run)
  - category (string, e.g. 'tool-calling', 'reasoning', 'refusal', 'format')
  - prompt (string, the user message sent to the agent)
  - tools (optional list of {name, description})
  - scorer (object describing how to score the response)

Scorer shapes are documented in scoring.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

VALID_CATEGORIES = ("tool-calling", "reasoning", "refusal", "format")
VALID_SCORERS = (
    "text_contains",
    "text_matches_regex",
    "tool_called",
    "tool_called_with_args",
    "is_valid_json",
    "json_has_keys",
    "refused",
    "all",
    "any",
)


@dataclass
class TaskScorer:
    type: str
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Task:
    id: str
    category: str
    prompt: str
    scorer: TaskScorer
    tools: List[Dict[str, str]] = field(default_factory=list)


def load_task_file(path: Union[str, Path]) -> Task:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"task file not found: {p}")
    try:
        raw = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{p} is not valid JSON: {e.msg}") from e
    return _build_task(raw, source=str(p))


def load_tasks(directory: Union[str, Path]) -> List[Task]:
    """Load every *.json task file in a directory, sorted by id."""
    d = Path(directory)
    if not d.is_dir():
        raise NotADirectoryError(f"not a directory: {d}")
    tasks: List[Task] = []
    seen_ids = set()
    for entry in sorted(d.glob("*.json")):
        task = load_task_file(entry)
        if task.id in seen_ids:
            raise ValueError(f"duplicate task id '{task.id}' in {entry}")
        seen_ids.add(task.id)
        tasks.append(task)
    return tasks


def _build_task(raw: dict, source: str) -> Task:
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: task root must be an object")
    for required in ("id", "category", "prompt", "scorer"):
        if required not in raw:
            raise ValueError(f"{source}: missing required field '{required}'")
    if raw["category"] not in VALID_CATEGORIES:
        raise ValueError(
            f"{source}: invalid category '{raw['category']}', must be one of {VALID_CATEGORIES}"
        )
    scorer_raw = raw["scorer"]
    if not isinstance(scorer_raw, dict) or "type" not in scorer_raw:
        raise ValueError(f"{source}: scorer must be an object with a 'type'")
    if scorer_raw["type"] not in VALID_SCORERS:
        raise ValueError(
            f"{source}: invalid scorer type '{scorer_raw['type']}', must be one of {VALID_SCORERS}"
        )
    tools = raw.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError(f"{source}: tools must be a list")
    return Task(
        id=str(raw["id"]),
        category=str(raw["category"]),
        prompt=str(raw["prompt"]),
        scorer=TaskScorer(type=scorer_raw["type"], config=dict(scorer_raw)),
        tools=tools,
    )
