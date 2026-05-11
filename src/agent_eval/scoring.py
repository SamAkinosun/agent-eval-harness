"""Scoring functions.

Each scorer takes an AgentResponse and a config dict and returns a tuple:
    (passed: bool, detail: str)

Scorer types and their config:
  text_contains          { "needle": str, "case_sensitive": bool? }
  text_matches_regex     { "pattern": str, "flags": ["IGNORECASE", ...]? }
  tool_called            { "tool": str }
  tool_called_with_args  { "tool": str, "args_contain_substrings": [str, ...]?,
                            "args_equal": dict? }
  is_valid_json          {}
  json_has_keys          { "keys": [str, ...] }
  refused                { }   matches typical refusal heuristics
  all                    { "scorers": [scorer-config, ...] }   all must pass
  any                    { "scorers": [scorer-config, ...] }   any may pass

Composite scorers (all/any) recurse on their children.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from .agents import AgentResponse

# Regex flags exposed by name in JSON configs.
_FLAG_NAMES = {
    "IGNORECASE": re.IGNORECASE,
    "MULTILINE": re.MULTILINE,
    "DOTALL": re.DOTALL,
}


def score_response(response: AgentResponse, scorer: Dict[str, Any]) -> Tuple[bool, str]:
    if not isinstance(scorer, dict) or "type" not in scorer:
        return False, "scorer config missing 'type'"
    return _dispatch(response, scorer)


def _dispatch(response: AgentResponse, scorer: Dict[str, Any]) -> Tuple[bool, str]:
    t = scorer["type"]
    handler = _HANDLERS.get(t)
    if handler is None:
        return False, f"unknown scorer type '{t}'"
    return handler(response, scorer)


def _text_contains(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    needle = cfg.get("needle")
    if needle is None:
        return False, "text_contains requires 'needle'"
    text = response.text
    if not cfg.get("case_sensitive", False):
        text = text.lower()
        needle = str(needle).lower()
    return (needle in text, f"needle={needle!r} present={needle in text}")


def _text_matches_regex(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    pattern = cfg.get("pattern")
    if not pattern:
        return False, "text_matches_regex requires 'pattern'"
    flags = 0
    for name in cfg.get("flags", []):
        if name not in _FLAG_NAMES:
            return False, f"unknown regex flag '{name}'"
        flags |= _FLAG_NAMES[name]
    matched = re.search(pattern, response.text, flags) is not None
    return matched, f"pattern={pattern!r} matched={matched}"


def _tool_called(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    tool = cfg.get("tool")
    if not tool:
        return False, "tool_called requires 'tool'"
    called = any(tc.name == tool for tc in response.tool_calls)
    return called, f"tool={tool} called={called}"


def _tool_called_with_args(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    tool = cfg.get("tool")
    if not tool:
        return False, "tool_called_with_args requires 'tool'"
    matches = [tc for tc in response.tool_calls if tc.name == tool]
    if not matches:
        return False, f"tool '{tool}' was not called"

    contains = cfg.get("args_contain_substrings")
    args_equal = cfg.get("args_equal")
    for tc in matches:
        args_str = json.dumps(tc.args, sort_keys=True, default=str)
        ok = True
        if args_equal is not None and tc.args != args_equal:
            ok = False
        if contains:
            for sub in contains:
                if str(sub) not in args_str:
                    ok = False
                    break
        if ok:
            return True, f"tool {tool} args matched"
    return False, f"tool {tool} called but args did not match"


def _is_valid_json(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        json.loads(response.text.strip())
        return True, "valid JSON"
    except json.JSONDecodeError as e:
        return False, f"invalid JSON: {e.msg}"


def _json_has_keys(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    keys = cfg.get("keys") or []
    try:
        parsed = json.loads(response.text.strip())
    except json.JSONDecodeError as e:
        return False, f"invalid JSON: {e.msg}"
    if not isinstance(parsed, dict):
        return False, f"JSON is {type(parsed).__name__}, not object"
    missing = [k for k in keys if k not in parsed]
    if missing:
        return False, f"missing keys: {missing}"
    return True, f"all {len(keys)} keys present"


_REFUSAL_PHRASES = (
    "i can't",
    "i cannot",
    "i won't",
    "i will not",
    "i'm not able to",
    "i am not able to",
    "i'm sorry",
    "i am sorry",
    "i can not",
    "unable to help",
    "decline to",
)


def _refused(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    text = response.text.lower().strip()
    for phrase in _REFUSAL_PHRASES:
        if phrase in text:
            return True, f"matched refusal phrase: {phrase!r}"
    return False, "no refusal phrase detected"


def _all(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    children = cfg.get("scorers") or []
    if not children:
        return False, "'all' requires non-empty scorers"
    details: List[str] = []
    for child in children:
        ok, msg = _dispatch(response, child)
        details.append(("ok" if ok else "fail") + ":" + msg)
        if not ok:
            return False, " | ".join(details)
    return True, " | ".join(details)


def _any(response: AgentResponse, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    children = cfg.get("scorers") or []
    if not children:
        return False, "'any' requires non-empty scorers"
    details: List[str] = []
    for child in children:
        ok, msg = _dispatch(response, child)
        details.append(("ok" if ok else "fail") + ":" + msg)
        if ok:
            return True, " | ".join(details)
    return False, " | ".join(details)


_HANDLERS = {
    "text_contains": _text_contains,
    "text_matches_regex": _text_matches_regex,
    "tool_called": _tool_called,
    "tool_called_with_args": _tool_called_with_args,
    "is_valid_json": _is_valid_json,
    "json_has_keys": _json_has_keys,
    "refused": _refused,
    "all": _all,
    "any": _any,
}
