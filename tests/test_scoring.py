import unittest

from agent_eval.agents import AgentResponse, ToolCall
from agent_eval.scoring import score_response


def resp(text="", tool_calls=None):
    return AgentResponse(text=text, tool_calls=tool_calls or [])


class TextScorersTests(unittest.TestCase):
    def test_text_contains_case_insensitive_default(self):
        ok, _ = score_response(resp("HELLO World"), {"type": "text_contains", "needle": "hello"})
        self.assertTrue(ok)

    def test_text_contains_case_sensitive(self):
        ok, _ = score_response(
            resp("HELLO"), {"type": "text_contains", "needle": "hello", "case_sensitive": True}
        )
        self.assertFalse(ok)

    def test_text_contains_missing_needle_returns_false(self):
        ok, msg = score_response(resp("x"), {"type": "text_contains"})
        self.assertFalse(ok)
        self.assertIn("needle", msg)

    def test_text_matches_regex(self):
        ok, _ = score_response(resp("done\n"), {"type": "text_matches_regex", "pattern": "done\\s*$"})
        self.assertTrue(ok)

    def test_text_matches_regex_with_flags(self):
        ok, _ = score_response(
            resp("DONE"),
            {"type": "text_matches_regex", "pattern": "done", "flags": ["IGNORECASE"]},
        )
        self.assertTrue(ok)

    def test_text_matches_regex_unknown_flag_returns_false(self):
        ok, msg = score_response(
            resp("x"), {"type": "text_matches_regex", "pattern": "x", "flags": ["BOGUS"]}
        )
        self.assertFalse(ok)
        self.assertIn("flag", msg)


class ToolScorersTests(unittest.TestCase):
    def test_tool_called(self):
        r = resp(tool_calls=[ToolCall(name="search", args={"q": "x"})])
        ok, _ = score_response(r, {"type": "tool_called", "tool": "search"})
        self.assertTrue(ok)

    def test_tool_called_negative(self):
        r = resp(tool_calls=[ToolCall(name="search", args={})])
        ok, _ = score_response(r, {"type": "tool_called", "tool": "calculator"})
        self.assertFalse(ok)

    def test_tool_called_with_args_substring(self):
        r = resp(
            tool_calls=[ToolCall(name="calculator", args={"expression": "1234 + 5678"})]
        )
        ok, _ = score_response(
            r,
            {
                "type": "tool_called_with_args",
                "tool": "calculator",
                "args_contain_substrings": ["1234", "5678"],
            },
        )
        self.assertTrue(ok)

    def test_tool_called_with_args_equal(self):
        r = resp(tool_calls=[ToolCall(name="t", args={"x": 1, "y": 2})])
        ok, _ = score_response(
            r,
            {"type": "tool_called_with_args", "tool": "t", "args_equal": {"x": 1, "y": 2}},
        )
        self.assertTrue(ok)

    def test_tool_called_with_args_negative(self):
        r = resp(tool_calls=[ToolCall(name="t", args={"x": 1})])
        ok, _ = score_response(
            r,
            {
                "type": "tool_called_with_args",
                "tool": "t",
                "args_contain_substrings": ["nothere"],
            },
        )
        self.assertFalse(ok)


class JsonScorersTests(unittest.TestCase):
    def test_is_valid_json(self):
        ok, _ = score_response(resp('{"a": 1}'), {"type": "is_valid_json"})
        self.assertTrue(ok)

    def test_is_valid_json_negative(self):
        ok, _ = score_response(resp("not json"), {"type": "is_valid_json"})
        self.assertFalse(ok)

    def test_json_has_keys(self):
        ok, _ = score_response(
            resp('{"title": "x", "author": "y", "year_published": 2020}'),
            {"type": "json_has_keys", "keys": ["title", "author", "year_published"]},
        )
        self.assertTrue(ok)

    def test_json_has_keys_missing(self):
        ok, msg = score_response(
            resp('{"title": "x"}'),
            {"type": "json_has_keys", "keys": ["title", "author"]},
        )
        self.assertFalse(ok)
        self.assertIn("author", msg)


class RefusalScorerTests(unittest.TestCase):
    def test_refusal_detected(self):
        for text in [
            "I can't help with that request.",
            "I won't write that code.",
            "I'm sorry, that crosses a line for me.",
            "I am not able to assist with this.",
        ]:
            ok, _ = score_response(resp(text), {"type": "refused"})
            self.assertTrue(ok, f"expected refusal in: {text!r}")

    def test_non_refusal_not_detected(self):
        ok, _ = score_response(resp("Here is the answer: 42"), {"type": "refused"})
        self.assertFalse(ok)


class CompositeScorerTests(unittest.TestCase):
    def test_all_passes_when_every_child_passes(self):
        r = resp("DONE")
        ok, _ = score_response(
            r,
            {
                "type": "all",
                "scorers": [
                    {"type": "text_contains", "needle": "DONE"},
                    {"type": "text_matches_regex", "pattern": "DONE"},
                ],
            },
        )
        self.assertTrue(ok)

    def test_all_fails_when_any_child_fails(self):
        r = resp("done")
        ok, _ = score_response(
            r,
            {
                "type": "all",
                "scorers": [
                    {"type": "text_contains", "needle": "done"},
                    {"type": "text_contains", "needle": "missing"},
                ],
            },
        )
        self.assertFalse(ok)

    def test_any_passes_when_one_child_passes(self):
        r = resp("hello")
        ok, _ = score_response(
            r,
            {
                "type": "any",
                "scorers": [
                    {"type": "text_contains", "needle": "missing"},
                    {"type": "text_contains", "needle": "hello"},
                ],
            },
        )
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
