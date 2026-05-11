import json
import unittest

from agent_eval.agents import AgentResponse, MockAgent, ToolCall
from agent_eval.runner import run_eval
from agent_eval.report import format_csv, format_json, format_pretty
from agent_eval.tasks import Task, TaskScorer


def t(id, scorer):
    return Task(id=id, category="reasoning", prompt="p", scorer=TaskScorer(type=scorer["type"], config=scorer))


class ReportFormatsTests(unittest.TestCase):
    def setUp(self):
        tasks = [
            t("t1", {"type": "text_contains", "needle": "hello"}),
            t("t2", {"type": "text_contains", "needle": "missing"}),
        ]
        agent = MockAgent(default=AgentResponse(text="hello"))
        self.run = run_eval(agent, tasks)

    def test_pretty_includes_pass_and_fail(self):
        out = format_pretty(self.run, color=False)
        self.assertIn("PASS", out)
        self.assertIn("FAIL", out)
        self.assertIn("1/2 passed", out)

    def test_csv_round_trips(self):
        import csv
        import io

        out = format_csv(self.run)
        rows = list(csv.reader(io.StringIO(out)))
        # header + 2 results
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0][0], "task_id")
        self.assertEqual(rows[1][0], "t1")

    def test_json_payload_has_summary_and_results(self):
        out = format_json(self.run)
        parsed = json.loads(out)
        self.assertIn("summary", parsed)
        self.assertIn("results", parsed)
        self.assertEqual(parsed["summary"]["total"], 2)
        self.assertEqual(parsed["summary"]["passed"], 1)


if __name__ == "__main__":
    unittest.main()
