import unittest
from pathlib import Path

from agent_eval.agents import AgentResponse, MockAgent, ToolCall
from agent_eval.runner import run_eval
from agent_eval.tasks import Task, TaskScorer, load_tasks

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_task(id, category, prompt, scorer_cfg, tools=None):
    return Task(
        id=id,
        category=category,
        prompt=prompt,
        scorer=TaskScorer(type=scorer_cfg["type"], config=scorer_cfg),
        tools=tools or [],
    )


class RunnerTests(unittest.TestCase):
    def test_passing_task_marked_passed(self):
        task = make_task("t1", "reasoning", "say hello", {"type": "text_contains", "needle": "hello"})
        agent = MockAgent(default=AgentResponse(text="hello world"))
        run = run_eval(agent, [task])
        self.assertEqual(run.passed, 1)
        self.assertEqual(run.failed, 0)

    def test_failing_task_marked_failed(self):
        task = make_task("t1", "reasoning", "say hello", {"type": "text_contains", "needle": "world"})
        agent = MockAgent(default=AgentResponse(text="hello"))
        run = run_eval(agent, [task])
        self.assertEqual(run.passed, 0)
        self.assertEqual(run.failed, 1)

    def test_agent_exception_recorded_as_failure(self):
        class ExplodingAgent:
            def complete(self, prompt, tools=None):
                raise RuntimeError("boom")

        task = make_task("t1", "reasoning", "x", {"type": "text_contains", "needle": "x"})
        run = run_eval(ExplodingAgent(), [task])
        self.assertEqual(run.failed, 1)
        self.assertIn("boom", run.results[0].error)

    def test_pass_rate_reported(self):
        tasks = [
            make_task("t1", "reasoning", "p", {"type": "text_contains", "needle": "yes"}),
            make_task("t2", "reasoning", "p", {"type": "text_contains", "needle": "yes"}),
            make_task("t3", "reasoning", "p", {"type": "text_contains", "needle": "no"}),
        ]
        agent = MockAgent(default=AgentResponse(text="yes"))
        run = run_eval(agent, tasks)
        self.assertEqual(run.passed, 2)
        self.assertAlmostEqual(run.pass_rate, 2 / 3)

    def test_by_category_aggregation(self):
        tasks = [
            make_task("t1", "reasoning", "p", {"type": "text_contains", "needle": "yes"}),
            make_task("t2", "reasoning", "p", {"type": "text_contains", "needle": "no"}),
            make_task("t3", "format", "p", {"type": "is_valid_json"}),
        ]
        agent = MockAgent(
            script={
                "p": AgentResponse(text="yes"),
            },
            default=AgentResponse(text='{"ok": true}'),
        )
        # Note: all three tasks share prompt 'p', so the scripted response is used.
        # 'yes' passes t1, fails t2; t3 sees the same 'yes' which is not JSON.
        run = run_eval(agent, tasks)
        cats = run.by_category()
        self.assertIn("reasoning", cats)
        self.assertIn("format", cats)


class BundledTasksMockTests(unittest.TestCase):
    def test_all_bundled_tasks_pass_against_built_mock(self):
        from agent_eval.cli import _build_mock_agent

        tasks = load_tasks(REPO_ROOT / "tasks")
        agent = _build_mock_agent(tasks)
        run = run_eval(agent, tasks)
        # The mock builder is meant to produce passing responses for every
        # bundled scorer shape. If this regresses, either the mock or the
        # task definitions are out of sync.
        self.assertEqual(
            run.failed,
            0,
            "\n".join(f"{r.task_id}: {r.detail}" for r in run.results if not r.passed),
        )


if __name__ == "__main__":
    unittest.main()
