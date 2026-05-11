import unittest

from agent_eval.agents import AgentResponse, AnthropicAgent, MockAgent, ToolCall


class MockAgentTests(unittest.TestCase):
    def test_default_response_used_when_no_match(self):
        agent = MockAgent(default=AgentResponse(text="def"))
        r = agent.complete("anything")
        self.assertEqual(r.text, "def")

    def test_exact_match_uses_script(self):
        agent = MockAgent(script={"hi": AgentResponse(text="scripted")}, default=AgentResponse(text="def"))
        r = agent.complete("hi")
        self.assertEqual(r.text, "scripted")

    def test_key_fn_match(self):
        agent = MockAgent(
            script={"task-1": AgentResponse(text="answer")},
            key_fn=lambda prompt: prompt.split(":", 1)[0],
            default=AgentResponse(text="def"),
        )
        r = agent.complete("task-1: solve this")
        self.assertEqual(r.text, "answer")

    def test_calls_recorded(self):
        agent = MockAgent(default=AgentResponse(text="x"))
        agent.complete("p1")
        agent.complete("p2")
        self.assertEqual(len(agent.calls), 2)
        self.assertEqual(agent.calls[0]["prompt"], "p1")


class AnthropicAgentConstructionTests(unittest.TestCase):
    def test_missing_api_key_raises(self):
        with self.assertRaises(ValueError):
            AnthropicAgent(api_key=None)
        with self.assertRaises(ValueError):
            AnthropicAgent(api_key="")

    def test_constructs_with_key(self):
        agent = AnthropicAgent(api_key="sk-ant-anything")
        self.assertEqual(agent.model, "claude-sonnet-4-6")


if __name__ == "__main__":
    unittest.main()
