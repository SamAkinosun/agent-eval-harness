"""agent-eval-harness: a small benchmark runner for LLM-based agents."""

__version__ = "0.1.0"

from .tasks import Task, TaskScorer, load_tasks, load_task_file
from .agents import Agent, AgentResponse, MockAgent, AnthropicAgent
from .runner import RunResult, run_eval
from .scoring import score_response

__all__ = [
    "__version__",
    "Task",
    "TaskScorer",
    "load_tasks",
    "load_task_file",
    "Agent",
    "AgentResponse",
    "MockAgent",
    "AnthropicAgent",
    "RunResult",
    "run_eval",
    "score_response",
]
