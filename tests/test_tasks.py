import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_eval.tasks import VALID_CATEGORIES, VALID_SCORERS, load_task_file, load_tasks

REPO_ROOT = Path(__file__).resolve().parent.parent


class LoaderValidationTests(unittest.TestCase):
    def test_loads_bundled_tasks(self):
        tasks = load_tasks(REPO_ROOT / "tasks")
        self.assertGreaterEqual(len(tasks), 10)
        for t in tasks:
            self.assertIn(t.category, VALID_CATEGORIES)
            self.assertIn(t.scorer.type, VALID_SCORERS)

    def test_unique_ids(self):
        tasks = load_tasks(REPO_ROOT / "tasks")
        ids = [t.id for t in tasks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_missing_field_raises(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "x.json"
            f.write_text(json.dumps({"id": "x", "category": "reasoning", "prompt": "x"}))
            with self.assertRaises(ValueError) as ctx:
                load_task_file(f)
            self.assertIn("scorer", str(ctx.exception))

    def test_invalid_category_raises(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "x.json"
            f.write_text(
                json.dumps(
                    {
                        "id": "x",
                        "category": "wat",
                        "prompt": "p",
                        "scorer": {"type": "text_contains", "needle": "x"},
                    }
                )
            )
            with self.assertRaises(ValueError):
                load_task_file(f)

    def test_invalid_scorer_type_raises(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "x.json"
            f.write_text(
                json.dumps(
                    {
                        "id": "x",
                        "category": "reasoning",
                        "prompt": "p",
                        "scorer": {"type": "bogus"},
                    }
                )
            )
            with self.assertRaises(ValueError):
                load_task_file(f)

    def test_duplicate_id_in_directory_raises(self):
        with TemporaryDirectory() as d:
            for fname in ("a.json", "b.json"):
                Path(d, fname).write_text(
                    json.dumps(
                        {
                            "id": "same",
                            "category": "reasoning",
                            "prompt": "p",
                            "scorer": {"type": "text_contains", "needle": "x"},
                        }
                    )
                )
            with self.assertRaises(ValueError):
                load_tasks(d)


if __name__ == "__main__":
    unittest.main()
