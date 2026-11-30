from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from iml_project_v3.utils.paths import get_next_experiment_dir


class PathsTests(unittest.TestCase):
    def test_next_experiment_dir_increments(self) -> None:
        with tempfile.TemporaryDirectory() as base:
            (Path(base) / "experiment_results_2").mkdir()
            (Path(base) / "other").mkdir()
            first = get_next_experiment_dir(base)
            self.assertEqual(first.name, "experiment_results_3")
            self.assertEqual(get_next_experiment_dir(base).name, "experiment_results_4")

    def test_first_folder_is_one(self) -> None:
        with tempfile.TemporaryDirectory() as base:
            self.assertEqual(get_next_experiment_dir(Path(base) / "new").name, "experiment_results_1")


if __name__ == "__main__":
    unittest.main()
