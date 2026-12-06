from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from iml_project_v3.utils.arff_reader import load_full_dataset, resolve_dataset_dir
from tests.v3.fixtures import arff_text, toy_rows, write_toy_dataset, write_toy_folds


class RealDatasetTests(unittest.TestCase):
    def test_full_datasets_rebuilt_from_test_folds(self) -> None:
        for name, rows, n_attributes in (("cmc", 1473, 10), ("grid", 1888, 3), ("heart-statlog", 270, 14)):
            frame, names, types, info = load_full_dataset(name, "data")
            self.assertEqual(frame.shape, (rows, n_attributes))
            self.assertEqual(names[-1], "class")
            self.assertEqual(len(types), n_attributes)
            self.assertEqual(info["source"], "union of 10 test folds")
            self.assertTrue(all(".test.arff" in f for f in info["files"]))

    def test_aliases(self) -> None:
        self.assertEqual(resolve_dataset_dir("tao-grid", "data")[1], "grid")
        self.assertEqual(resolve_dataset_dir("heart_statlog", "data")[1], "heart-statlog")
        self.assertEqual(resolve_dataset_dir("heart", "data")[1], "heart-statlog")


class SyntheticDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_single_file_is_preferred(self) -> None:
        write_toy_dataset(self.root)
        write_toy_folds(self.root, name="toy")
        frame, _, types, info = load_full_dataset("toy", self.root)
        self.assertEqual(info["source"], "single file")
        self.assertEqual(len(frame), 60)
        self.assertEqual(types, ["numeric", "numeric", "nominal", "nominal"])

    def test_union_of_test_folds_ignores_train_files(self) -> None:
        rows = write_toy_folds(self.root, n_folds=3)
        frame, _, _, info = load_full_dataset("toyfolds", self.root)
        self.assertEqual(len(frame), len(rows))
        self.assertEqual(len(info["files"]), 3)
        self.assertEqual(sorted(map(tuple, frame.astype(str).values.tolist())),
                         sorted(tuple(str(v) for v in r) for r in rows))

    def test_non_contiguous_folds_raise(self) -> None:
        write_toy_folds(self.root, n_folds=3)
        (self.root / "toyfolds" / "toyfolds.fold.000001.test.arff").unlink()
        with self.assertRaises(ValueError):
            load_full_dataset("toyfolds", self.root)

    def test_missing_nominal_value_becomes_nan(self) -> None:
        rows = toy_rows(2)
        rows[0] = (rows[0][0], rows[0][1], "?", rows[0][3])
        (self.root / "miss").mkdir()
        (self.root / "miss" / "miss.arff").write_text(arff_text(rows, "miss"))
        frame, _, _, _ = load_full_dataset("miss", self.root)
        self.assertTrue(frame["color"].isna().iloc[0])

    def test_missing_dataset_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_full_dataset("nope", self.root)
        (self.root / "empty").mkdir()
        with self.assertRaises(FileNotFoundError):
            load_full_dataset("empty", self.root)

    def test_single_differently_named_arff_fallback(self) -> None:
        rows = toy_rows(12)
        (self.root / "grid").mkdir()
        (self.root / "grid" / "TAO-Grid.arff").write_text(arff_text(rows, "TAO-Grid"))
        frame, _, _, info = load_full_dataset("grid", self.root)
        self.assertEqual(info["source"], "single file")
        self.assertEqual(len(frame), len(rows))


if __name__ == "__main__":
    unittest.main()
