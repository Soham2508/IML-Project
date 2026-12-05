from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from iml_project_v3.experiments import followup
from tests.v3.fixtures import ToyDatasetTestCase


class HelperTests(unittest.TestCase):
    def test_pop_std_is_population_std(self) -> None:
        values = pd.Series([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(followup._pop_std(values), float(np.std(values)))

    def test_eligible_applies_cluster_and_noise_limits(self) -> None:
        k = np.array([1, 2, 15, 16, 3])
        noise = np.array([0.0, 0.3, 0.1, 0.0, 0.31])
        np.testing.assert_array_equal(followup.eligible(k, noise), [False, True, True, False, False])
        np.testing.assert_array_equal(followup.eligible(k, noise, cap=0.4), [False, True, True, False, True])


class FollowupDatasetTests(ToyDatasetTestCase):
    def test_eps_candidates_are_sorted_positive_and_unique(self) -> None:
        eps = followup.eps_candidates(self.dataset.X, 3, "euclidean")
        self.assertTrue(eps)
        self.assertEqual(eps, sorted(set(eps)))
        self.assertTrue(all(e > 0 for e in eps))

    def test_fcm_row_does_not_modify_params(self) -> None:
        params = {"n_clusters": 2, "m": 1.5, "init": "random_centers", "max_iter": 50}
        original = dict(params)
        _, row = followup.fcm_row("toy", self.dataset, params, 0)
        self.assertEqual(params, original)
        self.assertEqual(row["n_effective"], 2)

    def test_stage_runs_on_toy_data(self) -> None:
        saved = (followup.DATASETS, followup.DATA_ROOT, followup.OUT, dict(followup._DATA))
        with tempfile.TemporaryDirectory() as out:
            try:
                followup.DATASETS, followup.DATA_ROOT, followup.OUT = ("toy",), str(self.root), Path(out)
                followup._DATA.clear()
                with contextlib.redirect_stdout(io.StringIO()):
                    followup.stage_distance_contrast()
                table = pd.read_csv(Path(out) / "distance_contrast.csv")
            finally:
                followup.DATASETS, followup.DATA_ROOT, followup.OUT = saved[:3]
                followup._DATA.clear()
                followup._DATA.update(saved[3])
        self.assertEqual(list(table["dataset"]), ["toy"])
        self.assertGreater(table["relative_contrast_median"].iloc[0], 0)


class RunFollowupTests(unittest.TestCase):
    def test_rejects_sweep_missing_a_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cmc" / "clustering").mkdir(parents=True)
            (Path(tmp) / "cmc" / "clustering" / "aggregated_results.csv").write_text("algorithm\n")
            with self.assertRaises(SystemExit) as ctx:
                followup.run_followup(tmp, stages=["distance_contrast"])
            self.assertIn("grid", str(ctx.exception))

    def test_rejects_unknown_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for ds in followup.DATASETS:
                (Path(tmp) / ds / "clustering").mkdir(parents=True)
                (Path(tmp) / ds / "clustering" / "aggregated_results.csv").write_text("algorithm\n")
            with self.assertRaises(SystemExit):
                followup.run_followup(tmp, stages=["nope"])

    def test_load_best_config_and_fallback(self) -> None:
        saved_sweep = followup.SWEEP
        with tempfile.TemporaryDirectory() as tmp:
            try:
                followup.SWEEP = Path(tmp)
                self.assertIsNone(followup._load_best_config("cmc", "kmeans"))
                cdir = Path(tmp) / "cmc" / "clustering"
                cdir.mkdir(parents=True)
                pd.DataFrame([
                    {"algorithm": "kmeans", "config_id": '{"metric": "sqeuclidean", "n_clusters": 4}'}
                ]).to_csv(cdir / "best_configurations.csv", index=False)
                self.assertEqual(
                    followup._load_best_config("cmc", "kmeans"),
                    {"metric": "sqeuclidean", "n_clusters": 4},
                )
                self.assertIsNone(followup._load_best_config("cmc", "dbscan"))
            finally:
                followup.SWEEP = saved_sweep

    def test_birch_rerun_handles_missing_sweep_rows(self) -> None:
        saved = (followup.SWEEP, followup.OUT, followup.DATA_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                followup.SWEEP = Path(tmp)
                followup.OUT = Path(tmp) / "followup"
                followup.DATA_ROOT = "data"
                gdir = Path(tmp) / "grid" / "clustering"
                gdir.mkdir(parents=True)
                pd.DataFrame(
                    columns=[
                        "algorithm",
                        "param_threshold",
                        "param_n_clusters",
                        "param_branching_factor",
                        "ari_mean",
                        "purity_mean",
                        "silhouette_mean",
                    ]
                ).to_csv(gdir / "aggregated_results.csv", index=False)
                with contextlib.redirect_stdout(io.StringIO()):
                    followup.stage_birch_rerun()
                rerun = pd.read_csv(followup.OUT / "birch_threshold005_rerun.csv")
                self.assertEqual(len(rerun), 3)
                self.assertTrue(rerun["ari_main_sweep"].isna().all())
            finally:
                followup.SWEEP, followup.OUT, followup.DATA_ROOT = saved


if __name__ == "__main__":
    unittest.main()
