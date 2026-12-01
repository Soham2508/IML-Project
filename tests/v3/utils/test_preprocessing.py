from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from iml_project_v3.utils.preprocessing import (
    DatasetSpec,
    encode_frame,
    infer_feature_type,
    prepare_dataset,
)


def _frame() -> tuple[pd.DataFrame, list[str]]:
    frame = pd.DataFrame(
        {
            "age": [20.0, 40.0, np.nan, 60.0],
            "const": [7.0, 7.0, 7.0, 7.0],
            "smoker": ["no", "yes", "no", np.nan],
            "edu": ["1", "3", "2", "3"],
            "color": ["red", "blue", "green", "red"],
            "code": [1.0, 4.0, 4.0, 10.0],
            "class": ["b", "a", "b", "a"],
        }
    )
    types = ["numeric", "numeric", "nominal", "nominal", "nominal", "numeric", "nominal"]
    return frame, types


SPEC = DatasetSpec("synthetic", categorical=("code",), ordinal=("edu",))


class EncodeFrameTests(unittest.TestCase):
    def test_ordinal_encoding(self) -> None:
        frame, types = _frame()
        data = encode_frame(frame, types, SPEC, "ordinal")
        self.assertEqual(
            data.feature_names,
            ["age", "const", "smoker", "edu", "color=blue", "color=green", "color=red",
             "code=1.0", "code=4.0", "code=10.0"],
        )
        # age: median imputation (40) then min-max scaling.
        np.testing.assert_allclose(data.X[:, 0], [0.0, 0.5, 0.5, 1.0])
        np.testing.assert_allclose(data.X[:, 1], 0.0)  # constant column
        np.testing.assert_allclose(data.X[:, 2], [0, 1, 0, 0])  # binary, NaN -> mode "no"
        np.testing.assert_allclose(data.X[:, 3], [0.0, 1.0, 0.5, 1.0])  # ordinal rank
        np.testing.assert_allclose(data.X[:, 4:7], [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_allclose(data.X[:, 7:], [[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertTrue(np.all((data.X >= 0) & (data.X <= 1)))
        self.assertEqual(data.info["n_missing"], 2)
        self.assertEqual(data.info["attribute_roles"]["code"], "one-hot")

    def test_onehot_encoding_expands_ordinal(self) -> None:
        frame, types = _frame()
        data = encode_frame(frame, types, SPEC, "onehot")
        self.assertIn("edu=2", data.feature_names)
        self.assertEqual(data.X.shape[1], 12)

    def test_class_kept_apart(self) -> None:
        frame, types = _frame()
        data = encode_frame(frame, types, SPEC)
        self.assertEqual(data.class_names, ["a", "b"])
        np.testing.assert_array_equal(data.y, [1, 0, 1, 0])
        self.assertNotIn("class", data.attribute_names)
        self.assertFalse(any(name.startswith("class") for name in data.feature_names))

    def test_mixed_view_for_kprototypes(self) -> None:
        frame, types = _frame()
        data = encode_frame(frame, types, SPEC)
        self.assertEqual(data.categorical_indices, [2, 3, 4, 5])
        self.assertEqual(data.X_mixed.shape, (4, 6))
        np.testing.assert_allclose(data.X_mixed[:, 5], [0, 1, 1, 2])  # numeric sort of levels
        np.testing.assert_allclose(data.X_mixed[:, 0], data.X[:, 0])

    def test_invalid_inputs(self) -> None:
        frame, types = _frame()
        with self.assertRaises(ValueError):
            encode_frame(frame, types, SPEC, "binary")
        with self.assertRaises(ValueError):
            encode_frame(frame, types, DatasetSpec("x", categorical=("missing",)))
        with self.assertRaises(ValueError):
            encode_frame(frame, types, DatasetSpec("x", categorical=("code",), numeric=("code",)))
        with self.assertRaises(ValueError):
            encode_frame(frame, types[:3], SPEC)  # one type per attribute (+ class) is required
        with self.assertRaises(ValueError):
            encode_frame(frame, types + ["numeric"], SPEC)
        frame.loc[0, "class"] = np.nan
        with self.assertRaises(ValueError):
            encode_frame(frame, types, SPEC)

    def test_types_without_the_class_are_accepted(self) -> None:
        frame, types = _frame()
        self.assertEqual(encode_frame(frame, types[:-1], SPEC).X.shape, (4, 10))

    def test_attribute_without_observed_values_is_rejected(self) -> None:
        for column, declared in (("age", "numeric"), ("color", "nominal")):
            frame, types = _frame()
            frame[column] = np.nan
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, column):
                encode_frame(frame, types, SPEC)


class TypeInferenceTests(unittest.TestCase):
    def test_infer_feature_type(self) -> None:
        self.assertEqual(infer_feature_type(pd.Series([0.5, 1.25, 3.0]))[0], "numeric")
        self.assertEqual(infer_feature_type(pd.Series([0.0, 1.0, 1.0, np.nan]))[0], "nominal")
        self.assertEqual(infer_feature_type(pd.Series(["a", "b"]))[0], "nominal")
        self.assertEqual(infer_feature_type(pd.Series([np.nan, np.nan]))[0], "numeric")
        codes = pd.Series([1.0, 2.0, 3.0, 4.0] * 25)  # 100 rows, 4 integer levels
        self.assertEqual(infer_feature_type(codes)[0], "nominal")
        self.assertEqual(infer_feature_type(pd.Series([1.0, 2.0, 3.0, 4.0]))[0], "numeric")
        ages = pd.Series(np.arange(20, 80, dtype=float))
        self.assertEqual(infer_feature_type(ages)[0], "numeric")

    def test_declared_numeric_codes_become_categorical(self) -> None:
        frame = pd.DataFrame(
            {
                "measure": np.linspace(0.0, 1.0, 100),
                "flag": [0.0, 1.0] * 50,
                "code": [1.0, 2.0, 3.0, 4.0] * 25,
                "count": [0.0, 1.0, 2.0, 3.0] * 25,
                "class": ["a", "b"] * 50,
            }
        )
        types = ["numeric"] * 4 + ["nominal"]
        data = encode_frame(frame, types, DatasetSpec("x", numeric=("count",)))
        self.assertEqual(data.categorical_indices, [1, 2])
        roles = data.info["attribute_roles"]
        self.assertEqual(roles, {"measure": "numeric", "flag": "binary", "code": "one-hot",
                                 "count": "numeric"})
        self.assertIn("override", data.info["type_inference"]["count"])
        self.assertIn("inferred", data.info["type_inference"]["code"])


class RealDatasetTests(unittest.TestCase):
    def test_project_datasets(self) -> None:
        cmc = prepare_dataset("cmc")
        self.assertEqual(cmc.X.shape, (1473, 12))
        self.assertEqual(len(cmc.categorical_indices), 7)
        self.assertEqual(prepare_dataset("cmc", encoding="onehot").X.shape[1], 21)
        heart = prepare_dataset("heart-statlog")
        self.assertEqual(heart.X.shape[0], 270)
        self.assertEqual(len(heart.categorical_indices), 7)
        self.assertEqual(heart.info["attribute_roles"]["sex"], "binary")
        self.assertEqual(heart.info["attribute_roles"]["chest"], "one-hot")
        self.assertEqual(heart.info["attribute_roles"]["thal"], "one-hot")
        self.assertEqual(heart.info["attribute_roles"]["number_of_major_vessels"], "numeric")
        self.assertEqual(heart.info["attribute_roles"]["oldpeak"], "numeric")
        grid = prepare_dataset("grid")
        self.assertEqual(grid.X.shape, (1888, 2))
        self.assertEqual(grid.categorical_indices, [])
        for data in (cmc, heart, grid):
            self.assertTrue(np.all((data.X >= 0) & (data.X <= 1)))
            self.assertIn(data.name, data.summary())


if __name__ == "__main__":
    unittest.main()
