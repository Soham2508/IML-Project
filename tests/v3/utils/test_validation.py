from __future__ import annotations

import unittest

import numpy as np

from iml_project_v3.utils.validation import (
    as_feature_matrix,
    check_bool,
    check_choice,
    check_float,
    check_initial_centers,
    check_int,
    check_int_sequence,
    check_random_state,
    distinct_row_indices,
    resolve_seed,
)


class ScalarCheckTests(unittest.TestCase):
    def test_check_int(self) -> None:
        self.assertEqual(check_int("k", np.int64(3), min_value=1), 3)
        self.assertIsInstance(check_int("k", np.int64(3)), int)
        for value, error in [(True, TypeError), (2.0, TypeError), ("2", TypeError), (0, ValueError)]:
            with self.subTest(value=value), self.assertRaises(error):
                check_int("k", value, min_value=1)
        with self.assertRaises(ValueError):
            check_int("k", 11, min_value=1, max_value=10)
        with self.assertRaises(ValueError):
            check_int("k", 11, max_value=10)

    def test_check_float(self) -> None:
        self.assertEqual(check_float("m", 2, greater_than=1.0), 2.0)
        self.assertEqual(check_float("g", 0.0, at_least=0.0), 0.0)
        for value, kwargs, error in [
            (1.0, {"greater_than": 1.0}, ValueError),
            (-0.1, {"at_least": 0.0}, ValueError),
            (float("nan"), {}, ValueError),
            (float("inf"), {}, ValueError),
            (True, {}, TypeError),
            ("1", {}, TypeError),
        ]:
            with self.subTest(value=value), self.assertRaises(error):
                check_float("x", value, **kwargs)

    def test_check_bool_and_choice(self) -> None:
        self.assertIs(check_bool("flag", np.bool_(True)), True)
        with self.assertRaises(TypeError):
            check_bool("flag", 1)
        self.assertEqual(check_choice("metric", "a", ("a", "b")), "a")
        with self.assertRaises(ValueError):
            check_choice("metric", "c", ("a", "b"))
        with self.assertRaises(TypeError):
            check_choice("metric", 1, ("a", "b"))

    def test_seeds(self) -> None:
        self.assertIsNone(check_random_state(None))
        self.assertEqual(check_random_state(5), 5)
        with self.assertRaises(ValueError):
            check_random_state(-1)
        self.assertEqual(resolve_seed(3), 3)
        drawn = resolve_seed(None)
        self.assertTrue(0 <= drawn < 2**32)

    def test_check_int_sequence(self) -> None:
        self.assertEqual(check_int_sequence("ks", range(2, 5), min_value=1), [2, 3, 4])
        with self.assertRaises(TypeError):
            check_int_sequence("ks", "23")
        with self.assertRaises(TypeError):
            check_int_sequence("ks", {2, 3})
        with self.assertRaises(ValueError):
            check_int_sequence("ks", [])
        with self.assertRaises(ValueError):
            check_int_sequence("ks", [0], min_value=1)


class MatrixCheckTests(unittest.TestCase):
    def test_as_feature_matrix_copies_and_converts(self) -> None:
        original = np.array([[1, 2], [3, 4]], dtype=np.int32)
        matrix = as_feature_matrix(original)
        self.assertEqual(matrix.dtype, np.float64)
        self.assertTrue(matrix.flags["C_CONTIGUOUS"])
        matrix[0, 0] = 99
        self.assertEqual(original[0, 0], 1)

    def test_as_feature_matrix_rejects_bad_input(self) -> None:
        for value, error in [
            (None, TypeError),
            (np.array([[1 + 1j]]), TypeError),
            ([["a"]], TypeError),
            ([1.0, 2.0], ValueError),
            (np.zeros((0, 2)), ValueError),
            (np.zeros((2, 0)), ValueError),
            ([[np.nan, 1.0]], ValueError),
        ]:
            with self.subTest(value=value), self.assertRaises(error):
                as_feature_matrix(value)
        with self.assertRaises(ValueError):
            as_feature_matrix(np.zeros((3, 3)), exact_cols=2)
        with self.assertRaises(ValueError):
            as_feature_matrix(np.zeros((3, 1)), min_cols=2)

    def test_check_initial_centers(self) -> None:
        self.assertEqual(check_initial_centers("random", 3, ("random",)), "random")
        centers = check_initial_centers([[0, 0], [1, 1]], 2, ("random",))
        self.assertEqual(centers.shape, (2, 2))
        for init, error in [
            ("kmeans++", ValueError),
            (None, TypeError),
            ([[0.0, 0.0]], ValueError),
            ([0.0, 1.0], ValueError),
            ([[np.nan, 0.0], [0.0, 0.0]], ValueError),
            (np.array([[1j, 0], [0, 0]]), TypeError),
        ]:
            with self.subTest(init=init), self.assertRaises(error):
                check_initial_centers(init, 2, ("random",))

    def test_distinct_row_indices(self) -> None:
        X = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        np.testing.assert_array_equal(distinct_row_indices(X), [0, 1, 3])


if __name__ == "__main__":
    unittest.main()
