"""Tests for src/hybrid.py. Run with: python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from src.content import ContentBased
from src.hybrid import Hybrid, blend, content_weight
from src.svd import SVD

TRAIN = pd.DataFrame(
    {
        "userId": [1, 1, 1, 2, 2, 3],
        "movieId": [10, 20, 30, 10, 20, 10],
        "rating": [5.0, 3.0, 4.0, 4.0, 2.0, 3.0],
    }
)  # movie 10: 3 ratings, 20: 2, 30: 1, 40: none


class Constant:
    """A stand-in model: predicts a fixed rating per movie."""

    def __init__(self, ratings, name="Const (x)"):
        self.ratings = ratings
        self.name = name
        self.movie_ids = np.array(sorted(ratings))

    def fit(self, train):
        return self

    def predict(self, df):
        return df["movieId"].map(self.ratings).to_numpy(dtype=float)


CF = {10: 4.0, 20: 2.0, 30: 3.0, 40: 3.0}
CONTENT = {10: 2.0, 20: 4.0, 30: 3.0, 40: 5.0}


class TestContentWeight(unittest.TestCase):
    def test_v1_constant_weight(self):
        np.testing.assert_allclose(content_weight([0, 5, 100], 0.3), [0.3, 0.3, 0.3])

    def test_v2_content_only_for_unrated_movies(self):
        a = content_weight([0, 5, 1_000_000], 0.2, cold_start=5)
        self.assertAlmostEqual(a[0], 1.0)  # no ratings -> content only
        self.assertAlmostEqual(a[1], 0.2 + 0.8 * 0.5)  # n = cold_start -> halfway
        self.assertAlmostEqual(a[2], 0.2, places=4)  # many ratings -> weight

    def test_blend_endpoints(self):
        np.testing.assert_allclose(blend([4.0], [2.0], [9], 0.0), [4.0])
        np.testing.assert_allclose(blend([4.0], [2.0], [9], 1.0), [2.0])
        np.testing.assert_allclose(blend([4.0], [2.0], [9], 0.25), [3.5])


class TestHybrid(unittest.TestCase):
    def model(self, weight=0.5, cold_start=0.0):
        return Hybrid(Constant(CF), Constant(CONTENT), weight, cold_start).fit(TRAIN)

    def test_predict_blends(self):
        test = pd.DataFrame({"userId": [1, 1], "movieId": [10, 40]})
        np.testing.assert_allclose(self.model(0.5).predict(test), [3.0, 4.0])

    def test_adaptive_uses_content_for_unrated_movie(self):
        test = pd.DataFrame({"userId": [1], "movieId": [40]})
        self.assertAlmostEqual(self.model(0.0, cold_start=2).predict(test)[0], 5.0)

    def test_recommend_skips_seen_and_ranks_by_blend(self):
        # user 2 has seen 10 and 20; blends at w=0.5: 30 -> 3.0, 40 -> 4.0
        self.assertEqual(self.model(0.5).recommend(2, k=5), [40, 30])
        # CF only: 30 and 40 tie at 3.0, the stable sort keeps movieId order
        self.assertEqual(self.model(0.0).recommend(2, k=1), [30])

    def test_unknown_user_gets_nothing(self):
        self.assertEqual(self.model().recommend(999), [])

    def test_name(self):
        self.assertEqual(self.model(0.2).name, "Hybrid Const+content (w=0.2)")
        self.assertIn("cold_start=5", self.model(0.2, 5).name)


class TestHybridWithRealModels(unittest.TestCase):
    def test_runs_end_to_end(self):
        movies = pd.DataFrame(
            {
                "movieId": [10, 20, 30, 40],
                "genres": [["Action"], ["Drama"], ["Action", "Drama"], ["Action"]],
                "year": pd.array([1990, 2000, 1995, 1991], dtype="Int64"),
            }
        )
        model = Hybrid(SVD(n_factors=2, n_iterations=3), ContentBased(movies, n_neighbors=2),
                       weight=0.3, cold_start=1).fit(TRAIN)
        prediction = model.predict(pd.DataFrame({"userId": [3, 3], "movieId": [20, 40]}))
        self.assertTrue(np.all((prediction >= 0.5) & (prediction <= 5.0)))
        self.assertEqual(set(model.recommend(3, k=10)), {20, 30, 40})


if __name__ == "__main__":
    unittest.main()
