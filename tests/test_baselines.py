"""Tests for src/baselines.py. Run with: python -m unittest discover tests"""
import unittest

import pandas as pd

from src.baselines import BiasBaseline, GlobalMean, MovieMean, Popularity

TRAIN = pd.DataFrame(
    {
        "userId": [1, 1, 2, 2, 3, 3],
        "movieId": [10, 20, 10, 30, 10, 40],
        "rating": [4.0, 2.0, 5.0, 5.0, 3.0, 5.0],
    }
)  # global mean = 24 / 6 = 4.0


class TestGlobalMean(unittest.TestCase):
    def test_predicts_global_mean(self):
        model = GlobalMean().fit(TRAIN)
        self.assertEqual(list(model.predict(TRAIN.head(2))), [4.0, 4.0])
        self.assertEqual(model.recommend(1), [])


class TestMovieMean(unittest.TestCase):
    def test_predicts_movie_mean_and_falls_back(self):
        model = MovieMean().fit(TRAIN)
        test = pd.DataFrame({"userId": [1, 1], "movieId": [10, 999]})
        # movie 10: (4 + 5 + 3) / 3 = 4.0; movie 999 is unknown -> global mean
        self.assertEqual(list(model.predict(test)), [4.0, 4.0])

    def test_damping_pulls_toward_global_mean(self):
        # movie 30 has one 5.0 rating: (5 + 2 * 4.0) / (1 + 2) = 13 / 3
        model = MovieMean(damping=2).fit(TRAIN)
        test = pd.DataFrame({"userId": [1], "movieId": [30]})
        self.assertAlmostEqual(model.predict(test)[0], 13 / 3)

    def test_recommend_skips_seen_movies(self):
        model = MovieMean().fit(TRAIN)
        # ranking: 30 and 40 (5.0), 10 (4.0), 20 (2.0); user 2 has seen 10 and 30
        self.assertEqual(model.recommend(2, k=5), [40, 20])


class TestPopularity(unittest.TestCase):
    def test_recommends_most_rated_unseen(self):
        model = Popularity().fit(TRAIN)
        self.assertEqual(model.recommend(1, k=1)[0] in {30, 40}, True)
        self.assertNotIn(10, model.recommend(1, k=3))  # most popular, but seen

    def test_unknown_user_gets_most_popular(self):
        self.assertEqual(Popularity().fit(TRAIN).recommend(999, k=1), [10])


class TestBiasBaseline(unittest.TestCase):
    def test_no_regularization_fits_biases_exactly(self):
        # user 1 rates +1 above user 2 on both movies, movie 1 is rated +2 above movie 2
        train = pd.DataFrame({"userId": [1, 1, 2, 2], "movieId": [1, 2, 1, 2],
                              "rating": [5.0, 3.0, 4.0, 2.0]})
        model = BiasBaseline(reg=1e-9).fit(train)
        self.assertAlmostEqual(model.predict(train.head(1))[0], 5.0, places=4)
        self.assertAlmostEqual(model.user_bias[0] - model.user_bias[1], 1.0, places=4)
        self.assertAlmostEqual(model.movie_bias[0] - model.movie_bias[1], 2.0, places=4)

    def test_strong_regularization_gives_global_mean(self):
        model = BiasBaseline(reg=1e9).fit(TRAIN)
        self.assertAlmostEqual(model.predict(TRAIN.head(1))[0], 4.0, places=4)

    def test_has_no_factors_and_a_name(self):
        model = BiasBaseline().fit(TRAIN)
        self.assertEqual(model.user_factors.shape[1], 0)
        self.assertEqual(model.name, "User + movie bias (reg=3.0)")
        self.assertNotIn(10, model.recommend(1, k=3))  # skips rated movies


if __name__ == "__main__":
    unittest.main()
