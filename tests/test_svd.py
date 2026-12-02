"""Tests for src/svd.py. Run with: python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from src.svd import SVD

# Two groups of taste: users 1-3 love movies 1-2 and dislike 3-4, users 4-6 the opposite.
# The rating of user 1 for movie 2 is left out, so the model has to guess it.
TRAIN = pd.DataFrame(
    [
        (user, movie, 5.0 if (user <= 3) == (movie <= 2) else 1.0)
        for user in range(1, 7)
        for movie in range(1, 5)
        if (user, movie) != (1, 2)
    ],
    columns=["userId", "movieId", "rating"],
)


def model(**settings):
    return SVD(**({"n_factors": 2, "reg": 0.1} | settings)).fit(TRAIN)


def ask(fitted, user, movie):
    return fitted.predict(pd.DataFrame({"userId": [user], "movieId": [movie]}))[0]


class TestSVD(unittest.TestCase):
    def test_learns_taste_groups(self):
        fitted = model()
        self.assertGreater(ask(fitted, 1, 2), 4.0)  # held out: users like them love movie 2
        self.assertLess(ask(fitted, 1, 3), 2.0)

    def test_more_iterations_do_not_fit_worse(self):
        def error(n_iterations):
            predicted = model(n_iterations=n_iterations).predict(TRAIN)
            return np.mean((predicted - TRAIN["rating"]) ** 2)

        self.assertLessEqual(error(10), error(1) + 1e-9)

    def test_strong_regularization_gives_the_global_mean(self):
        self.assertAlmostEqual(ask(model(reg=1e9), 1, 2), TRAIN["rating"].mean(), places=4)

    def test_same_seed_same_result(self):
        np.testing.assert_allclose(model().predict(TRAIN), model().predict(TRAIN))

    def test_fallbacks_for_unknown_ids(self):
        fitted = model()
        self.assertAlmostEqual(ask(fitted, 999, 999), TRAIN["rating"].mean())
        self.assertTrue(0.5 <= ask(fitted, 999, 1) <= 5.0)
        self.assertTrue(0.5 <= ask(fitted, 1, 999) <= 5.0)

    def test_recommend_skips_rated_movies(self):
        fitted = model()
        self.assertEqual(fitted.recommend(1, k=5), [2])  # user 1 has not rated movie 2
        self.assertEqual(fitted.recommend(2, k=5), [])  # user 2 has rated everything
        self.assertEqual(fitted.recommend(999, k=5), [])


if __name__ == "__main__":
    unittest.main()
