"""Tests for src/content.py. Run with: python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from src.content import ContentBased, movie_features

MOVIES = pd.DataFrame(
    {
        "movieId": [1, 2, 3, 4, 5],
        "genres": [["Action"], ["Romance"], ["Action"], ["Romance"], []],
        "year": pd.array([1995, 1995, 1995, 1995, None], dtype="Int64"),
    }
)
# user 1 loves the action movie and dislikes the romance; movies 3 and 4 have no ratings
TRAIN = pd.DataFrame({"userId": [1, 1], "movieId": [1, 2], "rating": [5.0, 1.0]})


def model(**settings):
    return ContentBased(movies=MOVIES, **({"use_year": False, "damping": 0} | settings)).fit(TRAIN)


def ask(fitted, user, movie):
    return fitted.predict(pd.DataFrame({"userId": [user], "movieId": [movie]}))[0]


class TestFeatures(unittest.TestCase):
    def test_same_genres_are_identical_and_different_genres_unrelated(self):
        features = movie_features(MOVIES, use_year=False)
        self.assertAlmostEqual(features[0] @ features[2], 1.0)
        self.assertAlmostEqual(features[0] @ features[1], 0.0)
        self.assertEqual(features[4].sum(), 0.0)  # no genres: empty vector

    def test_year_adds_something_in_common(self):
        features = movie_features(MOVIES, use_year=True)
        self.assertGreater(features[0] @ features[1], 0.0)  # both from the 1990s


class TestPlotFeatures(unittest.TestCase):
    plots = pd.Series({1: "a heist in space", 3: "a wedding in paris",
                       2: "a heist in space", 4: "a wedding in paris"})

    def test_plot_separates_movies_with_the_same_genres(self):
        features = movie_features(MOVIES, use_year=False, plots=self.plots, plot_weight=0.5)
        # movies 1 and 3 share the genre but not the plot; 1 and 2 share only the plot
        self.assertAlmostEqual(float(features[0] @ features[2]), 0.5, places=5)
        self.assertAlmostEqual(float(features[0] @ features[1]), 0.5, places=5)

    def test_rows_have_length_one_even_without_a_plot(self):
        only_one = self.plots.drop(3)
        features = movie_features(MOVIES, use_year=False, plots=only_one, plot_weight=0.5)
        np.testing.assert_allclose(np.linalg.norm(features[:4], axis=1), 1.0, rtol=1e-5)
        self.assertEqual(features[4].sum(), 0.0)  # neither genres nor plot

    def test_model_uses_the_plots(self):
        fitted = ContentBased(movies=MOVIES, plots=self.plots, plot_weight=0.5).fit(TRAIN)
        self.assertEqual(len(fitted.recommend(1, k=5)), 3)
        self.assertIn("plot 0.5", fitted.name)


class TestContentBased(unittest.TestCase):
    def test_predicts_unrated_movies_from_similar_ones(self):
        fitted = model()  # user mean is 3, deviations +2 (action) and -2 (romance)
        self.assertAlmostEqual(ask(fitted, 1, 3), 5.0)
        self.assertAlmostEqual(ask(fitted, 1, 4), 1.0)

    def test_damping_shrinks_toward_user_mean(self):
        # similarity weight 1, damping 1 -> half of the +2 deviation
        self.assertAlmostEqual(ask(model(damping=1), 1, 3), 4.0)

    def test_fallbacks(self):
        fitted = model()
        self.assertAlmostEqual(ask(fitted, 1, 5), 3.0)  # no features -> user mean
        self.assertAlmostEqual(ask(fitted, 1, 999), 3.0)  # unknown movie -> user mean
        self.assertAlmostEqual(ask(fitted, 999, 1), 3.0)  # unknown user -> global mean

    def test_recommends_liked_kind_first_and_skips_rated(self):
        recommended = model().recommend(1, k=5)
        self.assertEqual(recommended[0], 3)  # the unrated action movie, never rated by anyone
        self.assertEqual(recommended[-1], 4)  # the unrated romance comes last
        self.assertFalse({1, 2} & set(recommended))

    def test_no_recommendations_without_signal(self):
        flat = pd.DataFrame({"userId": [7, 7], "movieId": [1, 2], "rating": [3.0, 3.0]})
        fitted = ContentBased(movies=MOVIES).fit(flat)
        self.assertEqual(fitted.recommend(7), [])
        self.assertEqual(fitted.recommend(999), [])

    def test_prediction_order_follows_the_input_rows(self):
        rows = pd.DataFrame({"userId": [999, 1, 1], "movieId": [1, 4, 3]}, index=[7, 3, 5])
        np.testing.assert_allclose(model().predict(rows), [3.0, 1.0, 5.0])


if __name__ == "__main__":
    unittest.main()
