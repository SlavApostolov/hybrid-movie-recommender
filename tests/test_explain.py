"""Tests for src/explain.py and src/posters.py (no network). Run with: python -m unittest discover tests"""
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import requests

from src.content import ContentBased
from src.explain import because_you_liked, hybrid_parts, movie_stats, neighbour_ratings
from src.hybrid import Hybrid
from src.knn import UserKNN
from src.posters import IMAGE_URL, poster_url

MOVIES = pd.DataFrame(
    {
        "movieId": [10, 20, 30, 40],
        "genres": [["Action", "Sci-Fi"], ["Comedy"], ["Action"], ["Action", "Sci-Fi"]],
        "year": [1990, 1990, 2000, 1990],
    }
)
TRAIN = pd.DataFrame(
    {
        "userId": [1, 1, 1, 2, 2, 2, 3, 3],
        "movieId": [10, 20, 30, 10, 20, 40, 10, 30],
        "rating": [5.0, 2.0, 4.0, 5.0, 1.0, 4.5, 3.0, 3.5],
    }
)


class TestBecauseYouLiked(unittest.TestCase):
    def setUp(self):
        self.content = ContentBased(movies=MOVIES).fit(TRAIN)
        self.history = TRAIN[TRAIN["userId"] == 1]

    def test_most_similar_liked_movie_first(self):
        result = because_you_liked(self.content, self.history, 40)
        # movie 40 has the same genres and decade as 10, so the similarity is 1
        self.assertEqual(result[0][0], 10)
        self.assertAlmostEqual(result[0][1], 1.0)
        # movie 20 (rated 2.0) is not "liked", so it never appears
        self.assertNotIn(20, [movie for movie, _ in result])

    def test_falls_back_to_users_average(self):
        low = pd.DataFrame({"movieId": [10, 20], "rating": [3.0, 1.0]})  # nothing >= 4
        self.assertEqual([m for m, _ in because_you_liked(self.content, low, 40)], [10])

    def test_unknown_movie_or_empty_history(self):
        self.assertEqual(because_you_liked(self.content, self.history, 999), [])
        self.assertEqual(because_you_liked(self.content, self.history.iloc[:0], 40), [])


class TestNeighbourRatings(unittest.TestCase):
    def test_counts_only_neighbours(self):
        knn = UserKNN(n_neighbors=1, damping=0.0).fit(TRAIN)
        neighbour = knn.neighbors[knn._user_row[1]][0]
        stats = neighbour_ratings(knn, TRAIN, 1, [40, 10])
        expected = TRAIN[(TRAIN["userId"] == neighbour) & (TRAIN["movieId"] == 10)]["rating"]
        self.assertEqual(stats.loc[10, "neighbours"], 1)
        self.assertAlmostEqual(stats.loc[10, "average"], expected.iloc[0])
        self.assertEqual(list(stats.index), [40, 10])

    def test_unknown_user(self):
        knn = UserKNN(n_neighbors=1).fit(TRAIN)
        self.assertEqual(len(neighbour_ratings(knn, TRAIN, 99, [10])), 1)


class TestHybridParts(unittest.TestCase):
    def test_parts_add_up_to_the_prediction(self):
        hybrid = Hybrid(content=ContentBased(movies=MOVIES), weight=0.2, cold_start=1.0).fit(TRAIN)
        parts = hybrid_parts(hybrid, 1, [40, 10])
        rows = pd.DataFrame({"userId": 1, "movieId": [40, 10]})
        np.testing.assert_allclose(parts["prediction"], hybrid.predict(rows))
        self.assertEqual(parts.loc[10, "ratings"], 3)
        # a(3) = 0.2 + 0.8 * 1 / 4
        self.assertAlmostEqual(parts.loc[10, "weight"], 0.4)


class TestMovieStats(unittest.TestCase):
    def test_count_and_average(self):
        stats = movie_stats(TRAIN, [10, 99])
        self.assertEqual(stats.loc[10, "count"], 3)
        self.assertAlmostEqual(stats.loc[10, "average"], 13 / 3)
        self.assertEqual(stats.loc[99, "count"], 0)
        self.assertTrue(np.isnan(stats.loc[99, "average"]))


def session(status=200, body=None, error=None):
    response = mock.Mock(status_code=status)
    response.json.return_value = body or {}
    get = mock.Mock(side_effect=error) if error else mock.Mock(return_value=response)
    return mock.Mock(get=get)


class TestPosterUrl(unittest.TestCase):
    def test_builds_image_url(self):
        url = poster_url(862, {"params": {}}, session(body={"poster_path": "/abc.jpg"}))
        self.assertEqual(url, IMAGE_URL.format("/abc.jpg"))

    def test_none_without_poster_error_or_network(self):
        self.assertIsNone(poster_url(1, {}, session(body={"poster_path": None})))
        self.assertIsNone(poster_url(1, {}, session(status=404)))
        self.assertIsNone(poster_url(1, {}, session(error=requests.ConnectionError())))


if __name__ == "__main__":
    unittest.main()
