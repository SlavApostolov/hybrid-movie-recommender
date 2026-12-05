"""Hybrid recommender: blend a collaborative filtering model with a content model.

Collaborative filtering (SVD, KNN) learns from what *other users* rated, so it
is strong on movies with many ratings and weak on movies with few or none.
The content model looks at what a movie *is* (genres, decade, plot), so it can
score a movie that nobody has rated. The hybrid mixes the two predictions:

    hybrid = (1 - a) * CF prediction + a * content prediction

where `a` is the weight of the content model for that movie:

    a(n) = weight + (1 - weight) * cold_start / (n + cold_start)

with `n` = how many ratings the movie has in the training data.

- `cold_start = 0` (v1, weighted blend): `a` is the same `weight` for every movie.
- `cold_start > 0` (v2, adaptive blend): a movie with no ratings gets `a = 1`
  (content only, CF knows nothing about it); the more ratings a movie has, the
  closer `a` gets to `weight`. `cold_start` is the number of ratings at which
  the extra content weight has dropped to half.

`recommend` scores every movie the user has not rated with the same blend and
returns the best `k`, so a movie that CF has never seen can still be recommended.

Same interface as the other models: `fit` / `predict` / `recommend` / `name`.
"""
import numpy as np
import pandas as pd

from src.content import ContentBased
from src.svd import SVD


def content_weight(n_ratings, weight, cold_start=0.0):
    """Weight `a` of the content model for movies with `n_ratings` train ratings."""
    n_ratings = np.asarray(n_ratings, dtype=float)
    if cold_start == 0:
        return np.full(n_ratings.shape, float(weight))
    return weight + (1 - weight) * cold_start / (n_ratings + cold_start)


def blend(cf_prediction, content_prediction, n_ratings, weight, cold_start=0.0):
    """Mix two predictions with the content weight from `content_weight`."""
    a = content_weight(n_ratings, weight, cold_start)
    return (1 - a) * np.asarray(cf_prediction) + a * np.asarray(content_prediction)


class Hybrid:
    """Blend of a collaborative filtering model (default SVD) and the content model."""
    def __init__(self, cf=None, content=None, weight=0.2, cold_start=0.0):
        self.cf = SVD(n_factors=100, reg=10.0) if cf is None else cf
        self.content = ContentBased() if content is None else content
        self.weight = weight
        self.cold_start = cold_start
        cf_short = self.cf.name.split(" (")[0]  # "SVD (factors=100, ...)" -> "SVD"
        settings = f"w={weight}" + (f", cold_start={cold_start}" if cold_start else "")
        self.name = f"Hybrid {cf_short}+content ({settings})"

    def fit(self, train):
        """Fit both parts on `train` and remember how many ratings each movie has."""
        self.cf.fit(train)
        self.content.fit(train)
        self.n_ratings = train["movieId"].value_counts()
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()
        self.movie_ids = np.asarray(self.content.movie_ids)  # all movies, rated or not
        return self

    def predict(self, df):
        """Blended predicted rating (0.5-5) for each (userId, movieId) row of `df`."""
        n = df["movieId"].map(self.n_ratings).fillna(0).to_numpy()
        return blend(
            self.cf.predict(df), self.content.predict(df), n, self.weight, self.cold_start
        )

    def recommend(self, user_id, k=10):
        """Top-k movieIds by blended predicted rating among the movies the user has not rated."""
        if user_id not in self.seen:
            return []
        seen = self.seen[user_id]
        candidates = np.array([movie for movie in self.movie_ids if movie not in seen])
        if len(candidates) == 0:
            return []
        scores = self.predict(pd.DataFrame({"userId": user_id, "movieId": candidates}))
        best = np.argsort(-scores, kind="stable")[:k]  # stable: ties keep a fixed order
        return candidates[best].tolist()
