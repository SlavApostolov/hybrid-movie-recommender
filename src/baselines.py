"""Baseline recommenders: the simplest models every real model must beat.

All models share one interface, so the evaluation code can treat them alike:

    model = SomeBaseline().fit(train)
    model.predict(test)           # predicted rating for each test row
    model.recommend(user_id, k)   # top-k movieIds the user has not rated yet

- `GlobalMean`: predicts the average rating of all movies for everything.
  It cannot rank movies (all scores are equal), so it only gets RMSE/MAE.
- `MovieMean`: predicts each movie's average rating. With `damping > 0`, movies
  with few ratings are pulled toward the global mean (a Bayesian average), so a
  movie with a single 5.0 rating does not top the list.
- `Popularity`: recommends the most-rated movies. It does not predict ratings,
  so it only gets ranking metrics.
- `BiasBaseline`: global mean + user bias + movie bias, learned together with
  regularization. It is SVD without any latent factors, so it shows how much of
  SVD's accuracy comes from the factors and how much from the biases alone.
"""
import numpy as np

from src.svd import SVD


class Baseline:
    """Shared logic: remember what each user has seen and rank unseen movies."""

    def fit(self, train):
        """Learn the global mean, what each user has seen and the movie ranking from `train`."""
        self.global_mean = train["rating"].mean()
        self.seen = train.groupby("userId")["movieId"].apply(set).to_dict()
        self.ranking = self._rank_movies(train)
        return self

    def _rank_movies(self, train):
        """Return all movieIds ordered best first. Overridden by subclasses."""
        return []

    def predict(self, df):
        """Predicted rating for each (userId, movieId) row of `df`."""
        raise NotImplementedError

    def recommend(self, user_id, k=10):
        """Top-k movies from the global ranking that the user has not rated."""
        seen = self.seen.get(user_id, set())
        top = []
        for movie in self.ranking:
            if movie not in seen:
                top.append(movie)
                if len(top) == k:
                    break
        return top


class GlobalMean(Baseline):
    """Predicts the global mean rating for everything; it cannot rank movies."""
    name = "Global mean"

    def predict(self, df):
        """The global mean for every row of `df`."""
        return np.full(len(df), self.global_mean)

    def recommend(self, user_id, k=10):
        """No recommendations: every movie has the same score."""
        return []  # every movie has the same score, so there is no ranking


class MovieMean(Baseline):
    """Predicts each movie's (optionally damped) average rating and ranks movies by it."""
    def __init__(self, damping=0):
        self.damping = damping
        self.name = "Movie mean" if damping == 0 else f"Movie mean (damping={damping})"

    def fit(self, train):
        """Compute the (damped) average rating of every movie, then the shared state."""
        stats = train.groupby("movieId")["rating"].agg(["sum", "count"])
        global_mean = train["rating"].mean()
        # (sum + damping * global_mean) / (count + damping)
        self.movie_means = (stats["sum"] + self.damping * global_mean) / (
            stats["count"] + self.damping
        )
        return super().fit(train)

    def _rank_movies(self, train):
        # stable sort after sorting by movieId: movies with the same average keep a fixed order
        return self.movie_means.sort_index().sort_values(ascending=False, kind="stable").index.tolist()

    def predict(self, df):
        """The movie's average for each row of `df`; the global mean for unknown movies."""
        # movies never seen in train fall back to the global mean
        return df["movieId"].map(self.movie_means).fillna(self.global_mean).to_numpy()


class Popularity(Baseline):
    """Recommends the most-rated movies; it does not predict ratings."""
    name = "Popularity"

    def _rank_movies(self, train):
        counts = train["movieId"].value_counts().sort_index()
        # stable sort: movies with the same number of ratings stay in movieId order
        return counts.sort_values(ascending=False, kind="stable").index.tolist()

    def predict(self, df):
        """NaN for every row: popularity ranks movies but does not predict ratings."""
        return np.full(len(df), np.nan)  # popularity ranks, it does not predict ratings


class BiasBaseline(SVD):
    """Predicts global mean + user bias + movie bias (an SVD with zero factors).

    `reg=3` had the lowest validation RMSE (0.8796) among 0.5, 1, 2, 3 and 5.
    """

    def __init__(self, reg=3.0):
        super().__init__(n_factors=0, reg=reg)
        self.name = f"User + movie bias (reg={reg})"
