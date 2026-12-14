"""SVD-style matrix factorization for collaborative filtering.

Idea: give every user and every movie a short list of numbers ("factors").
A factor might stand for something like "how much action" in a movie and "how
much this user likes action", but nobody names them: the model learns them from
the ratings. The predicted rating is

    global mean + user bias + movie bias + (user factors . movie factors)

- user bias:  does this user rate higher or lower than average?
- movie bias: is this movie rated higher or lower than average?
- dot product: how well does this user's taste match this movie?

Training uses alternating least squares (ALS). Finding users and movies at the
same time is hard, but if the movie numbers are held fixed, the best numbers for
each user have an exact solution (a small linear regression), and the other way
around. So we alternate: solve all users, then all movies, and repeat.

`reg` (regularization) pulls biases and factors toward 0. Without it, a user or
movie with very few ratings gets extreme numbers that only fit those ratings.

This is often called "SVD" in recommender systems (and in the `surprise`
library), although it is not the textbook singular value decomposition: that one
needs a complete matrix, and ours is 98% empty. We only fit the known ratings.

Same interface as the other models: `fit` / `predict` / `recommend` / `name`.
"""
import numpy as np
from threadpoolctl import threadpool_limits

MIN_RATING, MAX_RATING = 0.5, 5.0


class SVD:
    """Matrix factorization with user and movie biases, trained with alternating least squares."""
    def __init__(self, n_factors=50, reg=10.0, n_iterations=15, random_state=42):
        self.n_factors = n_factors
        self.reg = reg
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.name = f"SVD (factors={n_factors}, reg={reg})"

    def fit(self, train):
        """Learn the biases and factors of all users and movies from `train`."""
        self.global_mean = train["rating"].mean()
        self.user_ids, users = np.unique(train["userId"].to_numpy(), return_inverse=True)
        self.movie_ids, movies = np.unique(train["movieId"].to_numpy(), return_inverse=True)
        self._user_row = {user: row for row, user in enumerate(self.user_ids)}
        self._movie_col = {movie: col for col, movie in enumerate(self.movie_ids)}
        residuals = train["rating"].to_numpy(dtype=float) - self.global_mean

        # factors start as small random numbers, biases start at 0
        rng = np.random.default_rng(self.random_state)
        self.user_factors = rng.normal(0, 0.1, (len(self.user_ids), self.n_factors))
        self.movie_factors = rng.normal(0, 0.1, (len(self.movie_ids), self.n_factors))
        self.user_bias = np.zeros(len(self.user_ids))
        self.movie_bias = np.zeros(len(self.movie_ids))

        by_user = self._group(users, len(self.user_ids))
        by_movie = self._group(movies, len(self.movie_ids))

        # We solve thousands of tiny systems. Letting NumPy split each one over several
        # threads costs more than it saves (about 20x slower at 100 factors), so use one.
        with threadpool_limits(limits=1):
            for _ in range(self.n_iterations):
                # solve the users with the movies fixed, then the movies with the users fixed
                self._solve(by_user, movies, residuals, self.movie_bias,
                            self.movie_factors, self.user_bias, self.user_factors)
                self._solve(by_movie, users, residuals, self.user_bias,
                            self.user_factors, self.movie_bias, self.movie_factors)

        self.seen = self._seen(users, movies)
        return self

    @staticmethod
    def _group(ids, n):
        """For each id 0..n-1, the row numbers of its ratings."""
        order = np.argsort(ids, kind="stable")
        return np.split(order, np.cumsum(np.bincount(ids, minlength=n))[:-1])

    def _solve(self, groups, other, residuals, other_bias, other_factors, bias, factors):
        """Update `bias` and `factors` of one side while the other side stays fixed."""
        penalty = self.reg * np.eye(self.n_factors + 1)
        for i, rows in enumerate(groups):
            partners = other[rows]
            # what is left of each rating after removing the partner's bias
            target = residuals[rows] - other_bias[partners]
            # first column is all ones, so the first solved number is the bias
            X = np.column_stack([np.ones(len(rows)), other_factors[partners]])
            solution = np.linalg.solve(X.T @ X + penalty, X.T @ target)
            bias[i], factors[i] = solution[0], solution[1:]

    def _seen(self, users, movies):
        seen = np.zeros((len(self.user_ids), len(self.movie_ids)), dtype=bool)
        seen[users, movies] = True
        return seen

    def predict(self, df):
        """Predicted rating (clipped to 0.5-5) for each (userId, movieId) row of `df`.

        An unknown user or movie contributes no bias and no factors, so the
        prediction falls back to the global mean plus whatever is known.
        """
        user_idx = df["userId"].map(self._user_row).to_numpy(dtype=float)  # NaN if unknown
        movie_idx = df["movieId"].map(self._movie_col).to_numpy(dtype=float)
        user_known, movie_known = ~np.isnan(user_idx), ~np.isnan(movie_idx)
        both = user_known & movie_known

        predictions = np.full(len(df), self.global_mean, dtype=float)
        predictions[user_known] += self.user_bias[user_idx[user_known].astype(int)]
        predictions[movie_known] += self.movie_bias[movie_idx[movie_known].astype(int)]
        predictions[both] += np.sum(
            self.user_factors[user_idx[both].astype(int)]
            * self.movie_factors[movie_idx[both].astype(int)],
            axis=1,
        )
        return np.clip(predictions, MIN_RATING, MAX_RATING)

    def recommend(self, user_id, k=10):
        """Top-k movieIds with the highest predicted rating among unrated movies."""
        if user_id not in self._user_row:
            return []
        row = self._user_row[user_id]
        scores = (
            self.global_mean
            + self.user_bias[row]
            + self.movie_bias
            + self.movie_factors @ self.user_factors[row]
        )
        scores = np.where(self.seen[row], -np.inf, scores)
        best = np.argsort(-scores, kind="stable")[:k]
        best = best[np.isfinite(scores[best])]
        return self.movie_ids[best].tolist()
