"""Content-based recommender: "you liked this kind of movie, here are more of it".

Unlike KNN and SVD, it does not look at other users. It looks at what the movies
*are*, so it also works for a movie that nobody has rated yet.

1. Movie features: each movie becomes a vector built from its genres (and its
   decade), optionally also from the words of its plot (`plot_weight`) and of
   its user tags (`tag_weight`). TF-IDF gives rare words (Film-Noir) more weight
   than common ones (Drama). The vectors have length 1, so the dot product of two movies is
   their cosine similarity: 1 = same features, 0 = nothing in common.
2. User profile: the sum of the vectors of the movies a user rated, each
   weighted by how far the rating is above or below the user's average. Liked
   features count positively, disliked ones negatively.
3. `recommend`: the unrated movies whose vectors are most similar to the profile.
4. `predict`: take the `n_neighbors` movies *the user rated* that are most
   similar to the target movie, and add their similarity-weighted deviation to
   the user's average. `damping` shrinks that deviation when the similarity
   behind it is small.

Limit: without plot text, many movies have exactly the same genres and decade,
so the model cannot tell them apart (ties are kept in movieId order). With
`plot_weight > 0` the TMDB plots cached by `src/fetch_plots.py` are used too.

Same interface as the other models: `fit` / `predict` / `recommend` / `name`.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import load_movies, load_tags
from src.fetch_plots import load_plots

MIN_RATING, MAX_RATING = 0.5, 5.0


NOISE_TAGS = {"in netflix queue"}  # a to-do note of the user, not a description of the movie


def movie_tag_text(tags, train):
    """One text per movie (movieId -> tags joined by spaces), using only what is known at training time.

    A tag may be used if it was written before the end of its author's training
    period (the author's newest training rating). Tags written later could have
    been influenced by, or be a reaction to, the ratings we hold out for testing.
    Tags of users who are not in `train` are dropped, and so are noise tags.
    """
    cutoff = train.groupby("userId")["timestamp"].max()
    tags = tags[tags["userId"].isin(cutoff.index) & ~tags["tag"].isin(NOISE_TAGS)]
    tags = tags[tags["timestamp"] <= tags["userId"].map(cutoff)]
    return tags.groupby("movieId")["tag"].agg(" ".join)


def movie_features(movies, use_year=True, plots=None, plot_weight=0.0, tag_text=None, tag_weight=0.0):
    """One TF-IDF row per movie, in the order of `movies`.

    `movies` needs the columns `genres` (a list) and `year`, as from `load_movies()`.
    With `plot_weight` w > 0, `plots` (movieId -> text) is mixed in, and with
    `tag_weight` t > 0 `tag_text` (movieId -> text, see `movie_tag_text`): the
    similarity of two movies is then about (1 - w - t) genre similarity + w plot
    similarity + t tag similarity.
    """
    if plot_weight < 0 or tag_weight < 0 or plot_weight + tag_weight > 1:
        raise ValueError("plot_weight and tag_weight must be >= 0 and add up to at most 1")
    words = []
    for genres, year in zip(movies["genres"], movies["year"]):
        movie_words = list(genres)
        if use_year and pd.notna(year):
            movie_words.append(f"{int(year) // 10 * 10}s")  # for example "1990s"
        words.append(movie_words)
    # analyzer: the words are already split, use them as they are
    genres = TfidfVectorizer(analyzer=lambda movie_words: movie_words).fit_transform(words).toarray()
    if plot_weight == 0 and tag_weight == 0:
        return genres

    def text_vectors(texts):
        vectorizer = TfidfVectorizer(
            stop_words="english",  # ignore words like "the" and "and"
            min_df=2,  # a word used by one movie cannot connect two movies
            max_features=5000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        try:
            return vectorizer.fit_transform(texts).toarray()
        except ValueError:  # no word is used by two movies: this source adds nothing
            return np.zeros((len(texts), 0), dtype=np.float32)

    # side by side; the square roots make the dot product a weighted sum of the similarities
    blocks = [np.sqrt(1 - plot_weight - tag_weight) * genres.astype(np.float32)]
    if plot_weight > 0:
        blocks.append(np.sqrt(plot_weight) * text_vectors(movies["movieId"].map(plots).fillna("")))
    if tag_weight > 0:
        blocks.append(np.sqrt(tag_weight) * text_vectors(movies["movieId"].map(tag_text).fillna("")))
    features = np.hstack(blocks)
    lengths = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.where(lengths > 0, lengths, 1)  # length 1 again, also without a plot


class ContentBased:
    """Content-based recommender; the method is described in the module docstring."""
    def __init__(self, movies=None, n_neighbors=30, damping=0.5, use_year=True,
                 plot_weight=0.0, plots=None, tag_weight=0.0, tags=None):
        self.movies = movies  # None -> the MovieLens movies table
        self.n_neighbors = n_neighbors
        self.damping = damping
        self.use_year = use_year
        self.plot_weight = plot_weight
        self.plots = plots  # None -> the cached TMDB plots, if plot_weight > 0
        self.tag_weight = tag_weight
        self.tags = tags  # None -> the MovieLens tags, if tag_weight > 0
        features = "genres+year" if use_year else "genres"
        if plot_weight > 0:
            features += f"+plot {plot_weight}"
        if tag_weight > 0:
            features += f"+tags {tag_weight}"
        self.name = f"Content-based ({features}, k={n_neighbors}, damping={damping})"

    def fit(self, train):
        """Build the movie features and one profile per user from `train`."""
        # features cover *all* movies, also those without a single rating in train
        movies = load_movies() if self.movies is None else self.movies
        self.movie_ids = movies["movieId"].to_numpy()
        self._movie_row = {movie: row for row, movie in enumerate(self.movie_ids)}
        plots = self.plots
        if plots is None and self.plot_weight > 0:
            plots = load_plots()
        tag_text = None
        if self.tag_weight > 0:
            tags = load_tags() if self.tags is None else self.tags
            tag_text = movie_tag_text(tags, train)  # only tags known at training time
        self.features = movie_features(
            movies, self.use_year, plots, self.plot_weight, tag_text, self.tag_weight
        )
        self.global_mean = train["rating"].mean()

        self.users = {}
        for user, rated in train.groupby("userId"):
            rows = rated["movieId"].map(self._movie_row).to_numpy()
            mean = rated["rating"].mean()
            deviations = rated["rating"].to_numpy() - mean
            profile = deviations @ self.features[rows]
            length = np.linalg.norm(profile)
            if length > 0:
                profile = profile / length
            self.users[user] = {"rows": rows, "mean": mean,
                                "deviations": deviations, "profile": profile}
        return self

    def predict(self, df):
        """Predicted rating (clipped to 0.5-5) for each (userId, movieId) row of `df`.

        Unknown user -> global mean. Known user, unknown movie -> the user's mean.
        """
        df = df.reset_index(drop=True)
        predictions = np.full(len(df), self.global_mean, dtype=float)
        movie_rows = df["movieId"].map(self._movie_row).to_numpy(dtype=float)  # NaN if unknown

        for user, positions in df.groupby("userId").indices.items():
            if user not in self.users:
                continue
            info = self.users[user]
            predictions[positions] = info["mean"]
            known = positions[~np.isnan(movie_rows[positions])]
            if len(known) == 0:
                continue

            targets = self.features[movie_rows[known].astype(int)]
            similarity = targets @ self.features[info["rows"]].T  # targets x rated movies
            k = min(self.n_neighbors, similarity.shape[1])
            nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
            weights = np.take_along_axis(similarity, nearest, axis=1)
            numerator = np.sum(weights * info["deviations"][nearest], axis=1)
            denominator = weights.sum(axis=1) + self.damping
            predictions[known] += np.divide(
                numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
            )
        return np.clip(predictions, MIN_RATING, MAX_RATING)

    def recommend(self, user_id, k=10):
        """Top-k unrated movieIds most similar to the user's profile."""
        if user_id not in self.users:
            return []
        info = self.users[user_id]
        if not info["profile"].any():  # all ratings equal: no taste to match
            return []
        scores = self.features @ info["profile"]
        scores[info["rows"]] = -np.inf
        best = np.argsort(-scores, kind="stable")[:k]
        best = best[np.isfinite(scores[best])]
        return self.movie_ids[best].tolist()
