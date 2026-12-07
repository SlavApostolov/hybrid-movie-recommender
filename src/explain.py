"""Explanations for the demo app: *why* a movie was recommended.

Each function answers one part of the question for a list of recommended movies:

- `because_you_liked`: which of the user's well-rated movies are most similar in
  content (genres and decade) to the recommended one;
- `neighbour_ratings`: how the user's nearest neighbours (User KNN) rated it;
- `hybrid_parts`: the CF prediction, the content prediction and the content
  weight the hybrid used for it;
- `movie_stats`: how many users rated it and their average.

The functions only read fitted models; they do not change them.
"""
import numpy as np
import pandas as pd

from src.hybrid import content_weight


def because_you_liked(content, history, movie_id, n=2, min_rating=4.0):
    """Up to `n` (movieId, similarity) pairs: the user's liked movies closest to `movie_id`.

    `content` is a fitted `ContentBased` model, `history` the user's ratings
    (columns `movieId`, `rating`). "Liked" means rated at least `min_rating`, or,
    for a user who never gives that much, at least their own average. Only
    movies with a positive similarity are returned, most similar first.
    """
    row = content._movie_row.get(movie_id)
    if row is None or history.empty:
        return []
    liked = history[history["rating"] >= min_rating]
    if liked.empty:
        liked = history[history["rating"] >= history["rating"].mean()]
    liked = liked[liked["movieId"].isin(content._movie_row)]
    if liked.empty:
        return []
    rows = liked["movieId"].map(content._movie_row).to_numpy()
    similarity = content.features[rows] @ content.features[row]
    order = np.argsort(-similarity, kind="stable")[:n]
    ids = liked["movieId"].to_numpy()
    return [(int(ids[i]), float(similarity[i])) for i in order if similarity[i] > 0]


def neighbour_ratings(knn, ratings, user_id, movie_ids):
    """For each movie: how many of the user's neighbours rated it, and their average rating.

    `knn` is a fitted `UserKNN`, `ratings` the data it was fitted on. Returns a
    DataFrame indexed by movieId with the columns `neighbours` and `average`
    (NaN where no neighbour rated the movie).
    """
    if user_id not in knn._user_row:
        return pd.DataFrame(index=pd.Index(movie_ids, name="movieId"), columns=["neighbours", "average"])
    neighbours = knn.neighbors[knn._user_row[user_id]]
    rows = ratings[ratings["userId"].isin(neighbours) & ratings["movieId"].isin(movie_ids)]
    stats = rows.groupby("movieId")["rating"].agg(neighbours="count", average="mean")
    stats = stats.reindex(movie_ids)
    stats["neighbours"] = stats["neighbours"].fillna(0).astype(int)
    return stats


def hybrid_parts(hybrid, user_id, movie_ids):
    """The parts of the hybrid prediction for one user and some movies.

    Returns a DataFrame indexed by movieId with the columns `cf`, `content`
    (the two predictions), `ratings` (training ratings of the movie), `weight`
    (the content weight `a`) and `prediction` = (1 - a) * cf + a * content.
    """
    rows = pd.DataFrame({"userId": user_id, "movieId": list(movie_ids)})
    n = rows["movieId"].map(hybrid.n_ratings).fillna(0).to_numpy()
    cf = hybrid.cf.predict(rows)
    content = hybrid.content.predict(rows)
    weight = content_weight(n, hybrid.weight, hybrid.cold_start)
    return pd.DataFrame(
        {"cf": cf, "content": content, "ratings": n.astype(int), "weight": weight,
         "prediction": (1 - weight) * cf + weight * content},
        index=pd.Index(list(movie_ids), name="movieId"),
    )


def movie_stats(ratings, movie_ids):
    """Number of ratings and average rating of each movie (0 and NaN if never rated)."""
    stats = ratings[ratings["movieId"].isin(movie_ids)].groupby("movieId")["rating"].agg(
        count="count", average="mean"
    )
    stats = stats.reindex(movie_ids)
    stats["count"] = stats["count"].fillna(0).astype(int)
    return stats
