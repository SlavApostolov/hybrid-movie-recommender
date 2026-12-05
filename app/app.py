"""Streamlit demo: pick a user, see what they liked and what each model recommends.

Run from the repo root:  streamlit run app/app.py

The models are trained on *all* ratings (not a train split), because the demo
recommends movies the user has not seen yet; the scores in docs/results.csv
come from src/evaluation.py, not from here. New models only need to be
added to `MODELS` below.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so that `src` imports

from src.baselines import MovieMean, Popularity  # noqa: E402
from src.content import ContentBased  # noqa: E402
from src.data import load_movies, load_ratings  # noqa: E402
from src.hybrid import Hybrid  # noqa: E402
from src.knn import UserKNN  # noqa: E402
from src.svd import SVD  # noqa: E402

# label shown in the app -> function that builds an untrained model
MODELS = {
    "Hybrid v1: SVD + content, fixed weight": lambda: Hybrid(weight=0.2),
    "Hybrid v2: SVD + content, more content for rarely rated movies":
        lambda: Hybrid(weight=0.1, cold_start=1.0),
    "User KNN (collaborative filtering)": lambda: UserKNN(n_neighbors=50, damping=10.0),
    "SVD (collaborative filtering)": lambda: SVD(n_factors=50, reg=10.0),
    "Content-based (genres and decade)": lambda: ContentBased(n_neighbors=30, damping=0.5),
    "Popularity (baseline)": Popularity,
    "Movie mean, damped (baseline)": lambda: MovieMean(damping=10),
}


@st.cache_data
def load_data():
    """All ratings and the movies table (cached by Streamlit)."""
    return load_ratings(), load_movies().set_index("movieId")


@st.cache_resource
def trained_model(label):
    """The model behind `label`, trained on all ratings (cached by Streamlit)."""
    ratings, _ = load_data()
    return MODELS[label]().fit(ratings)


def movie_table(movie_ids, movies, extra=None):
    """Title, year and genres for `movie_ids`, in the given order."""
    table = movies.reindex(movie_ids)[["title", "year", "genres"]].copy()
    table["genres"] = table["genres"].str.join(", ")
    if extra is not None:
        table = pd.concat([table, extra.reindex(movie_ids)], axis=1)
    return table.reset_index(drop=True).rename(index=lambda i: i + 1)


# fixed widths, so long titles do not push the year and genres off screen
COLUMNS = {
    "title": st.column_config.TextColumn("Title", width="large"),
    "year": st.column_config.NumberColumn("Year", format="%d", width="small"),
    "genres": st.column_config.TextColumn("Genres", width="medium"),
    "rating": st.column_config.NumberColumn("Rating", format="%.1f ★", width="small"),
}


def show_movies(table):
    """Show a movies table with fixed column widths."""
    st.dataframe(table, column_config=COLUMNS, width="stretch")


st.set_page_config(page_title="Hybrid Movie Recommender", layout="wide")
st.title("Hybrid Movie Recommender")
st.caption("MovieLens ml-latest-small · 610 users · 9,742 movies")

ratings, movies = load_data()

with st.sidebar:
    st.header("Settings")
    user_id = st.selectbox("User", sorted(ratings["userId"].unique()))
    model_label = st.selectbox("Model", list(MODELS))
    k = st.slider("Number of recommendations", 5, 30, 10)

history = ratings[ratings["userId"] == user_id].sort_values(
    ["rating", "datetime"], ascending=False
)

left, right = st.columns(2)

with left:
    st.subheader(f"User {user_id}: top rated")
    st.caption(
        f"{len(history)} ratings, average {history['rating'].mean():.2f} stars"
    )
    top_history = history.head(k).set_index("movieId")
    show_movies(movie_table(top_history.index, movies, top_history[["rating"]]))

with right:
    st.subheader("Recommended")
    st.caption(model_label)
    with st.spinner("Training the model..."):
        model = trained_model(model_label)
    recommended = model.recommend(user_id, k)
    if recommended:
        show_movies(movie_table(recommended, movies))
    else:
        st.info("This model has no recommendations for this user.")
