"""Streamlit demo: pick a user, see their history and what each model recommends, and why.

Run from the repo root:  streamlit run app/app.py

The models are trained on *all* ratings (not a train split), because the demo
recommends movies the user has not seen yet; the scores in docs/results.csv
come from src/evaluation.py, not from here. New models only need to be
added to `MODELS` below.

Posters come from TMDB and need TMDB_API_KEY in `.env` (see `.env.example`).
Without a key the app works the same, only without posters.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so that `src` imports

from src.baselines import MovieMean, Popularity  # noqa: E402
from src.content import ContentBased  # noqa: E402
from src.data import load_movies, load_ratings  # noqa: E402
from src.explain import because_you_liked, hybrid_parts, movie_stats, neighbour_ratings  # noqa: E402
from src.hybrid import Hybrid  # noqa: E402
from src.knn import UserKNN  # noqa: E402
from src.posters import poster_url, tmdb_auth, tmdb_ids  # noqa: E402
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
CONTENT_LABEL = "Content-based (genres and decade)"
CARDS_PER_ROW = 5


@st.cache_data
def load_data():
    """All ratings and the movies table (cached by Streamlit)."""
    return load_ratings(), load_movies().set_index("movieId")


@st.cache_resource
def trained_model(label):
    """The model behind `label`, trained on all ratings (cached by Streamlit)."""
    ratings, _ = load_data()
    return MODELS[label]().fit(ratings)


@st.cache_resource
def poster_source():
    """(TMDB request arguments, movieId -> TMDB id), or (None, None) without a key."""
    auth = tmdb_auth()
    return (auth, tmdb_ids()) if auth else (None, None)


@st.cache_data(persist="disk", show_spinner=False)
def poster(tmdb_id):
    """Poster URL of one movie (cached on disk, so each poster is looked up once)."""
    auth, _ = poster_source()
    return poster_url(tmdb_id, auth)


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
    "datetime": st.column_config.DateColumn("Rated on", width="small"),
}


def show_movies(table):
    """Show a movies table with fixed column widths."""
    st.dataframe(table, column_config=COLUMNS, width="stretch")


def title_of(movie_id, movies):
    """'Title (year)' of a movie."""
    row = movies.loc[movie_id]
    return row["title"] if pd.isna(row["year"]) else f"{row['title']} ({int(row['year'])})"


def reasons(movie_id, model, content, history, ratings, movies, parts, neighbours, stats):
    """Short Markdown lines that explain why `movie_id` was recommended."""
    lines = []
    if parts is not None:
        p = parts.loc[movie_id]
        n_ratings = int(p["ratings"])
        if n_ratings == 0:
            lines.append(f"Nobody has rated it yet, so the hybrid uses only the content model "
                         f"(genres and decade): **{p['prediction']:.1f} ★**.")
        else:
            lines.append(f"SVD predicts **{p['cf']:.1f} ★**, the content model **{p['content']:.1f} ★**. "
                         f"With {n_ratings} rating{'s' if n_ratings != 1 else ''}, content counts "
                         f"for {p['weight']:.0%}: blended **{p['prediction']:.1f} ★**.")
    if neighbours is not None:
        n = neighbours.loc[movie_id]
        if n["neighbours"] > 0:
            lines.append(f"{int(n['neighbours'])} of the {len(model.neighbors[0])} users with the most similar "
                         f"taste rated it, on average **{n['average']:.1f} ★**.")
    liked = because_you_liked(content, history, movie_id)
    if liked:
        rated = history.set_index("movieId")["rating"]
        names = ", ".join(f"*{title_of(m, movies)}* ({rated[m]:.1f} ★)" for m, _ in liked)
        lines.append(f"Similar genres and decade to movies you liked: {names}.")
    s = stats.loc[movie_id]
    count = int(s["count"])
    if count == 0:
        lines.append("No one in the dataset has rated it yet.")
    else:
        lines.append(f"Rated by {count} user{'s' if count != 1 else ''}, "
                     f"average {s['average']:.1f} ★.")
    return lines


st.set_page_config(page_title="Hybrid Movie Recommender", layout="wide")
st.title("Hybrid Movie Recommender")
st.caption("MovieLens ml-latest-small · 610 users · 9,742 movies")

ratings, movies = load_data()
auth, tmdb = poster_source()

with st.sidebar:
    st.header("Settings")
    user_id = st.selectbox("User", sorted(ratings["userId"].unique()))
    model_label = st.selectbox("Model", list(MODELS))
    k = st.slider("Number of recommendations", 5, 30, 10)
    show_posters = st.toggle("Show posters", value=auth is not None, disabled=auth is None)
    if auth is None:
        st.caption("Posters need a TMDB key in `.env` (see `.env.example`).")
    st.divider()
    st.caption("Movie data and posters: [TMDB](https://www.themoviedb.org/). "
               "This product uses the TMDB API but is not endorsed or certified by TMDB.")

history = ratings[ratings["userId"] == user_id].sort_values(["rating", "datetime"], ascending=False)

# --- the user at a glance ---
genres = movies.loc[history["movieId"], "genres"].explode()
liked_genres = movies.loc[history.loc[history["rating"] >= 4.0, "movieId"], "genres"].explode()
favourite = liked_genres.value_counts().head(3).index.tolist() or genres.value_counts().head(3).index.tolist()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Ratings", f"{len(history):,}")
c2.metric("Average rating", f"{history['rating'].mean():.2f} ★")
c3.metric("Rated since", f"{history['datetime'].min():%Y}")
c4.metric("Favourite genres", ", ".join(favourite) if favourite else "-")

tab_recommend, tab_history = st.tabs(["Recommendations", "Rating history"])

with tab_recommend:
    st.caption(model_label)
    with st.spinner("Training the model (only the first time)..."):
        model = trained_model(model_label)
        content = model.content if isinstance(model, Hybrid) else trained_model(CONTENT_LABEL)
    recommended = model.recommend(user_id, k)
    if not recommended:
        st.info("This model has no recommendations for this user.")
    else:
        rows = pd.DataFrame({"userId": user_id, "movieId": recommended})
        predicted = pd.Series(model.predict(rows), index=recommended)
        parts = hybrid_parts(model, user_id, recommended) if isinstance(model, Hybrid) else None
        neighbours = (neighbour_ratings(model, ratings, user_id, recommended)
                      if isinstance(model, UserKNN) else None)
        stats = movie_stats(ratings, recommended)

        for start in range(0, len(recommended), CARDS_PER_ROW):
            columns = st.columns(CARDS_PER_ROW)
            for rank, (column, movie_id) in enumerate(
                zip(columns, recommended[start:start + CARDS_PER_ROW]), start=start + 1
            ):
                with column, st.container(border=True):
                    url = poster(int(tmdb[movie_id])) if show_posters and movie_id in tmdb.index else None
                    if url:
                        st.image(url, width="stretch")
                    st.markdown(f"**{rank}. {title_of(movie_id, movies)}**")
                    st.caption(", ".join(movies.loc[movie_id, "genres"]))
                    if pd.notna(predicted[movie_id]):
                        st.markdown(f"Predicted: **{predicted[movie_id]:.1f} ★**")
                    with st.expander("Why?"):
                        for line in reasons(movie_id, model, content, history, ratings, movies,
                                            parts, neighbours, stats):
                            st.markdown(f"- {line}")

with tab_history:
    left, right = st.columns(2)
    with left:
        st.subheader("Ratings given")
        counts = history["rating"].value_counts().sort_index()
        st.bar_chart(counts.rename_axis("stars").rename("movies"))
    with right:
        st.subheader("Genres of well-rated movies (4 ★ or more)")
        st.bar_chart(liked_genres.value_counts().head(10).rename_axis("genre").rename("movies"),
                     horizontal=True)
    st.subheader("All rated movies")
    table = history.set_index("movieId")[["rating", "datetime"]]
    show_movies(movie_table(table.index, movies, table))
