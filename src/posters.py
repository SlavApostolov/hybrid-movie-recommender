"""Movie poster URLs from TMDB, for the demo app.

Uses the same key as `src/fetch_plots.py` (TMDB_API_KEY in `.env`). Without a
key the app simply shows no posters. Only the movies on screen are looked up.

This product uses the TMDB API but is not endorsed or certified by TMDB.
"""
import pandas as pd
import requests

from src.download_data import EXTRACTED_DIR
from src.fetch_plots import URL, credentials, read_api_key

IMAGE_URL = "https://image.tmdb.org/t/p/w185{}"  # 185 px wide


def tmdb_auth():
    """Request arguments with the TMDB key, or None if there is no key."""
    try:
        return credentials(read_api_key())
    except SystemExit:  # read_api_key stops scripts when the key is missing
        return None


def tmdb_ids():
    """movieId -> TMDB id, from the MovieLens links file."""
    links = pd.read_csv(EXTRACTED_DIR / "links.csv").dropna(subset=["tmdbId"])
    return links.set_index("movieId")["tmdbId"].astype(int)


def poster_url(tmdb_id, auth, session=requests):
    """URL of the poster of one movie, or None if TMDB has none or cannot be reached.

    Errors are not shown on purpose: they contain the request URL, which may
    include the key.
    """
    try:
        response = session.get(URL.format(tmdb_id), timeout=10, **auth)
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None
    path = response.json().get("poster_path")
    return IMAGE_URL.format(path) if path else None
