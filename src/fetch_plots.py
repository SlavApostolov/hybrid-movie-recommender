"""Fetch movie plot overviews from TMDB and cache them in data/processed/plots.csv.

You need a free TMDB key in a file called `.env` in the repo folder:

    TMDB_API_KEY=...

The long "API Read Access Token" is preferred (it is sent in a request header),
the short "API Key" works too. `.env` is git-ignored: never commit it.

Run from the repo root:

    python -m src.fetch_plots --limit 20    # quick test
    python -m src.fetch_plots               # all movies, takes several minutes

The script can be stopped and run again: movies already in the cache are skipped.

This product uses the TMDB API but is not endorsed or certified by TMDB.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from src.download_data import EXTRACTED_DIR, PROJECT_ROOT

ENV_PATH = PROJECT_ROOT / ".env"
PLOTS_PATH = PROJECT_ROOT / "data" / "processed" / "plots.csv"
URL = "https://api.themoviedb.org/3/movie/{}"
WORKERS = 8
BATCH = 200  # the cache is saved after every batch


def read_api_key(env_path=ENV_PATH):
    """The key from the TMDB_API_KEY environment variable or from the .env file."""
    key = os.environ.get("TMDB_API_KEY", "")
    if not key and env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "TMDB_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit(f"No TMDB_API_KEY found. Add it to {env_path}")
    return key


def credentials(key):
    """How to send the key: the read access token (a JWT) goes in a header."""
    if key.startswith("eyJ"):
        return {"headers": {"Authorization": f"Bearer {key}"}}
    return {"params": {"api_key": key}}


def fetch_overview(session, tmdb_id, auth, attempts=5):
    """The plot text of one movie. "" if TMDB has none, None if it should be retried later.

    Error messages are not printed on purpose: they contain the request URL,
    which may include the key.
    """
    for attempt in range(attempts):
        try:
            response = session.get(URL.format(tmdb_id), timeout=20, **auth)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 200:
            return response.json().get("overview") or ""
        if response.status_code == 404:  # the movie no longer exists on TMDB
            return ""
        if response.status_code == 401:
            raise SystemExit("TMDB rejected the key (401). Check TMDB_API_KEY in .env")
        # 429 = too many requests, 5xx = server trouble: wait and try again
        time.sleep(float(response.headers.get("Retry-After", 2 ** attempt)))
    return None


def load_plots(path=PLOTS_PATH):
    """The cached plots as a Series: movieId -> overview text."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m src.fetch_plots")
    return pd.read_csv(path).set_index("movieId")["overview"].fillna("")


def fetch_plots(limit=None):
    """Fetch the plots of the movies not yet in the cache (at most `limit`) and save them."""
    auth = credentials(read_api_key())
    links = pd.read_csv(EXTRACTED_DIR / "links.csv").dropna(subset=["tmdbId"])
    if PLOTS_PATH.exists():
        cache = pd.read_csv(PLOTS_PATH)
    else:
        cache = pd.DataFrame(columns=["movieId", "overview"])
    todo = links[~links["movieId"].isin(cache["movieId"])]
    if limit:
        todo = todo.head(limit)
    print(f"{len(cache)} plots cached, {len(todo)} to fetch")
    if todo.empty:
        return

    PLOTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    # one request first, so that a wrong key stops the script immediately
    fetch_overview(session, int(todo["tmdbId"].iloc[0]), auth, attempts=1)

    with ThreadPoolExecutor(WORKERS) as pool:
        for start in range(0, len(todo), BATCH):
            batch = todo.iloc[start:start + BATCH]
            overviews = pool.map(
                lambda tmdb_id: fetch_overview(session, int(tmdb_id), auth), batch["tmdbId"]
            )
            rows = pd.DataFrame({"movieId": batch["movieId"].to_numpy(),
                                 "overview": list(overviews)}).dropna()
            cache = rows if cache.empty else pd.concat([cache, rows], ignore_index=True)
            cache.to_csv(PLOTS_PATH, index=False)
            print(f"  {min(start + BATCH, len(todo))}/{len(todo)}", flush=True)

    empty = (cache["overview"].fillna("") == "").sum()
    print(f"Saved {len(cache)} movies to {PLOTS_PATH} ({empty} without a plot)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="fetch at most this many movies")
    fetch_plots(parser.parse_args().limit)
