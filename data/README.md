# Data

The data files are **not stored in the repository**. Everything in this folder except this README is ignored by Git and is recreated by the scripts below.

## How to get the data

From the repository root, with the virtual environment active:

```bash
python src/download_data.py      # MovieLens, required
python -m src.fetch_plots        # TMDB plot summaries, optional
```

`download_data.py` skips the download if the files are already there. `fetch_plots` needs a free TMDB key in a file `.env` in the repository root (copy `.env.example`); it can be stopped and run again, and skips movies that are already cached.

## Folder layout

```
data/
├── README.md                  this file (the only tracked file)
├── raw/
│   └── ml-latest-small/       MovieLens, as downloaded
│       ├── ratings.csv
│       ├── movies.csv
│       ├── tags.csv
│       ├── links.csv
│       └── README.txt         the dataset's own documentation and licence
└── processed/
    └── plots.csv              TMDB plot summaries (only after fetch_plots)
```

## The files

| File | Rows | Columns | Meaning |
|---|---|---|---|
| `ratings.csv` | 100,836 | `userId`, `movieId`, `rating`, `timestamp` | One rating of one movie by one user, 0.5 to 5.0 stars. `timestamp` is in seconds since 1 January 1970. |
| `movies.csv` | 9,742 | `movieId`, `title`, `genres` | The title contains the year, e.g. `Toy Story (1995)`; genres are separated by `\|`. |
| `tags.csv` | 3,683 | `userId`, `movieId`, `tag`, `timestamp` | Free-text tags written by 58 users. |
| `links.csv` | 9,742 | `movieId`, `imdbId`, `tmdbId` | Identifiers on IMDb and TMDB; 8 movies have no `tmdbId`. |
| `processed/plots.csv` | 9,734 | `movieId`, `overview` | TMDB plot summary; empty for movies without one. |

Ratings come from 610 users on 9,724 movies, between March 1996 and September 2018. Load the files through `src/data.py` (`load_ratings`, `load_movies`, `load_tags`) and `src/fetch_plots.py` (`load_plots`), never directly, so that every model sees the same cleaned data. Section 1.3 of the documentation (`docs/1.3-example-data-and-processing.md`) describes the data and its processing in detail.

## Sources and terms of use

- **MovieLens `ml-latest-small`**, GroupLens Research, University of Minnesota, https://grouplens.org/datasets/movielens/. Its `README.txt` sets the terms: no commercial use without permission, redistribution only under the same licence, and publications must cite F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM Transactions on Interactive Intelligent Systems 5(4), 2015, https://doi.org/10.1145/2827872.
- **TMDB** (The Movie Database), https://www.themoviedb.org/, through its API. This product uses the TMDB API but is not endorsed or certified by TMDB.
