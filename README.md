# Hybrid Movie Recommender

A movie recommender system that combines **collaborative filtering** and **content-based filtering**, and measures whether the hybrid beats each approach on its own.

Course project for *Applying Artificial Intelligence*, topic 4: "Recommender systems - hybrid approach".

## How it works

| Approach | Idea | Methods |
|---|---|---|
| Collaborative filtering | "Users who rated like you also liked X" | User/item KNN, SVD |
| Content-based | "You liked *Alien*, so here are movies with similar genres, tags and plot" | TF-IDF, cosine similarity |
| Hybrid | Blends both scores; helps most for movies with few ratings (cold start) | Weighted blend |

All models are evaluated on the same train/test split with RMSE, MAE, Precision@K, Recall@K and NDCG@K.

## Dataset

[MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/): 100,836 ratings from 610 users on 9,724 movies (1996-2018). The data is not stored in the repo; the download script fetches it.

## Setup

Requires **Python 3.13**.

```bash
git clone https://github.com/SlavApostolov/hybrid-movie-recommender.git
cd hybrid-movie-recommender
git checkout dev
```

Create and activate a virtual environment:

```bash
# Windows (Git Bash)
py -3.13 -m venv .venv
source .venv/Scripts/activate

# macOS / Linux
python3.13 -m venv .venv
source .venv/bin/activate
```

Install the dependencies and download the data:

```bash
python -m pip install -r requirements.txt
python src/download_data.py
```

> On macOS/Linux, remove the `pywinpty` line from `requirements.txt` first (it is Windows-only).

## Usage

```bash
jupyter lab                 # open the notebooks in notebooks/
streamlit run app/app.py    # demo app: pick a user, see recommendations
```

Optional: for movie posters in the app and plot texts for the content model, copy `.env.example` to `.env` and add a free [TMDB](https://www.themoviedb.org/) API key.

## Results

Test set of the main split (for every user, the newest 20% of their ratings). RMSE and MAE: lower is better. Precision, Recall and NDCG at 10: higher is better; a movie in the top 10 counts as a hit if the user rated it 4.0 or higher. All settings were chosen on a separate validation set.

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| Popularity | - | - | 0.056 | 0.051 | 0.074 |
| Movie mean (damping=10) | 1.005 | 0.778 | 0.043 | 0.033 | 0.055 |
| User + movie bias (reg=3.0) | 0.893 | 0.687 | 0.010 | 0.009 | 0.013 |
| User KNN (k=200, damping=1.0) | 0.909 | 0.695 | 0.063 | 0.060 | 0.085 |
| User KNN (k=50, damping=10.0) | 0.953 | 0.737 | **0.076** | **0.074** | **0.100** |
| SVD (factors=100, reg=10.0) | 0.885 | 0.683 | 0.063 | 0.051 | 0.081 |
| Content-based (genres+year, k=30, damping=0.5) | 0.927 | 0.712 | 0.008 | 0.006 | 0.010 |
| Hybrid SVD+content (w=0.2) | 0.881 | 0.679 | 0.063 | 0.050 | 0.080 |
| Hybrid SVD+content (w=0.1, cold_start=1.0) | **0.880** | **0.675** | 0.040 | 0.022 | 0.048 |

- **The hybrid predicts ratings best** on both splits. The gain over SVD is small and comes from rarely rated movies: for movies with 1-3 training ratings the adaptive hybrid reaches RMSE 0.894, against 0.909 for SVD and 0.914 for content alone.
- **KNN builds the best top-10 list.** No model is best at both tasks.
- **Most rating accuracy comes from user and movie biases:** a model with only those reaches 0.893.

The full table, including the random split and more variants, is in [`docs/results.csv`](docs/results.csv); plots and the analysis by movie popularity are in [`notebooks/08_final_results.ipynb`](notebooks/08_final_results.ipynb). Rebuild the table with `python -m src.evaluation`.

## Data and collaborative filtering

*Code: `src/data.py`, `src/knn.py`, `src/svd.py`. Notebooks: `01_explore_ratings`, `04_knn` and `05_svd` in `notebooks/`. More detail: [theory](docs/1.2-theory-collaborative-filtering.md) and [data](docs/1.3-example-data-and-processing.md).*

### The data

We started by looking at what we actually had. There are 100,836 ratings, which sounds like a lot until you see that 610 users and 9,724 movies give almost 6 million possible pairs. More than 98% of them are empty. It is also very uneven: half of the movies have three ratings or fewer.

To test the models we hold out the newest 20% of each user's ratings. Our first idea was to cut everything at one date, but that did not work here. Most people rate all their movies within a short period, so only 9.5% of the users in the test period had any ratings before it.

### User KNN

This one is easy to explain: find the users who rate like you do, and see what they thought of the movie. We subtract each user's average first, because a 4 from a harsh rater means more than a 4 from someone who gives 4 to everything.

The setting that mattered most was damping. Without it, a movie that one or two similar users loved goes straight to the top, and the top 10 list is close to useless.

### SVD

Here every user and movie gets a list of learned numbers, plus a bias (does this user rate high, is this movie liked in general). We train it with alternating least squares, written in NumPy.

It predicts ratings better than KNN (RMSE 0.885 against 0.909). What we did not expect is that the biases alone already reach 0.893, so the learned factors add much less than we thought. They do matter for the top 10 list.

For that list KNN is still the better choice: NDCG@10 of 0.100, compared with 0.081 for SVD and 0.074 for just recommending popular movies.

## Evaluation

*Code: `src/metrics.py`, `src/evaluation.py`. Tests: `tests/test_metrics.py`, `tests/test_evaluation.py`.*

Every model has the same interface (`fit(train)`, `predict(rows)`, `recommend(user, k)` and a `name`), so one pipeline scores them all on the same data:

```python
from src.evaluation import evaluate, run_experiments, save_results

row = evaluate(model, train, test)              # one row: RMSE, MAE, Precision/Recall/NDCG@10
results = run_experiments([model_a, model_b])   # every model on both splits
save_results(results)                           # update docs/results.csv
```

- **Rating measures:** RMSE and MAE over all test ratings.
- **List measures:** Precision@10, Recall@10 and NDCG@10. A recommended movie is a hit if the user rated it 4.0 or higher in the test set. A user who gets no recommendations scores 0, so skipping users is not rewarded.
- **Shared table:** `save_results` replaces only the rows of the models it is given, so teammates can add their models without overwriting each other. `python -m src.evaluation` rebuilds the whole table from `default_models()`.
- A model that cannot predict ratings (popularity) or cannot rank (global mean) gets an empty cell instead of a misleading number.

## Content-based model

*Code: `src/content.py`, `src/fetch_plots.py`. Tests: `tests/test_content.py`, `tests/test_fetch_plots.py`. Notebooks: `notebooks/03_explore_movies.ipynb`, `notebooks/06_content.ipynb`, `notebooks/06b_content_tags.ipynb`. Theory: [`docs/1.2-theory-content-based.md`](docs/1.2-theory-content-based.md).*

The content-based model looks only at movie descriptions and a single user's own ratings, so it can score movies that nobody else has rated yet (item cold start).

- **Movie features:** unit-length TF-IDF vectors built from genres and release decade (e.g. `1990s`). Optionally blends in TMDB plot summaries (`plot_weight`, cached via `python -m src.fetch_plots`) and leak-safe user tags (`tag_weight`, restricted to tags written at or before each author's last training rating, excluding noise tags such as `in netflix queue`). Because vectors have length 1, cosine similarity is their dot product.
- **Rating prediction (`predict`):** takes the `n_neighbors` movies the user rated that are most similar to the target movie, and adds their similarity-weighted rating deviation (shrunk by `damping`) to the user's mean rating.
- **Top-N list (`recommend`):** builds a user profile as the deviation-weighted sum of the user's rated movie vectors, then returns the unrated movies most similar to that profile.

| Variant | Setting | RMSE | NDCG@10 |
|---|---|---|---|
| Genres + decade (default) | `ContentBased(n_neighbors=30, damping=0.5)` | 0.927 | 0.010 |
| Genres + decade + plots | `ContentBased(n_neighbors=30, damping=0.1, plot_weight=0.5)` | 0.924 | 0.006 |
| Plots only | `ContentBased(n_neighbors=30, damping=0.5, plot_weight=1.0)` | 0.960 | 0.010 |

- **Wins where collaborative filtering has no data:** overall RMSE is higher than SVD (0.927 vs 0.885), but on movies never rated in training it reaches 0.953 (genres + plot) against 0.985 for SVD, motivating the hybrid.
- **Weak top-10 lists:** NDCG@10 is at most 0.010 (vs 0.074 for popularity and 0.100 for User KNN), because content similarity ignores popularity and many movies share the exact same genres and decade.
- **Plots help slightly; user tags do not:** TMDB plot text gives a small RMSE gain (0.927 to 0.924) and breaks genre ties, while a shuffled-tags control in `notebooks/06b_content_tags.ipynb` showed tags add no usable signal (`tag_weight=0.0` by default).

## Hybrid model

*Code: `src/hybrid.py`. Tuning and analysis: `notebooks/07_hybrid.ipynb`. Details: [`docs/1.4-experiments.md`](docs/1.4-experiments.md).*

The hybrid blends the rating predictions of SVD and the content-based model:

$$\hat r_{ui} = (1 - a_i)\,\hat r^{\text{SVD}}_{ui} + a_i\,\hat r^{\text{content}}_{ui}, \qquad a_i = w + (1 - w)\,\frac{c}{n_i + c}$$

where $n_i$ is the number of training ratings of movie $i$.

| Version | Setting | Content weight |
|---|---|---|
| v1, weighted blend | `Hybrid(weight=0.2)` | 0.2 for every movie |
| v2, adaptive blend | `Hybrid(weight=0.1, cold_start=1.0)` | 1.0 for a movie without ratings, 0.55 with one rating, falling toward 0.1 as ratings come in |

Both settings were chosen on a validation set (a grid over the weight and `cold_start`, with SVD and KNN as the CF part; SVD was the better partner).

- **Best rating prediction of all models:** test RMSE 0.880 (v2) against 0.885 for SVD and 0.927 for content alone, on both splits.
- **The gain comes from rarely rated movies:** for movies with 1-3 training ratings v2 beats both of its parts (0.894 against 0.909 and 0.914); for popular movies it is level with SVD.
- **It does not improve the top-10 list:** v1 is level with SVD; v2 is worse, because about half of its recommendations are movies nobody has rated yet. For lists, user KNN remains best.

## Demo app

![The demo app showing recommendations for one user, with posters and a "Why?" button for each movie](docs/images/demo.png)

*Recommendations for user 1 from the hybrid model. Posters from [TMDB](https://www.themoviedb.org/).*

*Code: `app/app.py`, `src/explain.py`, `src/posters.py`.*

```bash
streamlit run app/app.py
```

Pick a user and a model in the sidebar. The models are trained on all ratings (the first time each model is chosen; then cached).

- **The user at a glance:** number of ratings, average rating, favourite genres.
- **Recommendations:** one card per movie with poster, genres and predicted rating, and a **"Why?"** section:
  - hybrid: the SVD and content predictions, the content weight used for this movie and the blended result;
  - user KNN: how many of the 50 most similar users rated the movie, and their average;
  - every model: the user's well-rated movies most similar to it in genres and decade, and how many users rated it.
- **Rating history:** distribution of the user's ratings, genres of their well-rated movies, and every rated movie with its date.

**Posters** come from TMDB and need a free API key: copy `.env.example` to `.env` and set `TMDB_API_KEY` (the same key as for the plot texts). Without a key the app works the same, only without posters.

New models appear in the app after adding them to the `MODELS` dict in `app/app.py`.

## Project structure

```
app/         Streamlit demo
data/        MovieLens files (git-ignored, created by the download script)
docs/        Documentation, project overview, results
models/      Saved trained models (git-ignored)
notebooks/   Exploration and experiments
src/         Reusable code (data loading, splits, models, metrics)
```

See [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) for the roadmap and team responsibilities.

## Team

- **Slav Apostolov**: data, collaborative filtering
- **Aram**: content-based model
- **Hristo**: evaluation, hybrid model, demo app

## License and citation

Code under the [MIT License](LICENSE).

Movie plot overviews come from [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.

MovieLens data: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
