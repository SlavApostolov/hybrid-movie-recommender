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
