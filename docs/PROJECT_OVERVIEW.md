# Hybrid Movie Recommender: Project Overview

*Course: Applying Artificial Intelligence (AAI), topic 4: "Recommender systems - hybrid approach".*
*Status as of 30 Nov 2026. Update the checkboxes as work is merged into `dev`.*

## 1. What we are building

A movie recommender that combines two approaches and measures whether the combination beats each one alone:

- **Collaborative filtering (CF):** "users who rated like you also liked X". Learns from the user x movie ratings matrix (KNN and SVD).
- **Content-based:** "you liked Alien, so here are movies with similar genres, tags and plot". Learns from movie descriptions (TF-IDF and cosine similarity).
- **Hybrid:** blends the two scores. It should help most on movies with few ratings (the cold-start problem).

**Dataset:** MovieLens `ml-latest-small` (100,836 ratings, 610 users, 9,724 movies). Optional stretch: `ml-1m` or `ml-25m`.

**Course deliverables:** (1) documentation: 1.1 Introduction, 1.2 Theory, 1.3 Example, 1.4 Experiments; (2) code; (3) data.

**Final product:** a public GitHub repo, a results table comparing all models, and a Streamlit demo (pick a user, see recommendations).

## 2. Team and responsibilities

| Person | Role | Owns |
|---|---|---|
| **Slav** (repo owner) | Foundation and Collaborative Filtering | Repo and data setup, EDA, train/test split, baselines (with Hristo), user/item KNN, SVD, CF theory, section 1.3 |
| **Aram** | Content-Based Model | Genre/tag/plot features, TF-IDF, similarity, TMDB enrichment, cold-start tests, content theory |
| **Hristo** | Evaluation, Hybrid and App | Metrics code, evaluation pipeline, hybrid blending, Streamlit demo, README, sections 1.1 and 1.4, final assembly |

As of 30 Nov, Aram has no commits yet, so the content-based tasks of Weeks 1-3 were done by Slav. Aram's remaining tasks need to be agreed.

Everyone: make real commits, review at least one teammate's Pull Request, and be able to explain **all** models at the defense.

## 3. Roadmap and status

Legend: `[x]` done and merged into `dev`, `[ ]` not done yet.

### Week 0: Setup

- [x] **Slav:** GitHub repo, `main` and `dev` branches, folder structure, `.gitignore`, `requirements.txt`
- [x] **Slav:** virtual environment (Python 3.13), data download script `src/download_data.py` (PR #2)
- [x] **Slav:** teammates added to the repo
- [x] **Hristo:** clone, create venv, `pip install -r requirements.txt`, run `python src/download_data.py`
- [ ] **Aram:** clone, create venv, `pip install -r requirements.txt`, run `python src/download_data.py`
- [x] **Hristo:** README with overview, setup steps and results (skeleton done; full version in Week 5)

### Week 1: Foundations and baselines

- [x] **Slav:** EDA notebook `notebooks/01_explore_ratings.ipynb`: rating distribution, sparsity, ratings per movie and per user (PR #3)
- [x] **Slav:** train/test split in `src/data.py`: random, global time-based, per-user time-based (PR #4)
- [x] **Hristo:** metrics: RMSE, MAE, Precision@K, Recall@K, NDCG@K in `src/metrics.py`, with tests (PR #6)
- [x] **Slav + Hristo:** baselines: global mean, per-movie mean, popularity ranking in `src/baselines.py`, results in `notebooks/02_baselines.ipynb` and `docs/results.csv` (done by Hristo)
- [x] **Aram:** explore `movies.csv` and `tags.csv`, clean genres, plan the feature set (done by Slav: `notebooks/03_explore_movies.ipynb`, PR #9)
- [x] **Hristo:** documentation 1.1 Introduction (idea, terminology, approaches): `docs/1.1-introduction.md`

**Done when:** a baseline results table exists and the metrics code is tested.

### Week 2: Collaborative filtering and first content features

- [x] **Slav:** user-based KNN by hand in `src/knn.py`, tuned in `notebooks/04_knn.ipynb` (PR #10, #11)
- [ ] **Slav:** item-based KNN; compare with `surprise`
- [x] **Slav:** matrix factorization (SVD) in `src/svd.py`, tuned in `notebooks/05_svd.ipynb` (PR #14)
- [x] **Aram:** TF-IDF matrix of genres and tags, similarity function (done by Slav in `src/content.py`; tags are implemented and tested in `notebooks/06b_content_tags.ipynb`, but add no usable information, so the default is `tag_weight=0`)
- [x] **Hristo:** evaluation pipeline that runs any model on the same split and saves results to `docs/results.csv` (`src/evaluation.py`; rebuild the table with `python -m src.evaluation`)
- [x] **Slav:** draft CF theory text: `docs/1.2-theory-collaborative-filtering.md` (PR #18)

**Done when:** KNN and SVD beat the baselines in the results table.

### Week 3: Content-based

- [x] **Aram:** content-based recommender (item profile, user profile, cosine similarity) (done by Slav: `src/content.py`, PR #15)
- [x] **Aram:** enrich with plot summaries via the TMDB API (key in `.env`, never committed) (done by Slav: `src/fetch_plots.py`, PR #15)
- [x] **Aram:** cold-start experiment on movies with few or no ratings (done by Slav: `notebooks/06_content.ipynb`)
- [x] **Slav:** improve CF (tuning on a validation split, results on both split types: notebooks 04 and 05)
- [x] **Hristo:** Streamlit app skeleton (user picker, top-N list): `app/app.py`, run with `streamlit run app/app.py`; new models go in its `MODELS` dict
- [x] **Aram:** draft content-based theory text (done by Slav: `docs/1.2-theory-content-based.md`)

**Done when:** the content-based model works and cold-start results are measured.

### Week 4: Hybrid and experiments

- [x] **Hristo:** hybrid v1 (weighted blend of CF and content scores); optional v2 (switch to content for movies with few ratings): `src/hybrid.py`, tuned and analysed in `notebooks/07_hybrid.ipynb`, both in `default_models()` and the app
- [x] **Slav + Aram:** tune blend weights; ablation (CF only vs content only vs hybrid) (weights tuned by Hristo in `notebooks/07_hybrid.ipynb`; ablation by Slav in `notebooks/08_final_results.ipynb`)
- [x] **Slav:** add SVD and content-based to `default_models()` and the app; add a user bias + movie bias baseline (`BiasBaseline` in `src/baselines.py`)
- [x] **All:** final experiments, tables and plots (`notebooks/08_final_results.ipynb`; results table in the README)
- [x] **Hristo:** documentation 1.4 Experiments: `docs/1.4-experiments.md`
- [x] **Slav:** documentation 1.3 Example: data and processing: `docs/1.3-example-data-and-processing.md` (PR #19)
- [ ] **Slav + Aram:** finalize theory section 1.2 (both parts are drafted; read, correct and check the references)

**Done when:** the final comparison table exists and the hybrid is analysed honestly, even if it does not win everywhere.

### Week 5: Demo, polish, delivery

- [x] **Hristo:** finish the Streamlit demo (user history, recommendations with posters, "why"): `app/app.py`, `src/explain.py`, `src/posters.py` (posters need `TMDB_API_KEY` in `.env`)
- [x] **Slav:** clean the code, docstrings, a few unit tests (docstrings added; baseline rankings made deterministic; 67 tests)
- [x] **Aram:** make notebooks reproducible (run top to bottom), `data/README.md` (done by Slav: all notebooks re-run in order on Python 3.13, `docs/results.csv` reproduced)
- [ ] **All:** each person writes the README section for their own part
- [ ] **All:** assemble and proofread documentation 1.1-1.4, cite MovieLens (Harper and Konstan, 2015)
- [ ] **All:** rehearse the defense; every person explains every model
- [ ] Repo description and topics; optional deploy on Streamlit Community Cloud

### Stretch goals (only if ahead of schedule)

- Compare on `ml-1m` or `ml-25m`
- LLM-generated explanations ("recommended because you liked X")
- Neural collaborative filtering (small PyTorch model)

## 4. Schedule note

The data work, the baselines, both collaborative filtering models and the content-based model are merged. The project is behind the original 5-week plan, and the exact deadline should be confirmed.

Priorities for the remaining time:

1. ~~**Hybrid model** (Hristo).~~ Done: `src/hybrid.py` and `notebooks/07_hybrid.ipynb`.
2. **Documentation 1.1-1.4**, a graded deliverable. Sections 1.2 (both parts) and 1.3 are drafted in `docs/`; sections 1.1 and 1.4 are still missing. The notebooks give most of the material.
3. Final experiments, the app and the README results.
4. Merge `dev` into `main` once the hybrid works.

Item-based KNN, the `surprise` comparison and the stretch goals are optional: do them only if time is left.

## 5. Findings so far

| Topic | Result | Why it matters |
|---|---|---|
| Size | 100,836 ratings, 610 users, 9,724 movies | Small enough for a laptop |
| Sparsity | 98.3% of user x movie cells are empty (density 1.7%) | Models must guess tastes from little data |
| Rating scale | 0.5 to 5.0; mean about 3.5; most common is 4.0 | Ratings skew positive |
| Ratings per movie | median 3, mean 10.4, max 329; 3,446 movies (35%) have exactly 1 rating | Long tail: little information for most movies. This motivates the content-based half of the hybrid |
| Top movies | The 100 most-rated movies hold 16% of all ratings | Popularity is a strong baseline |
| Ratings per user | min 20, median 70.5, mean 165.3, max 2,698 | Every user has enough history, so user cold-start does not appear in this dataset |
| Time range | 29 Mar 1996 to 24 Sep 2018 | Time-based splits are meaningful |

### Model results (test set, `user_time` split)

| Model | RMSE (lower is better) | NDCG@10 (higher is better) |
|---|---|---|
| Global mean | 1.069 | - |
| Movie mean (damping=10) | 1.005 | 0.055 |
| User + movie bias (reg=3) | 0.893 | 0.013 |
| Popularity | - | 0.074 |
| User KNN (k=200, damping=1) | 0.909 | 0.085 |
| User KNN (k=50, damping=10) | 0.953 | **0.100** |
| SVD (100 factors, reg=10) | **0.885** | 0.081 |
| SVD (50 factors, reg=10) | 0.886 | 0.080 |
| Content-based (genres, year) | 0.927 | 0.010 |
| Content-based (genres, year, plot 0.5) | 0.924 | 0.006 |
| Hybrid v1: SVD + content (w=0.2) | 0.881 | 0.080 |
| Hybrid v2: SVD + content, adaptive (w=0.1, cold_start=1) | **0.880** | 0.048 |

The full table, including the random split, is in `docs/results.csv`.

- **SVD predicts ratings best, KNN builds the best top-10 list.** On the random split, SVD's top-10 list is below popularity.
- **Biases explain most of SVD's rating accuracy:** the user + movie bias baseline (SVD without factors) reaches test RMSE 0.893, against 0.885 for SVD and 0.909 for KNN, but its top-10 list is weak (NDCG@10 0.013).
- **Content helps on movies never rated in training:** RMSE 0.953 (genres and plot) against 0.985 for SVD.
- **Plot text changes little** for rating prediction and does not help the top-10 list.
- **Tags add no usable information:** a tag weight lowers the error slightly, but the same gain appears when the tag text is shuffled between movies (`notebooks/06b_content_tags.ipynb`).
- **The hybrid predicts ratings best** (notebook 07): test RMSE 0.880 (v2) against 0.885 for SVD and 0.927 for content, on both splits. The gain comes from rarely rated movies: with 1-3 training ratings v2 reaches 0.894, against 0.909 (SVD) and 0.914 (content).
- **The hybrid does not improve the top-10 list:** v1 is level with SVD, v2 halves NDCG@10 because about half of its recommendations are movies without training ratings. User KNN still builds the best list.

### Train/test split results (80/20)

| Split | Train / Test | Test movies seen in train | Test users seen in train |
|---|---|---|---|
| Random (`random_split`) | 80,668 / 20,168 | 96.0% | (all) |
| Global time (`time_split`) | 80,668 / 20,168 | 84.9% | **9.5%** |
| Per-user time (`user_time_split`) | 80,896 / 19,940 | 91.6% | 100% |

**Decision:** the global time split leaves most test users unseen in training, because most users rate everything in one short burst. We use `user_time_split` for the final experiments and `random_split` as an easier comparison. Everyone must use the functions in `src/data.py`, so that results stay comparable.

## 6. Team rules

**Git workflow**
- `main` holds only stable milestones. `dev` is the shared integration branch.
- Each task goes on its own branch, for example `feature/<short-name>`, created from `dev`.
- When done: push the branch with `git push -u origin <branch>` and open a Pull Request into `dev`. A teammate reviews it before it is merged.
- Start every task with `git checkout dev` then `git pull`.
- Merge `dev` into `main` at milestones (end of a week).

**Shared conventions**
- Ratings tables are DataFrames with columns `userId`, `movieId`, `rating`, `timestamp`, `datetime`.
- Always load and split data through `src/data.py`. Reusable code goes in `src/`; notebooks only explore and present results.
- Every model's scores go into one shared table, `docs/results.csv`. Score models with `src/evaluation.py` and save with `save_results`, which replaces only your own rows. Add finished models to `default_models()` there.
- Secrets (the TMDB key) live in `.env`, which is git-ignored. Never commit them.
- Before committing a notebook: **Kernel, Restart and Run All Cells**.

## 7. Setup for a teammate

```bash
git clone https://github.com/SlavApostolov/hybrid-movie-recommender.git
cd hybrid-movie-recommender
git checkout dev
py -3.13 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python src/download_data.py
```

Optional, only for the plot version of the content-based model: copy `.env.example` to `.env`, add your own TMDB key, then run `python -m src.fetch_plots`.

Notes (Windows and Git Bash):
- Activate the venv with `source .venv/Scripts/activate` (PowerShell: `.venv\Scripts\activate`).
- Use `python -m pip ...` rather than a bare `pip`.
- If `python` still runs the wrong interpreter after activating, check `type -a python` for an alias that overrides it.
- Python 3.13 is recommended. `scikit-surprise` (optional) is much more likely to install on it than on 3.14.

## 8. Repository map

| Path | Contents |
|---|---|
| `src/download_data.py` | Downloads and extracts MovieLens into `data/raw/` |
| `src/data.py` | `load_ratings`, `load_movies` (title, year, genres as a list), `random_split`, `time_split`, `user_time_split` |
| `src/metrics.py` | `rmse`, `mae`, `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `evaluate_ranking` |
| `src/evaluation.py` | `evaluate`, `run_experiments`, `save_results` (updates only your own rows in `docs/results.csv`); `python -m src.evaluation` rebuilds the whole table |
| `src/knn.py` | `UserKNN` (user-based collaborative filtering) |
| `src/svd.py` | `SVD` (matrix factorization trained with alternating least squares) |
| `src/content.py` | `ContentBased` (genres and decade, optionally TMDB plots and user tags) |
| `src/hybrid.py` | `Hybrid` (CF + content blend; v1 fixed weight, v2 adaptive with `cold_start`), `blend`, `content_weight` |
| `src/fetch_plots.py` | Fetches TMDB plot overviews into `data/processed/`: `python -m src.fetch_plots` |
| `tests/` | Unit tests: `python -m unittest discover tests` |
| `notebooks/01_explore_ratings.ipynb` | EDA of the ratings |
| `notebooks/02_baselines.ipynb` | Baseline results table |
| `notebooks/03_explore_movies.ipynb` | Movies, genres, tags and links |
| `notebooks/04_knn.ipynb` | KNN tuning and results |
| `notebooks/05_svd.ipynb` | SVD tuning and results |
| `notebooks/06_content.ipynb` | Content-based tuning, cold start and a first blend check |
| `notebooks/06b_content_tags.ipynb` | Do user tags help? With a shuffled-tags control |
| `notebooks/07_hybrid.ipynb` | Hybrid: weight grid on validation, test results, error by movie popularity |
| `notebooks/08_final_results.ipynb` | Final comparison of all models, plots, ablation by movie popularity |
| `src/baselines.py` | `GlobalMean`, `MovieMean`, `Popularity`, `BiasBaseline` (shared `fit` / `predict` / `recommend` interface) |
| `docs/1.2-theory-collaborative-filtering.md` | Theory part A: baselines, KNN, SVD |
| `docs/1.2-theory-content-based.md` | Theory part B: content-based filtering |
| `docs/1.3-example-data-and-processing.md` | The task, the data, the processing and the splits |
| `docs/` | Documentation (1.1-1.4), this overview, `results.csv` |
| `models/` | Saved trained models (git-ignored) |
| `app/app.py` | Streamlit demo: pick a user and a model, see their history, the recommendations as cards with posters, and why each movie was recommended |
| `src/explain.py` | Explanations for the demo: similar liked movies, neighbours' ratings, the hybrid's CF and content parts |
| `src/posters.py` | Poster URLs from TMDB for the demo (same key as `src/fetch_plots.py`) |
| `data/` | MovieLens files (git-ignored, downloaded by the script) |
