# March Madness — Win Probability Model

Predicts P(Team1 beats Team2) for men's and women's NCAA tournament matchups (Kaggle "March Machine Learning Mania 2026").

## Data

Kaggle-provided files under `Data/`: regular season + tournament compact/detailed results, seeds, teams, conferences, Massey Ordinals (men only), coaches, and the submission templates.

## Feature Engineering

Built from raw box scores into a per-team-per-season feature table, then diffed into matchup-level (`Team1` vs `Team2`) features:

- **Elo ratings** — game-by-game update (K=20 regular season / K=30 tournament, home-court bonus, 75% season carry-over), tracked pre-tournament and end-of-season.
- **Massey Ordinals** — final regular-season rank from 7 systems (POM, SAG, COL, DOL, MOR, WLK, RTH) — men only.
- **OT adjustment** — box score stats normalized to a 40-minute equivalent (`stat × 40 / (40 + 5·NumOT)`)
- **GLM team quality** — per-season Bradley-Terry model fit on game outcomes.
- **KenPom-style efficiency metrics** — offensive/defensive rating, tempo, and Dean Oliver's Four Factors, iteratively opponent-adjusted (10 iterations).
- **Strength of schedule (SOS)**, **conference win rate**, **seed**, **tournament
  experience** (appearances, win-rate, deep-run rate, historical seed average), and **head-to-head prior win rate**.
- **Matchup features** — every numeric team feature is substracted between Team 1 and Team 2 (diff); plus two derived nonlinear signals: `elo_win_prob` (logistic of Elo diff) and`adj_net_win_prob` (logistic of adjusted net-efficiency diff).
- **Feature selection** — variance threshold → correlation filter (drop >0.95 correlated pairs) → model-based importance pruning, run separately for men/women.

This pipeline is byte-for-byte identical between `third_notebook.ipynb` and `fifth_notebook.ipynb`; the two diverge only in **validation strategy** and **model set**, described below.

## `third_notebook.ipynb` (main)

- **Validation:** 5-fold `StratifiedKFold` (shuffled, random assignment) with exponential recency sample weights across seasons.
- **Models:** LightGBM, Random Forest, XGBoost (all grid-searched), plus an **LSTM** (2-token sequence encoder, architecture from arXiv 2508.02725: hidden=32/64, dropout 0.3/0.5, Brier loss, early stopping).
- **Ensemble:** inverse-Brier-weighted blend of LightGBM + XGBoost + LSTM.

### Training results (CV, random K-fold)

| Model                             | Men Brier                      | Men AUC          | Women Brier     | Women AUC |
| --------------------------------- | ------------------------------ | ---------------- | --------------- | --------- |
| Baseline                          | 0.2500                         | 0.5000           | 0.2500          | 0.5000    |
| LightGBM                          | 0.1177                         | 0.9130           | 0.0962          | 0.9410    |
| Random Forest                     | 0.1422                         | 0.8812           | 0.1147          | 0.9209    |
| XGBoost                           | 0.1199                         | 0.9100           | 0.0983          | 0.9413    |
| LSTM                              | 0.1440                         | 0.8932           | 0.1254          | 0.9129    |
| **Ensemble (LGB+XGB+LSTM)** | **0.1155**               | **0.9159** | 0.0970          | 0.9409    |
| Best single model                 | LightGBM 0.1177                |                  | LightGBM 0.0962 |           |
| Best subset (exhaustive search)   | LGB+XGB+LSTM =**0.1129** |                  | —              |           |

## `fifth_notebook.ipynb` (comparison)

Same feature pipeline, but rebuilt to test whether the model generalizes
forward in time rather than just across a random shuffle:

- **Validation:** **walk-forward temporal CV** — for each season *T* (after a
  7-season warmup), train on all seasons `< T` and validate only on season `T`. This mirrors the real task (predicting a tournament you've never seen) and removes the temporal leakage a random shuffle allows (e.g. training on 2024 games to predict a 2010 game).
- **Models:** LightGBM, Random Forest, XGBoost
- **Ensemble:** inverse-Brier-weighted blend of LightGBM + XGBoost only.

### Training results (CV, walk-forward)

| Model                           | Men Brier                 | Men AUC | Women Brier      | Women AUC        |
| ------------------------------- | ------------------------- | ------- | ---------------- | ---------------- |
| Baseline                        | 0.2500                    | 0.5000  | 0.2500           | 0.5000           |
| LightGBM                        | 0.1331                    | 0.8893  | 0.1076           | 0.9296           |
| Random Forest                   | 0.1486                    | 0.8695  | 0.1150           | 0.9208           |
| XGBoost                         | 0.1380                    | 0.8841  | 0.1024           | 0.9367           |
| **Ensemble (LGB+XGB)**    | 0.1347                    | 0.8890  | **0.1035** | **0.9361** |
| Best single model               | LightGBM 0.1331           |         | XGBoost 0.1024   |                  |
| Best subset (exhaustive search) | LGB+XGB =**0.1330** |         | —               |                  |


## Third vs. Fifth — What changed and why it matters

|                       | Third notebook              | Fifth notebook                              |
| --------------------- | --------------------------- | ------------------------------------------- |
| CV scheme             | Random 5-fold (shuffled)    | Walk-forward (temporal, train on past only) |
| Models                | LGB, RF, XGB,**LSTM** | LGB, RF, XGB                                |
| Men CV Brier (best)   | 0.1155 (ensemble)           | 0.1347 (ensemble)                           |
| Women CV Brier (best) | 0.0962 (LightGBM)           | 0.1024 (XGBoost)                            |

The walk-forward Brier scores in the fifth notebook are noticeably worse than the randomly-shuffled scores in the third notebook — expected, since random K-fold lets the model see future seasons' data while predicting the past, inflating apparent performance. **The fifth notebook's numbers are the more honest estimate of real leaderboard performance** since Stage 2 scoring is, by definition, a walk-forward prediction (2026 tournament, never seen before).
The LSTM was dropped in the fifth notebook since the extra model complexity didn't survive the switch to leakage-free validation.

## Real competition results

| Notebook |  Public LB     | Private LB |
| -------- | ------------- | ---------- |
| Third    | 0.1282366 | 0.1282366  |
| Fifth    | 0.1557480 | 0.1557480  |
