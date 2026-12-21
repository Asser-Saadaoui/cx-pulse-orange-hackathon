# T1 · Churn in October 2026 · final approach (v8)

Rank the 47,750 test customers by their chance of churning in October 2026. Churn means:
- **mobile:** the line becomes inactive (`flag_30` goes from 1 to 0);
- **MAXBOX:** the box goes from active to suspended or deactivated.

Scored with average precision (PR-AUC), 30 % public / 70 % private.

**Final submission:** `submission_t1_v8.csv`.

| | Public | Our CV (usual split) | Our CV (second split, never used to choose) |
|---|---|---|---|
| **v8 (final)** | **0.5630** | **0.5287** | **0.5283** |
| v6 + v7 average | 0.5619 | 0.5279 | 0.5275 |
| v7 | 0.5602 | 0.5278 | |
| v6 | 0.5622 | 0.5262 | |

v8 is better than the v6 + v7 average in 90 % of 300 redraws of the customers, on a split that was never used to choose it.

Everything runs on the workspace. Data is read from `s3://YOUR-BUCKET/Data/` and never leaves it.
This folder holds code, settings and small result tables only.

## 1. The idea

1. **Only customers at risk can churn.**
   - Mobile: active this month.
   - MAXBOX: not suspended or deactivated two months in a row.

   This rule covers 100 % of the known churners. Everyone else (33 % of the test) gets score 0.
2. **One row per customer and month**, March to September (about 800,000 rows).
   - Each row has everything known at the end of that month, and the answer "churns next month".
   - September → October is exactly the task. The earlier months add examples of the same question.
3. **One model per product:** mobile and MAXBOX churn behave differently. MAXBOX churn is 1.7 %, mobile 3.6 %.
4. **Soft vote of two different models:** a tuned LightGBM and a tuned CatBoost, 50/50 average of the probabilities.

## 2. Features (about 280 per product, built by `T1_v5.py`)

- **Timing:**
  - status, activity and billing flag for each of the last 6 months;
  - streaks: months in a row active, inactive, suspended.
- **Usage:** data, calls, contacts, top-ups, revenue.
  - Month by month, trend, against the customer's best month.
  - Rank among the customers of the same month.
- **History since January:** number of churns, comebacks, share of active months, months between churns.
- **Groups:**
  - churn rate of the customer's site, shop, offer, governorate and tenure band;
  - computed among customers at risk, with the customer's own history left out.
- **Shop and cohort:** lines of the same shop and offer started the same month; shop trend.
- **Cycle:** usual length of a customer's active periods, and churn risk at the same point of the cycle. MAXBOX churn peaks 3–5 months after a previous churn.
- **Complaints, emergency credit (SOS) debt, outages of the home site.**

The LightGBM member uses the **v7 version** of these features (`t1_common.py`):
- **Relative group rates:** each group churn rate divided by the product's average for the same month. The season moves the level: MAXBOX churn went from 0.7 % to 2.5 % over the year. Gain: +0.0009, better in 88 % of draws.
- **Noise removed:** the 65 mobile / 38 MAXBOX features that never beat a shuffled target in any fold (`noise.json`, from `t1_featlab.py`). Gain: +0.0012, better in 81 %.

The CatBoost member uses the v5 features unchanged.

## 3. The two models

| Member | Features | Settings | CV alone (mobile / MAXBOX) |
|---|---|---|---|
| LightGBM | v7 | Optuna, 47 and 43 trials (`tables/best_*.json`) | 0.6817 / 0.1736 |
| CatBoost | v5 | tuned in v6 | 0.6813 / 0.1735 |
| **v8 vote (50/50)** | | | **0.6839 / 0.1763** |

**LightGBM settings** (Optuna TPE, objective = PR-AUC over the 3 CV folds; the v5 settings were trial 0):
- mobile: 750 trees, learning rate 0.0182, 98 leaves, min child 51, colsample 0.26, subsample 0.91, lambda 27.8, min gain 0.05;
- MAXBOX: 650 trees, learning rate 0.0364, 19 leaves, min child 24, colsample 0.16, subsample 0.69, lambda 7.6, min gain 0.29.

**CatBoost settings:**
- mobile: 700 trees, learning rate 0.051, depth 8, l2 35.9, rsm 0.323;
- MAXBOX: 500 trees, learning rate 0.06, depth 6, l2 8, rsm 0.4.
- Both: 64 borders; shop, offer and site identities as categories.

**How the vote was chosen** (`t1_v8.py`):
- Candidates: 8 models from v6 and v7 (LightGBM, XGBoost and CatBoost of each version, ExtraTrees, Random Forest).
- Start from the best single model and add one only if the vote gains more than 0.0005. Both products ended with LightGBM v7 + CatBoost v6.
- XGBoost, ExtraTrees and Random Forest did not pass that bar.

**Final training:**
- Each member is trained on all at-risk rows, March to September, of the 111,307 train customers.
- 3 seeds per member, averaged.
- Test customers are scored on their September row.

## 4. How we measure (CV)

- The September train customers are split into 3 groups, stratified on product × churn (same groups since v1).
- For each group, train on the other customers, **all their months**; every month of the hidden customers is removed.
  Predict the hidden customers September → October, the real task.
- PR-AUC is computed on all 111,307 customers, both products together, the same way as the leaderboard.
- **Luck check:** the customers are redrawn 300 times and both versions are scored on the same draws. "Better in 90 %" means it won 270 of 300.
- **Second split:** v8 was chosen on split 0, so it was checked again on a new split (seed 1) it had never seen.
- Public ≈ CV + 0.035. The public board has only ~370 churners, so it moves ±0.002 by chance.
  We decide with the CV, not the public score.

## 5. Versions

| | What changed | CV | Public |
|---|---|---|---|
| v1 | first model | 0.490 | 0.537 |
| v2 | month-by-month values, streaks, group rates | 0.514 | 0.554 |
| v3 | only customers at risk, March–September, full history | 0.525 | 0.5596 |
| v4 | shop, cohort, cycle | 0.5267 | 0.5600 |
| v5 | shop identities for CatBoost | 0.5265 | 0.5612 |
| v6 | Random Forest, ExtraTrees, neighbours, tuning, vote | 0.5262 | 0.5622 |
| v7 | relative rates, noise removed, Optuna, vote | 0.5278 | 0.5602 |
| **v8** | **vote across versions: LightGBM v7 + CatBoost v6** | **0.5287** | **0.5630** |

## 6. Tried and dropped (CV gain against the reference)

| Idea | Gain |
|---|---|
| Lines reactivated for a bonus | -0.0009 |
| Data used without contacts (data SIM) | -0.0004 |
| SOS debt growing | -0.0013 |
| Cancellation complaints (recency, count) | -0.0002 |
| T3 scorecard (engagement ladder + pillars) as features (alone 0.23: good to explain, not to rank) | -0.0002 |
| MAXBOX scores rescaled against mobile (already calibrated) | 0.0000 |
| 6-month window instead of "since January" | -0.0027 |
| Training on June–September only | -0.0028 |
| Network KPIs and inventory of the home site (\|rho\| ≤ 0.05) | mobile -0.0032 |
| October churn rate of other train customers of the same group | -0.0019 |
| Top 60 features only | -0.0044 |
| September rows weighted ×2 / ×4 | -0.0012 / -0.0040 |
| Neural network, k-nearest neighbours, Random Forest, ExtraTrees in the vote | below the +0.0005 bar |

## 7. Data leak found and not used

The organisers removed every record after 30 September for the test customers (BSS, complaints, SmartCare voice).
The exception is the **SmartCare user-plane files** (22 November – December): 51 % of the test customers are still in them.
In train, customers present there churned 0.79 % in October, against 4.53 % for the others.
The task says records after 30 September are not available for test customers, so we did not use them.

## 8. Reproduce v8

Python 3.12 with `venv/` (pandas, numpy, scikit-learn, lightgbm, xgboost, catboost, optuna, duckdb, boto3);
workspace role with S3 read access. Run from this folder:

```bash
python t1_cache.py                    # T1_v5.py features from S3 -> tables/train_table.pkl, test_table.pkl, table_meta.pkl
jupyter nbconvert --execute T1_v6.ipynb   # v6 models -> tables/t1_v6_oof.pkl, ~/submission_t1_v6.csv
python t1_featlab.py                  # noise features -> noise.json (already included)
python t1_net_build.py                # network tables, used by the v7 network test
python t1_network.py                  #   -> tables/net_features.pkl
python t1_optuna.py mobile 40 22 8    # LightGBM / XGBoost settings -> tables/best_mobile.json (included)
python t1_optuna.py MAXBOX 35 20 4    #   -> tables/best_MAXBOX.json (included)
python t1_v7.py                       # v7 models -> tables/t1_v7_oof.pkl, ~/submission_t1_v7.csv
python t1_v8.py                       # FINAL: chooses the vote, trains it on everybody -> ~/submission_t1_v8.csv,
                                      #        then checks it on a second split
```

`t1_v8.py` needs the CV predictions of v6 and v7 only to choose the vote. Its final models are trained from scratch, with
the settings written in the file and in `tables/best_*.json`. Run time on r6i.2xlarge: about 11 minutes to the submission,
then 25 minutes for the second-split check.

## 9. Folder

| Path | Content |
|---|---|
| `README.md` | this file |
| `T1_v5.py`, `t1_cache.py` | features, training and test tables |
| `T1_v6.ipynb` | v6: CatBoost member of v8, plus the v6 models |
| `t1_common.py`, `noise.json`, `t1_featlab.py` | v7 features (relative rates, noise removed) and the shared CV split |
| `t1_optuna.py`, `tables/best_*.json` | tuned LightGBM / XGBoost settings |
| `t1_net_build.py`, `t1_network.py` | network features (tested, not kept) |
| `t1_v7.py`, `t1_blend_v67.py`, `t1_v8.py` | v7, the v6 + v7 average, **v8 (final)** |
| `experiments/` | last tests after v8 (September weight, CatBoost on v7 features) |
| `studies/` | EDA notebook and feature studies. Run from this folder: `PYTHONPATH=. python studies/<file>.py` |
| `history/` | v3 to v6 notebooks and scripts, neural network, LCL |
| `tables/`, `venv/` | data tables and environment: stay on the workspace, not in this repository (only `tables/best_*.json` is) |

