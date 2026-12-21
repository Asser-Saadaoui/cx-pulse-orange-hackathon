# T2 — Predict the typology of a contact

**Team:** hassanitou · **Final file:** `submission_t2_v11.csv` (11,908 rows: `contact_id, typologie`) · **Honest out-of-fold weighted F1:** 0.4080 · **Public:** 0.4085

Each test contact gets one of the CRM typology codes (`RET632` connection failure, `RET634` slowness, `REC541` lost balance…). No text, only who called, when, and everything else we know about that customer. Score: weighted F1, 30 % public / 70 % private.

---

## 1. What makes the task hard

| Fact                                                                 | Consequence                                                                                        |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 47,634 train contacts, 11,908 test, **112 codes**                    | long tail: 59 codes under 30 rows (1 % of train) → grouped as `RARE` for training, never predicted |
| Train and test customers are disjoint (19,902 / 4,822)               | validation must be **grouped by customer**, otherwise the model recognises people                  |
| Three technical codes take ~75 % of contacts: RET632, RET634, RET633 | most of the score is decided by separating these three                                             |
| Mobile and Maxbox contacts have different code sets                  | a code never seen for a product is never predicted for it                                          |
| No text                                                              | the reason of a call has to be read from the customer's situation                                  |

Baseline: always answering RET632 scores 0.123.

---

## 2. Looking at the data first

Two EDA notebooks before any model: `experiments/eda_t2_files.ipynb` on the four T2 files, `01_eda_t2_lot.ipynb` on everything in `lot_teams` joined to each contact.

**The files alone**
- Codes depend strongly on product (Maxbox is mostly technical, mobile has its own commercial codes such as REC541 lost balance) and shift from month to month.
- Customers who call several times tend to call for the same thing: the previous contact's code is the best single clue.
- Codes come in waves: when many customers report connection failures in the same days, the next contact is likely one too (outages).
- Leak checks: files are sorted by product then date, not by code. Next row having the same code: 0.223 in ID order vs 0.230 in date order, i.e. no ordering leak. Times rounded to the minute behave like the rest.

**The `lot_teams` join**
- **BSS** (monthly customer row: offer, tenure, recharges, data, SOS, status) is the strongest source by far.
- **Earlier contacts** from `reclamations` (T2 or not) add a little.
- **Incidents and 4G/5G KPIs** of the customer's site look informative alone but add nothing once BSS and month are in: they mostly re-encode "Maxbox, this month".
- The first signal ranking in the notebook was biased: `rank(method="first")` split ties by row order, i.e. by time. Recomputed with tie-safe bins and a product × month baseline.
- Bursts: when a site gets 4+ calls close together, 90 % are technical.

**Ablation on the files + lot features** (fast XGBoost, grouped 5-fold, weighted F1):

| Feature set | OOF |
|---|---:|
| files only | 0.2965 |
| + BSS (month before the contact) | 0.3403 |
| + earlier contacts | 0.3430 |
| + incidents / KPIs | no gain |

---

## 3. How we worked

1. **Validation before models.** 5-fold `StratifiedGroupKFold` on `msisdn`. Every number in this README is out-of-fold on 47,634 contacts.
2. **An honest score.** Decoding uses per-class weights (they matter a lot for weighted F1). Fitting them on all OOF predictions flatters the score, so the weights are fitted on 4 folds and scored on the 5th. This "honest" score tracked the public score within ±0.004 at every submission, so versions were chosen on it, not on the public 30 %.
3. **One idea, one measurement.** New features go through a lab: same fast XGBoost, same folds, one group added at a time. Groups that don't move the score are dropped, however good they look in a chart.
4. **Train and test must look the same.** Any feature built from predictions is checked with an adversarial model (train vs test AUC; 0.50 = same distribution). Any column filled much more often in train than in test is dropped automatically.
5. **Read the errors.** After v2: the family (RET / REC / RES) was right 75.5 % of the time. A perfect family alone would give 0.461; never confusing RET632 / 634 / 633 would give 0.604. Weak spots: RET633 (F1 0.17), mobile (0.267), January (0.294). That is where the later versions aimed.

---

## 4. The path

**v2: a solid base (public 0.3642).** Files + BSS of the month before + earlier contacts, XGBoost with SMOTENC inside the training folds for the rare codes. Product-aware decoding.

**v3: the 2-stage idea (public 0.3609, a step back).** A first model guesses each contact's code; the guess for the customer's *previous* contact becomes a feature of the next one. Honest OOF went up, the public score went down. Diagnosis: the test guesses came from a model refit on all of train, sharper than the out-of-fold train guesses. Adversarial AUC 0.564: the model could tell train from test with these columns.

**v5: fixing it (public 0.3696).** Averaging the fold models for test made it worse (0.606). What worked: each test customer gets the guesses of **one** fold model, drawn at random per customer, exactly like a train customer gets them from the one model that didn't see it. AUC 0.518. Added the **RET specialist**: a model trained only on technical contacts with extra network features, combined as P(RET) × P(632 / 634 / 633 / other | RET).

**v6: tuning and an ensemble (public 0.3711).** Optuna (TPE, median pruning, objective = OOF log-loss) for XGBoost and LightGBM, 3 seeds each, CatBoost, and the v5 XGBoost + SMOTE. The plain average of probabilities beat both a learned blend (0.3665) and a logistic-regression stacker (0.3584): the models are close, the labels noisy, and learned weights overfit. CatBoost was the weakest alone and got the largest blend weight: it makes different mistakes.

**v7 – v9: the plateau.** A family → code model, per-product class weights, an MLP, a refit on 100 % of train, a tuned CatBoost. Each moved the honest score by ±0.001. The MLP's probabilities correlated 0.965 with XGBoost's: nothing new to add. The feature lab (short-window code mixes, offer mix, site bursts, calendar, longer contact history) gave the same answer: the features available up to the contact were exhausted around 0.373.

**v10 – v11: the customer's situation around the contact (public 0.4046 → 0.4085).** A dedicated lab (`experiments/t2_leak.py`) measured three more groups one at a time:

| Group added to the v6 features | OOF (fast XGBoost) |
|---|---:|
| none | 0.3531 |
| BSS of the contact month | 0.3726 |
| BSS of the following month | 0.3626 |
| contacts after the contact (counts, gap) | 0.3685 |
| all three | 0.3859 |

The coverage check caught a trap here: the typology of the customer's other contacts is filled for 41.7 % of train rows and 0 % of test rows. It would have looked excellent in validation and collapsed on test, so it was dropped. v11 widened the groups (BSS of months M, M+1, M+2 with every column, change flags, ratios, share of the month left after the contact; contacts in the next 3 h to 90 days) and ensembled LightGBM × 3 + XGBoost × 2.

**v12 – v13: last checks (no gain).** Guesses over *all* earlier contacts instead of the last one: +0.0004. Guesses of the customer's next contacts: no gain, adversarial AUC 0.724, and the predicted RET634 share drifted on test. Both dropped.

---

## 5. Final model

**Features (229):**
1. Contact (24): product, hour, weekday, month, `crm_lag`, site given, several lines.
2. BSS of the month before (~17): offer, programme, status, tenure, flag_30, churn flags, data, recharges, revenue rank, SOS, ratios to the month before.
3. Earlier contacts (~12): counts in the 1 / 7 / 30 / 365 days before, gap to the last one, whether it was a T2 contact.
4. Code mix (~45): share of each frequent code among *other* customers' recent contacts (all, same product, same site), fold-safe.
5. 2-stage (23): guesses for the customer's previous contact, its gap, 7-day mean.
6. BSS of the contact month and the two following months: every numeric column, status, changes of status / offer / programme, ratios, `day_frac`.
7. Contacts after the contact: counts (all / T2 / non-T2) in the next 3 h, 1, 7, 30, 90 days, gap to the next one of each kind.

**Models:** LightGBM × 3 seeds + XGBoost × 2 seeds, Optuna parameters from v6, learning rate 0.05, early stopping on the fold. CatBoost was trained too (69 min) and did not improve the vote.

**Decoding:** soft vote → RET specialist mixed at 0.5 → per-product class weights (fitted on OOF) → most likely code allowed for the product.

| Recipe | Honest OOF |
|---|---:|
| **LightGBM + XGBoost** | **0.4080** |
| + CatBoost | 0.4076 |
| + v10 models | 0.4067 |

---

## 6. What we learned

- Validation decides everything. The one time we trusted a better OOF over a train/test mismatch (v3), the public score dropped.
- In this data the customer's situation (BSS) says far more than the network: KPIs and incidents were noise once BSS was in.
- Simple beats learned when models are close: plain soft vote > blend > stacker.
- A good feature in a chart is not a good feature in a model: short-window mixes looked strong as a log-loss proxy and hurt the model.
- Check that every column exists the same way in test before trusting a validation gain.

---

## 7. Reproduce

Runs on the workspace instance (m6i.2xlarge, 8 vCPU, 32 GB); data is read from S3 and never leaves the workspace.

```bash
python -m venv ~/.venvs/odc-hackathon && source ~/.venvs/odc-hackathon/bin/activate
pip install -r requirements.txt
./run_all.sh          # ~6 h, logs in ~/cx-pulse/out/*.log
```

| Step | File | Output (`~/cx-pulse/out/`) | Time |
|---|---|---|---:|
| 1 | `01_eda_t2_lot.ipynb` | `t2_lot_features.parquet` | ~25 min |
| 2 | `02_t2_v5.py` | stage-1 guesses, XGBoost + SMOTE, RET specialist (`models/v5_*`) | ~1 h |
| 3 | `03_t2_v6.py all` | Optuna parameters (`t2_v6_best_params.json`), v6 models | ~2 h 45 |
| 4 | `04_t2_v11.py` | **`submission_t2_v11.csv`** | ~2 h 15 |

Optuna studies live in `out/t2_optuna.db` and saved models in `out/models/`: a rerun reuses them.

```
t2/
├── README.md
├── requirements.txt
├── run_all.sh
├── 01_eda_t2_lot.ipynb
├── 02_t2_v5.py
├── 03_t2_v6.py
├── 04_t2_v11.py
└── experiments/        every other version, labs and EDA notebooks
```

---

## 8. All submissions

| Version | Change | Honest OOF | Public |
|---|---|---:|---:|
| v2 | files + BSS (month before) + earlier contacts, XGBoost + SMOTE | 0.3605 | 0.3642 |
| v3 | `crm_lag`, first 2-stage | 0.3644 | 0.3609 |
| v5 | 2-stage fixed, RET specialist, honest weights | 0.3695 | 0.3696 |
| v6 | Optuna, XGBoost / LightGBM / CatBoost soft vote | ~0.372 | 0.3711 |
| v7 | + family → code model | 0.3720 | 0.3669 |
| v8_cv | + per-product class weights | 0.3728 | 0.3713 |
| v8_full | same, refit on 100 % of train | — | 0.3689 |
| v10_quick | + BSS M / M+1, contacts after the contact | 0.4027 | 0.4046 |
| v10 | same, LightGBM × 3 + XGBoost × 3 | 0.4032 | 0.4078 |
| v11_quick | wider groups, one fast XGBoost | 0.4063 | 0.4057 |
| **v11 (final)** | **LightGBM × 3 + XGBoost × 2** | **0.4080** | **0.4085** |
