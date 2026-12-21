"""T2 v2: files + lot_teams features, greedy ablation (fast XGBoost), final XGBoost, class weights, submission.
Run:  nohup ~/.venvs/odc-hackathon/bin/python -u t2_v2.py > out/t2_v2.log 2>&1 &
"""
import matplotlib
matplotlib.use("Agg")

SEED = 42
N_FOLDS = 5
RARE_MIN = 30
MIX_CODES_N = 8
ABL_LR = 0.1                                   # fast learning rate for the ablation runs
ABLATION_ORDER = ["bss", "rec", "inc", "kpi4"]
USE_SMOTE = True                               # final run only (fold 0 of v1: +0.01 with SMOTE)
SMOTE_TARGET = 1500
XGB_PARAMS = dict(n_estimators=3000, learning_rate=0.06, max_depth=6, min_child_weight=2, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", objective="multi:softprob",
                  eval_metric="mlogloss", early_stopping_rounds=60, n_jobs=8, random_state=SEED)
CAT_PARAMS = {}

def display(x):
    print(x)


import time
from contextlib import closing
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

BUCKET, OWNER = "YOUR-BUCKET", "630013976956"
COMP = "Data/competition/t2_typology/"
s3 = boto3.client("s3", region_name="eu-north-1")
OUT = Path.home() / "cx-pulse" / "out"
OUT.mkdir(parents=True, exist_ok=True)


def read(name, **kw):
    obj = s3.get_object(Bucket=BUCKET, Key=COMP + name, ExpectedBucketOwner=OWNER)
    with closing(obj["Body"]) as body:
        return pd.read_csv(body, **kw)


def code_of(s):
    return s.astype("string").str.split("-").str[0].str.strip()


def wf1(y, p):
    """Weighted F1, as scored: each true code weighted by its support."""
    return f1_score(pd.Series(y).astype(str), pd.Series(p).astype(str), average="weighted", zero_division=0)


plt.rcParams.update({
    "figure.figsize": (12, 4), "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 11,
})
C = ["#ff7900", "#4bb4e6", "#50be87", "#a885d8", "#ffb4e6", "#ffd200", "#595959", "#cd3c14"]

tr = read("train.csv", parse_dates=["creation_date"])
te = read("test.csv", parse_dates=["creation_date"])
ss = read("sample_submission.csv")
tr["code"] = code_of(tr.typologie)
print(f"train {tr.shape} · test {te.shape} · {tr.code.nunique()} codes · {tr.msisdn.nunique():,} train customers")

vc = tr.code.value_counts()
RARE = set(vc[vc < RARE_MIN].index)
tr["y_code"] = tr.code.where(~tr.code.isin(RARE), "RARE")
CLASSES = sorted(tr.y_code.unique())
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}
tr["y"] = tr.y_code.map(CLS_IDX)
MIX_CODES = list(vc.index[:MIX_CODES_N])
print(f"{len(CLASSES)} classes · {len(RARE)} rare codes grouped ({tr.code.isin(RARE).mean():.1%} of train) · mix codes: {MIX_CODES}")

T0 = pd.Timestamp("2025-01-01")


def group_ids(target, labels, by):
    """One float id per row for the group columns in `by` (NaN when a group column is missing)."""
    if not by:
        return np.zeros(len(target)), np.zeros(len(labels))
    def key(df):
        k = df[by[0]].astype("string")
        for c in by[1:]:
            k = k + "|" + df[c].astype("string")
        return k
    f, _ = pd.factorize(pd.concat([key(target), key(labels)], ignore_index=True), use_na_sentinel=True)
    f = f.astype(float)
    f[f < 0] = np.nan
    return f[:len(target)], f[len(target):]


def counts_before(target, labels, days, by=(), codes=()):
    """For each target row: label rows of the same group with creation_date in [t - days, t).
    Returns the count `n` and, for each code in `codes`, how many of them have that code."""
    by = list(by)
    gt, gl = group_ids(target, labels, by)
    kt = gt * 1e10 + (target.creation_date - T0).dt.total_seconds().to_numpy()
    kl = gl * 1e10 + (labels.creation_date - T0).dt.total_seconds().to_numpy()
    ok = ~np.isnan(kl)
    kl = kl[ok]
    order = np.argsort(kl, kind="stable")
    kl = kl[order]
    hi = np.searchsorted(kl, kt, "left")
    lo = np.searchsorted(kl, kt - days * 86400, "left")
    out = {"n": (hi - lo).astype(float)}
    if codes:
        lc = labels.code.to_numpy()[ok][order]
        for c in codes:
            cum = np.r_[0, np.cumsum(lc == c)]
            out[c] = (cum[hi] - cum[lo]).astype(float)
    res = pd.DataFrame(out, index=target.index)
    res[np.isnan(kt)] = np.nan
    return res


both = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
d = both.creation_date
F = pd.DataFrame(index=both.index)
F["is_maxbox"] = (both["product"].astype(str).str.lower() == "maxbox").astype(int)
F["plusieurs_lignes"] = both.plusieurs_lignes.fillna(0).astype(int)
F["site_given"] = both.site_mentionne.notna().astype(int)
F["month"] = d.dt.month
F["hour"] = d.dt.hour
F["minute_of_day"] = d.dt.hour * 60 + d.dt.minute
F["weekday"] = d.dt.dayofweek
F["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
F["dom"] = d.dt.day
F["t_days"] = (d - T0).dt.total_seconds() / 86400

# the customer's earlier contacts (train + test files)
for days in [1, 7, 30, 3650]:
    F[f"cust_prev_{days}d"] = counts_before(both, both, days, ["msisdn"]).n
prev = both[["msisdn", "creation_date"]].drop_duplicates().sort_values(["msisdn", "creation_date"])
prev["t_prev"] = prev.groupby("msisdn").creation_date.shift()
F["cust_days_since_prev"] = (both.merge(prev, on=["msisdn", "creation_date"], how="left").pipe(
    lambda m: (m.creation_date - m.t_prev).dt.total_seconds() / 86400)).to_numpy()

# contact volume just before, same product, and its ratio to the day's average
for hours in [1, 3, 24]:
    F[f"vol_{hours}h"] = counts_before(both, both, hours / 24, ["product"]).n
F["vol_all_1h"] = counts_before(both, both, 1 / 24).n
F["vol_1h_vs_24h"] = F.vol_1h / (F.vol_24h / 24 + 1)

# contacts mentioning the same site before
for days in [1, 7, 30, 3650]:
    F[f"site_prev_{days}d"] = counts_before(both, both, days, ["site_mentionne"]).n

CAT_COLS = ["is_maxbox", "plusieurs_lignes", "site_given", "month", "weekday", "is_weekend"]
print(F.shape)
F.describe().T.round(2)

MIX_SPECS = [(7, []), (3, ["product"]), (7, ["product"]), (30, ["product"]), (3650, ["site_mentionne"])]


def mix_features(target, labels):
    """Recent code mix from `labels` for each row of `target`, excluding the row's own customer."""
    out = {}
    for days, by in MIX_SPECS:
        name = f"mix{days}_" + ("all" if not by else by[0][:4])
        allc = counts_before(target, labels, days, by, MIX_CODES)
        own = counts_before(target, labels, days, ["msisdn"] + by, MIX_CODES)
        cnt = allc - own.fillna(0)
        out[f"{name}_n"] = cnt.n
        for c in MIX_CODES:
            out[f"{name}_{c}"] = cnt[c] / cnt.n.where(cnt.n > 0)
    return pd.DataFrame(out, index=target.index)


TR = both.index[both.split == "train"]
TE = both.index[both.split == "test"]


y = tr.y.to_numpy()
strat = tr.y_code
folds = np.zeros(len(tr), int)
for k, (_, va) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(tr, strat, tr.msisdn)):
    folds[va] = k
print("rows per fold:", np.bincount(folds))
print("classes missing from a training fold:",
      [len(set(range(len(CLASSES))) - set(y[folds != k])) for k in range(N_FOLDS)])
print("customers in two folds:", tr.groupby("msisdn").apply(lambda g: len(set(folds[g.index]))).gt(1).sum())

def build_X(target_idx, label_idx):
    """Label-free features + fold-safe code mix, missing values as -1 (SMOTE needs no NaN)."""
    X = pd.concat([F.loc[target_idx], mix_features(both.loc[target_idx], both.loc[label_idx])], axis=1)
    return X.fillna(-1).astype(float)


def smote(X, y):
    counts = np.bincount(y, minlength=len(CLASSES))
    strategy = {c: SMOTE_TARGET for c in range(len(CLASSES)) if 0 < counts[c] < SMOTE_TARGET}
    if not strategy:
        return X, y
    k = int(max(1, min(5, counts[list(strategy)].min() - 1)))
    cat_idx = [X.columns.get_loc(c) for c in CAT_COLS]
    Xs, ys = SMOTENC(categorical_features=cat_idx, sampling_strategy=strategy, k_neighbors=k,
                     random_state=SEED).fit_resample(X, y)
    return pd.DataFrame(Xs, columns=X.columns), np.asarray(ys)


def fit_xgb(Xf, yf, Xv=None, yv=None, n_estimators=None):
    p = dict(XGB_PARAMS)
    if n_estimators:
        p.update(n_estimators=n_estimators, early_stopping_rounds=None)
    m = XGBClassifier(**p)
    m.fit(Xf, yf, eval_set=[(Xv, yv)] if Xv is not None else None, verbose=False)
    return m


def fit_cat(Xf, yf, Xv=None, yv=None, iterations=None):
    p = dict(CAT_PARAMS)
    if iterations:
        p.update(iterations=iterations, early_stopping_rounds=None)
    m = CatBoostClassifier(class_names=list(range(len(CLASSES))), **p)
    m.fit(Xf, yf, eval_set=(Xv, yv) if Xv is not None else None)
    return m


# codes allowed per product: those seen in train for that product (RARE always allowed)
ALLOWED = {p: np.isin(CLASSES, list(set(g.y_code)) + ["RARE"]) for p, g in tr.groupby("product")}
RARE_I = CLS_IDX.get("RARE")


def decode(P, products):
    """Probabilities -> code: forbid codes never seen for the product, never answer RARE."""
    P = P.copy()
    for p, mask in ALLOWED.items():
        rows = np.asarray(products) == p
        P[np.ix_(rows, ~mask)] = 0
    if RARE_I is not None:
        P[:, RARE_I] = 0
    return np.array(CLASSES)[P.argmax(1)]

# ════════════════════════ v2: lot_teams features, ablation, final XGBoost ════════════════════════
import json as _json
LOG_T0 = time.time()


def log(*a):
    print(f"[{(time.time() - LOG_T0) / 60:6.1f} min]", *a, flush=True)


FILE_COLS = list(F.columns)
lot = pd.read_parquet(OUT / "t2_lot_features.parquet").set_index("contact_id")
L = lot.reindex(both.contact_id.to_numpy())
L.index = both.index
LOT_CATS = ["bss_type_offre", "bss_prgname", "bss_contract_status", "bss_entity_type_name", "bss_localisation"]
for c in LOT_CATS:
    L[c] = pd.factorize(L[c].astype("string"), use_na_sentinel=True)[0]
L["site_known"] = L.site_used.notna().astype(int)
GROUPS = {
    "bss": ["bss_found", "bss_total_usage_data", "bss_flag_30", "bss_type_offre", "bss_prgname", "bss_contract_status",
            "bss_revenu_total", "bss_churn_max", "bss_churn_mobile", "bss_life_time", "bss_entity_type_name",
            "bss_localisation", "bss_data_ratio", "bss_recharge_ratio", "bss_status_changed", "bss_total_recharge", "bss_sos_buy"],
    "rec": ["rec_days_since_prev", "rec_prev_1d", "rec_prev_7d", "rec_prev_site_30d"],
    "inc": ["site_known", "inc_open_now", "inc_started_1d", "inc_started_7d", "inc_started_30d", "inc_major_7d", "inc_minutes_ended_7d"],
    "kpi4": ["thr4_7d", "thr4_vs_base", "delay4_7d", "prb4_7d", "prb4_vs_base", "users4_7d", "cqi4_7d", "drop4_7d", "erab4_7d", "rrc4_7d"],
}
F = pd.concat([F, L[[c for g in GROUPS.values() for c in g]].astype(float)], axis=1)
CAT_ALL = CAT_COLS + LOT_CATS + ["site_known"]
log(f"features: {len(FILE_COLS)} from the files + {sum(map(len, GROUPS.values()))} from lot_teams · classes {len(CLASSES)}")

# fold-safe code mix, computed once per fold
MIX_FIT, MIX_VAL = {}, {}
for k in range(N_FOLDS):
    fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
    MIX_FIT[k] = mix_features(both.loc[TR[fit_i]], both.loc[TR[fit_i]])
    MIX_VAL[k] = mix_features(both.loc[TR[val_i]], both.loc[TR[fit_i]])
log("code mix ready for every fold")


def make_X(idx, mix, cols):
    return pd.concat([F.loc[idx, cols], mix], axis=1).fillna(-1).astype(float)


def smote2(X, y):
    counts = np.bincount(y, minlength=len(CLASSES))
    strategy = {c: SMOTE_TARGET for c in range(len(CLASSES)) if 0 < counts[c] < SMOTE_TARGET}
    if not strategy:
        return X, y
    k = int(max(1, min(5, counts[list(strategy)].min() - 1)))
    cat_idx = [X.columns.get_loc(c) for c in CAT_ALL if c in X.columns]
    Xs, ys = SMOTENC(categorical_features=cat_idx, sampling_strategy=strategy, k_neighbors=k,
                     random_state=SEED).fit_resample(X, y)
    return pd.DataFrame(Xs, columns=X.columns), np.asarray(ys)


def decode_w(P, products, w=None):
    return decode(P * w if w is not None else P, products)


def cv_xgb(cols, use_smote, lr, name):
    t0 = time.time()
    oof = np.zeros((len(tr), len(CLASSES)))
    its, scores = [], []
    for k in range(N_FOLDS):
        fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
        Xf, Xv = make_X(TR[fit_i], MIX_FIT[k], cols), make_X(TR[val_i], MIX_VAL[k], cols)
        yf, yv = y[fit_i], y[val_i]
        if use_smote:
            Xf, yf = smote2(Xf, yf)
        p = dict(XGB_PARAMS, learning_rate=lr)
        if lr > XGB_PARAMS["learning_rate"]:
            p["early_stopping_rounds"] = 30
        m = XGBClassifier(**p).fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
        oof[val_i] = m.predict_proba(Xv)
        its.append(m.best_iteration + 1)
        scores.append(wf1(tr.code.iloc[val_i], decode(oof[val_i], tr["product"].iloc[val_i])))
        log(f"  {name} · fold {k}: wF1 {scores[-1]:.4f} · {its[-1]} trees · {(time.time() - t0) / 60:.1f} min")
    return {"oof": oof, "scores": np.array(scores), "iters": its, "minutes": (time.time() - t0) / 60}


# ── ablation: fast XGBoost, no SMOTE, add one group at a time, keep it only if it beats the noise ──
rows = []
current = list(FILE_COLS)
ref = cv_xgb(current, False, ABL_LR, "files only")
rows.append({"step": "files only", "wF1": ref["scores"].mean(), "± std": ref["scores"].std(), "gain": np.nan,
             "± noise": np.nan, "folds won": np.nan, "verdict": "base", "minutes": ref["minutes"]})
log(f"files only: {ref['scores'].mean():.4f}")
for g in ABLATION_ORDER:
    r = cv_xgb(current + GROUPS[g], False, ABL_LR, f"+ {g}")
    d = r["scores"] - ref["scores"]
    noise = d.std(ddof=1) / np.sqrt(len(d))
    keep = d.mean() > noise and (d > 0).sum() >= N_FOLDS - 1
    rows.append({"step": f"+ {g}", "wF1": r["scores"].mean(), "± std": r["scores"].std(), "gain": d.mean(),
                 "± noise": noise, "folds won": int((d > 0).sum()), "verdict": "KEEP" if keep else "noise",
                 "minutes": r["minutes"]})
    log(f"+ {g}: {r['scores'].mean():.4f} · gain {d.mean():+.4f} ± {noise:.4f} · {(d > 0).sum()}/{N_FOLDS} folds → {'KEEP' if keep else 'noise'}")
    if keep:
        current, ref = current + GROUPS[g], r
abl = pd.DataFrame(rows)
abl.to_csv(OUT / "t2_v2_ablation.csv", index=False)
log("ablation:\n" + abl.round(4).to_string(index=False))
FINAL_COLS = current
log(f"final feature set: {len(FINAL_COLS)} label-free + {len(MIX_FIT[0].columns)} code-mix columns")

# ── final cross-validation: XGBoost on the kept features (SMOTE as set) ──
fin = cv_xgb(FINAL_COLS, USE_SMOTE, XGB_PARAMS["learning_rate"], "final" + (" + SMOTE" if USE_SMOTE else ""))
log(f"final OOF wF1: {fin['scores'].mean():.4f} ± {fin['scores'].std():.4f}")
prod = tr["product"].to_numpy()
P = fin["oof"]
plain = wf1(tr.code, decode(P, prod))

# ── one weight per class, tuned on the out-of-fold probabilities ──
w = np.ones(len(CLASSES))
best = plain
order = [CLS_IDX[c] for c in vc.index if c in CLS_IDX][:20]
for _ in range(2):
    for c in order:
        for f in [0.5, 0.7, 0.85, 1.15, 1.3, 1.6, 2.0]:
            w2 = w.copy()
            w2[c] *= f
            s = wf1(tr.code, decode_w(P, prod, w2))
            if s > best + 1e-4:
                best, w = s, w2
USE_W = best - plain > 0.003
fold_plain = [wf1(tr.code[folds == k], decode(P[folds == k], prod[folds == k])) for k in range(N_FOLDS)]
fold_w = [wf1(tr.code[folds == k], decode_w(P[folds == k], prod[folds == k], w)) for k in range(N_FOLDS)]
log(f"class weights: {plain:.4f} → {best:.4f} (folds won {sum(a > b for a, b in zip(fold_w, fold_plain))}/{N_FOLDS}) → {'USED' if USE_W else 'not used'}")

# ── final model on all train, test predictions, submission ──
t0 = time.time()
mix_full = mix_features(both.loc[TR], both.loc[TR])
mix_test = mix_features(both.loc[TE], both.loc[TR])
X_full, X_test = make_X(TR, mix_full, FINAL_COLS), make_X(TE, mix_test, FINAL_COLS)
Xs, ys = smote2(X_full, y) if USE_SMOTE else (X_full, y)
n_trees = int(np.mean(fin["iters"]) * 1.1)
m = XGBClassifier(**dict(XGB_PARAMS, n_estimators=n_trees, early_stopping_rounds=None)).fit(Xs, ys, verbose=False)
P_test = m.predict_proba(X_test)
log(f"final model: {n_trees} trees on {len(ys):,} rows · {(time.time() - t0) / 60:.1f} min")

sub = pd.DataFrame({"contact_id": te.contact_id.to_numpy(),
                    "typologie": decode_w(P_test, te["product"].to_numpy(), w if USE_W else None)})
sub = ss[["contact_id"]].merge(sub, on="contact_id", how="left")
assert len(sub) == len(ss) and sub.typologie.notna().all() and not sub.contact_id.duplicated().any()
sub.to_csv(OUT / "submission_t2_v2.csv", index=False)
np.save(OUT / "t2_v2_oof.npy", P)
np.save(OUT / "t2_v2_test.npy", P_test)
np.save(OUT / "t2_v2_class_weights.npy", w)
pd.Series(m.feature_importances_, index=X_full.columns).sort_values(ascending=False).to_csv(OUT / "t2_v2_importance.csv")
_json.dump({"ablation": rows, "final_cols": FINAL_COLS, "final_oof_wf1": float(fin["scores"].mean()),
            "final_oof_std": float(fin["scores"].std()), "plain": plain, "with_weights": best, "weights_used": bool(USE_W),
            "use_smote": USE_SMOTE, "n_trees": n_trees, "classes": CLASSES},
           open(OUT / "t2_v2_results.json", "w"), indent=1, default=float)
log(f"DONE · {OUT / 'submission_t2_v2.csv'} · test code shares: "
    + ", ".join(f"{c} {v:.1%}" for c, v in sub.typologie.value_counts(normalize=True).head(6).items()))
