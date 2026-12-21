"""T2 v3 (built on v2): files + lot_teams features, greedy ablation (fast XGBoost), final XGBoost, class weights, submission.
Run:  nohup ~/.venvs/odc-hackathon/bin/python -u t2_v7.py > out/t2_v7.log 2>&1 &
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


# ════════════════════════ v3: crm_lag, complaint/question history, 2-stage, final run ════════════════════════
import duckdb

BASE_COLS = FILE_COLS + GROUPS["bss"] + GROUPS["rec"]          # the v2 feature set (0.3605 OOF, 0.3642 LB)
log(f"v3 · base = v2 set: {len(BASE_COLS)} features")

# ── step 1: crm_lag ─ mois_crm filed in a later month than the call ──
cm = both.creation_date.dt.year * 100 + both.creation_date.dt.month
F["crm_lag"] = (both.mois_crm.astype(int) != cm).astype(int)
G_CRM = ["crm_lag"]
log(f"step 1 · crm_lag = 1 on {F.loc[TR, 'crm_lag'].mean():.1%} of train, {F.loc[TE, 'crm_lag'].mean():.1%} of test")

# ── step 2: earlier contacts that are NOT in T2 (information, purchase, account...) vs T2 complaints ──
con = duckdb.connect()
for s in ["LOAD httpfs", "LOAD aws", "CREATE OR REPLACE SECRET s (TYPE s3, PROVIDER credential_chain, REGION 'eu-north-1')"]:
    con.execute(s)
R = con.execute("select contact_id, msisdn, creation_date from read_csv_auto("
                "'s3://YOUR-BUCKET/Data/lot_teams/reclamations/*.csv', union_by_name=true)").df()
R["creation_date"] = pd.to_datetime(R.creation_date).astype("datetime64[ns]")
both["creation_date"] = both.creation_date.astype("datetime64[ns]")
R = R.drop_duplicates("contact_id")
R["is_t2"] = R.contact_id.isin(set(both.contact_id)).astype(int)
log(f"step 2 · reclamations: {len(R):,} contacts, {R.is_t2.mean():.1%} are T2 contacts")

T0V3 = pd.Timestamp("2020-01-01")
cust_codes = pd.Index(pd.unique(pd.concat([R.msisdn, both.msisdn])))


def _key(msisdn, t):
    return cust_codes.get_indexer(msisdn).astype(np.int64) * 10**10 + ((t - T0V3).dt.total_seconds()).astype(np.int64)


def count_before(src, days):
    """Contacts of `src` from the same customer in [t - days, t), for every row of `both`."""
    s = np.sort(_key(src.msisdn, src.creation_date).to_numpy())
    hi = _key(both.msisdn, both.creation_date).to_numpy()
    lo = hi - int(days * 86400)
    return np.searchsorted(s, hi, side="left") - np.searchsorted(s, lo, side="left")


NT = R[R.is_t2 == 0]
for d in [1, 7, 30, 365]:
    F[f"nt2_prev_{d}d"] = count_before(NT, d)
    F[f"t2_prev_{d}d"] = count_before(R[R.is_t2 == 1], d)
F["nt2_share_30d"] = F.nt2_prev_30d / (F.nt2_prev_30d + F.t2_prev_30d).where(lambda v: v > 0)
tgt = both[["msisdn", "creation_date"]].assign(_i=both.index).sort_values("creation_date")
for name, src in [("last", R), ("last_nt2", NT)]:
    m = pd.merge_asof(tgt, src[["msisdn", "creation_date", "is_t2"]].rename(columns={"creation_date": "t_prev"}).sort_values("t_prev"),
                      left_on="creation_date", right_on="t_prev", by="msisdn", direction="backward",
                      allow_exact_matches=False).set_index("_i").sort_index()
    F[f"{name}_gap_d"] = (m.creation_date - m.t_prev).dt.total_seconds().to_numpy() / 86400
    if name == "last":
        F["last_is_t2"] = m.is_t2.to_numpy()
G_HIST = [c for c in F.columns if c.startswith(("nt2_", "t2_prev_", "last_"))]
log(f"step 2 · {len(G_HIST)} features · last earlier contact is a T2 complaint: {np.nanmean(F.loc[TR, 'last_is_t2']):.1%} (train), "
    f"{np.nanmean(F.loc[TE, 'last_is_t2']):.1%} (test)")

# ════════════════════════ v5 + v6: clean 2-stage, fold-averaged test predictions, RET specialist, honest class weights ════════════════════════
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

MODELS = OUT / "models"
MODELS.mkdir(exist_ok=True)
MIX_TE = {}
for k in range(N_FOLDS):
    MIX_TE[k] = mix_features(both.loc[TE], both.loc[TR[np.where(folds != k)[0]]])
log("v5 · test code mix ready for every fold (same labels as each fold model)")


TEST_FOLD = pd.Series(np.random.default_rng(SEED).integers(0, N_FOLDS, te.msisdn.nunique()), index=te.msisdn.unique()).reindex(te.msisdn).to_numpy()


def run_cv(cols, name, use_smote, lr, label=None, train_mask=None, n_cls=None, test_mode="avg"):
    """5 grouped folds. OOF on every validation row. Test: 'avg' = mean of the 5 fold models,
    'assign' = each test customer predicted by ONE fold model (same distribution as the OOF rows)."""
    label = y if label is None else label
    n_cls = len(CLASSES) if n_cls is None else n_cls
    oof, test = np.zeros((len(tr), n_cls)), np.zeros((len(TE), n_cls))
    t0 = time.time()
    for k in range(N_FOLDS):
        fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
        fit_t = fit_i if train_mask is None else fit_i[train_mask[fit_i]]
        val_t = val_i if train_mask is None else val_i[train_mask[val_i]]
        Xf_all = make_X(TR[fit_i], MIX_FIT[k], cols)
        Xv_all = make_X(TR[val_i], MIX_VAL[k], cols)
        Xt = make_X(TE, MIX_TE[k], cols)
        Xf, yf = Xf_all.loc[TR[fit_t]], label[fit_t]
        Xv, yv = Xv_all.loc[TR[val_t]], label[val_t]
        if use_smote:
            Xf, yf = smote2(Xf, yf)
        m = XGBClassifier(**dict(XGB_PARAMS, learning_rate=lr)).fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
        oof[val_i] = m.predict_proba(Xv_all)
        if test_mode == "avg":
            test += m.predict_proba(Xt) / N_FOLDS
        else:
            tk = TEST_FOLD == k
            test[tk] = m.predict_proba(Xt[tk])
        log(f"  {name} · fold {k}: {m.best_iteration + 1} trees · {(time.time() - t0) / 60:.1f} min")
    return oof, test


prod_tr, prod_te = tr["product"].to_numpy(), te["product"].to_numpy()
codes_tr = tr.code.to_numpy()
score = lambda P, idx=slice(None), w=None: wf1(codes_tr[idx], decode_w(P[idx], prod_tr[idx], w))

# ── stage 1 (v2 feature set, no SMOTE) → OOF + fold-averaged test: same models on both sides ──
if (MODELS / "v5_stage1_oof.npy").exists():
    S1_oof, S1_test = np.load(MODELS / "v5_stage1_oof.npy"), np.load(MODELS / "v5_stage1_test.npy")
    log("stage 1 loaded from v5")
else:
    S1_oof, S1_test = run_cv(BASE_COLS, "stage 1", False, 0.06, test_mode="assign")
    np.save(MODELS / "v5_stage1_oof.npy", S1_oof)
    np.save(MODELS / "v5_stage1_test.npy", S1_test)
log(f"stage 1 OOF wF1 (plain): {score(S1_oof):.4f}")

P1 = np.zeros((len(both), len(CLASSES)))
P1[TR] = S1_oof
P1[TE] = S1_test
TOPK = [CLS_IDX[c] for c in vc.index if c in CLS_IDX][:12]
fam_of = np.array([c[:3] for c in CLASSES])
S1 = pd.DataFrame({f"p_{CLASSES[i]}": P1[:, i] for i in TOPK}, index=both.index)
for fm in ["RET", "REC", "RES"]:
    S1[f"p_{fm}"] = P1[:, fam_of == fm].sum(1)
o = both.sort_values(["msisdn", "creation_date"]).index
g = both.loc[o, "msisdn"]
same_t = both.loc[o, "creation_date"]
S2 = pd.DataFrame(index=both.index)
for lag in [1, 2]:
    prev = S1.loc[o].groupby(g.to_numpy()).shift(lag)
    gap = (same_t - same_t.groupby(g.to_numpy()).shift(lag)).dt.total_seconds() / 86400
    prev[gap <= 0] = np.nan
    cols = list(S1.columns) if lag == 1 else ["p_RET", "p_REC", "p_RES"]
    S2[[f"prev{lag}_{c}" for c in cols]] = prev[cols].set_axis(o).reindex(both.index).to_numpy()
    S2[f"prev{lag}_gap_d"] = gap.where(gap > 0).set_axis(o).reindex(both.index).to_numpy()
fam_cols = ["p_RET", "p_REC", "p_RES"]
x = S1.loc[o, fam_cols].copy()
x["t"] = same_t.to_numpy()
x["g"] = g.to_numpy()
roll = x.set_index("t").groupby("g")[fam_cols].rolling("7D", closed="left").mean().reset_index(level=0, drop=True)
S2[[f"prev7d_mean_{c}" for c in fam_cols]] = roll.set_axis(o).reindex(both.index).to_numpy()
for c in S2:
    F[c] = S2[c]
G_STACK = list(S2.columns)
adv = cross_val_score(HistGradientBoostingClassifier(max_iter=200), F[G_STACK].fillna(-1), both.split.eq("test").astype(int),
                      cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="roc_auc").mean()
log(f"2-stage features rebuilt · adversarial AUC train vs test: {adv:.3f} (v3 had 0.564; ~0.50 = clean)")
if adv > 0.56:
    log("2-stage features still differ between train and test → DROPPED from v5")
    G_STACK = []

# ════════════════════════ v6: Optuna + model zoo + ensemble (soft voting / blend / LR master) ════════════════════════
import sys
import warnings
import optuna
import lightgbm as lgb
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"          # all | ensemble
N_TRIALS_XGB, N_TRIALS_LGB = 20, 25
SEEDS = [42, 43, 44]
RUN_CAT = True
FAST_LR, FINAL_LR = 0.1, 0.05
K_CLS = len(CLASSES)
prod_tr, prod_te = tr["product"].to_numpy(), te["product"].to_numpy()
codes_tr = tr.code.to_numpy()

FINAL_COLS = BASE_COLS + G_CRM + G_STACK
FOLD = []
for k in range(N_FOLDS):
    fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
    FOLD.append({"fit": fit_i, "val": val_i,
                 "Xf": make_X(TR[fit_i], MIX_FIT[k], FINAL_COLS).to_numpy(np.float32),
                 "Xv": make_X(TR[val_i], MIX_VAL[k], FINAL_COLS).to_numpy(np.float32),
                 "Xt": make_X(TE, MIX_TE[k], FINAL_COLS).to_numpy(np.float32)})
log(f"v6 · {FOLD[0]['Xf'].shape[1]} columns · fold matrices cached")


def make_model(kind, params, lr, seed):
    if kind == "xgb":
        p = dict(XGB_PARAMS, learning_rate=lr, random_state=seed, early_stopping_rounds=30 if lr >= FAST_LR else 60)
        p.update(params)
        return XGBClassifier(**p)
    if kind == "lgb":
        p = dict(objective="multiclass", n_estimators=4000, learning_rate=lr, subsample_freq=1, n_jobs=8, verbose=-1, random_state=seed)
        p.update(params)
        return lgb.LGBMClassifier(**p)
    if kind == "cat":
        return CatBoostClassifier(iterations=3000, learning_rate=0.08, depth=6, l2_leaf_reg=5, loss_function="MultiClass",
                                  early_stopping_rounds=100, thread_count=8, random_seed=seed, verbose=0)
    if kind == "et":
        return ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_features=0.3, n_jobs=8, random_state=seed)
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=400, tol=1e-3))
    raise ValueError(kind)


def fit(kind, m, Xf, yf, Xv, yv, lr):
    if kind == "xgb":
        m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
    elif kind == "lgb":
        m.fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(30 if lr >= FAST_LR else 80, verbose=False)])
    elif kind == "cat":
        m.fit(Xf, yf, eval_set=(Xv, yv))
    else:
        m.fit(Xf, yf)
    return m


def mlogloss(yv, P):
    return -np.log(np.clip(P[np.arange(len(yv)), yv], 1e-12, None)).mean()


# ════════════════════════ v11: wider after-call features (BSS M, M+1, M+2 · contacts 3 h → 90 d) + CatBoost ════════════════════════
best = _json.load(open(OUT / "t2_v6_best_params.json"))
LOT = "s3://YOUR-BUCKET/Data/lot_teams/"
NUM = ["life_time", "flag_30", "churn_max", "churn_mobile", "usage_voix", "total_contacts", "total_usage_data", "total_option",
       "total_sos", "total_bonus", "total_forfait", "revenu_total", "total_recharge", "contrat_change",
       "montant_achat_sos_data", "montant_achat_sos_voix", "montant_achat_sos_2en1",
       "montant_remb_sos_data", "montant_remb_sos_voix", "montant_remb_sos_2en1"]
CATS = ["contract_status", "type_offre", "offer_name", "prgname"]
con.register("ids", pd.DataFrame({"msisdn": both.msisdn.unique()}))
bss = con.execute(f"select b.month, b.msisdn, {', '.join('b.' + c for c in CATS + NUM)} "
                  f"from read_csv_auto('{LOT}bss/bss_*_2026.csv', union_by_name=true) b join ids using (msisdn)").df()
bss["mnum"] = (bss.month // 100) * 12 + bss.month % 100
bss = bss.drop_duplicates(["msisdn", "mnum"])
for c in NUM:
    bss[c] = pd.to_numeric(bss[c], errors="coerce")
for c in CATS:
    bss[c] = bss[c].astype("string")
cm = (both.creation_date.dt.year * 12 + both.creation_date.dt.month).astype("int64")
NEW = []
M = {}
for off in [-1, 0, 1, 2]:
    M[off] = pd.DataFrame({"msisdn": both.msisdn.to_numpy(), "mnum": (cm + off).to_numpy()}).merge(bss, on=["msisdn", "mnum"], how="left")
STATUS = {"a": 0, "s": 1, "d": 2}
for off in [0, 1, 2]:
    t = f"b{off}"
    m, p = M[off], M[off - 1]
    F[f"{t}_found"] = m.month.notna().astype(int).to_numpy()
    F[f"{t}_status"] = m.contract_status.map(STATUS).astype(float).to_numpy()
    NEW += [f"{t}_found", f"{t}_status"]
    for c in NUM:
        F[f"{t}_{c}"] = m[c].to_numpy()
        NEW.append(f"{t}_{c}")
    for c in ["total_recharge", "total_usage_data", "usage_voix", "total_sos", "total_contacts", "revenu_total"]:
        F[f"{t}_d_{c}"] = ((m[c] + 1) / (p[c] + 1)).to_numpy()
        NEW.append(f"{t}_d_{c}")
    for c in CATS:
        F[f"{t}_chg_{c}"] = (m[c] != p[c]).astype(float).where(m[c].notna() & p[c].notna()).to_numpy()
        NEW.append(f"{t}_chg_{c}")
# day of the month: how much of month M lies after the call
F["day_frac"] = (both.creation_date.dt.day / both.creation_date.dt.days_in_month).to_numpy()
NEW.append("day_frac")

R2 = con.execute(f"select contact_id, msisdn, creation_date from read_csv_auto('{LOT}reclamations/*.csv', union_by_name=true)").df()
R2 = R2.drop_duplicates("contact_id")
R2["creation_date"] = pd.to_datetime(R2.creation_date).astype("datetime64[ns]")
R2["is_t2"] = R2.contact_id.isin(set(both.contact_id)).astype(int)


def count_after(src, days):
    s = np.sort(_key(src.msisdn, src.creation_date).to_numpy())
    lo = _key(both.msisdn, both.creation_date).to_numpy()
    return np.searchsorted(s, lo + int(days * 86400), side="right") - np.searchsorted(s, lo, side="right")


for d, tag in [(0.125, "3h"), (1, "1d"), (7, "7d"), (30, "30d"), (90, "90d")]:
    for name, src in [("all", R2), ("t2", R2[R2.is_t2 == 1]), ("nt2", R2[R2.is_t2 == 0])]:
        F[f"f_{name}_{tag}"] = count_after(src, d)
        NEW.append(f"f_{name}_{tag}")
tgt = both[["msisdn", "creation_date"]].assign(_i=both.index).sort_values("creation_date")
for name, src in [("next", R2), ("next_t2", R2[R2.is_t2 == 1]), ("next_nt2", R2[R2.is_t2 == 0])]:
    nx = pd.merge_asof(tgt, src[["msisdn", "creation_date"]].rename(columns={"creation_date": "t_n"}).sort_values("t_n"),
                       left_on="creation_date", right_on="t_n", by="msisdn", direction="forward",
                       allow_exact_matches=False).set_index("_i").sort_index()
    F[f"{name}_gap_d"] = ((nx.t_n - nx.creation_date).dt.total_seconds() / 86400).to_numpy()
    NEW.append(f"{name}_gap_d")

# guard: drop any column that is much more present in train than in test (like the hidden next-contact family)
cov = pd.DataFrame({"train": F.loc[TR, NEW].notna().mean(), "test": F.loc[TE, NEW].notna().mean()})
bad = cov.index[(cov.train - cov.test).abs() > 0.05].tolist()
NEW = [c for c in NEW if c not in bad]
log(f"v11 · {len(NEW)} after-call columns · dropped for train/test coverage gap: {bad}")
log("coverage: " + ", ".join(f"{c} {cov.loc[c, 'train']:.0%}/{cov.loc[c, 'test']:.0%}" for c in ["b0_status", "b1_status", "b2_status"]))


# ════════════════════════ v12 (legal): 2-stage over ALL earlier T2 calls + typology of earlier non-T2 contacts ════════════════════════
V11_NEW = NEW
L = []
# 1) every earlier T2 call of the customer (strictly before creation_date), stage-1 guesses
o = both.sort_values(["msisdn", "creation_date"]).index.to_numpy()
gid = both.loc[o, "msisdn"].to_numpy()
tt = ((both.loc[o, "creation_date"] - T0V3).dt.total_seconds() / 86400).to_numpy()
cols1 = list(S1.columns)
V = S1.loc[o, cols1].to_numpy()
K1 = len(cols1)
EW, MEAN, P2 = np.full((len(o), K1), np.nan), np.full((len(o), K1), np.nan), np.full((len(o), K1), np.nan)
NPREV, CONS, ENT = np.zeros(len(o)), np.full(len(o), np.nan), np.full(len(o), np.nan)
code_cols = [i for i, c in enumerate(cols1) if c not in ("p_RET", "p_REC", "p_RES")]
start = 0
for i in range(1, len(o) + 1):
    if i == len(o) or gid[i] != gid[start]:
        for j in range(start, i):
            prev = [k for k in range(start, j) if tt[k] < tt[j]]
            if not prev:
                continue
            pv = V[prev]
            w = 0.5 ** ((tt[j] - tt[prev]) / 30.0)
            EW[j] = (pv * w[:, None]).sum(0) / w.sum()
            MEAN[j] = pv.mean(0)
            NPREV[j] = len(prev)
            if len(prev) >= 2:
                P2[j] = V[prev[-2]]
                am = pv[:, code_cols].argmax(1)
                CONS[j] = (am == am[-1]).mean()
            m = MEAN[j][code_cols]
            m = m / max(m.sum(), 1e-9)
            ENT[j] = -(m * np.log(np.clip(m, 1e-9, 1))).sum()
        start = i
for name, A in [("hist_ew", EW), ("hist_mean", MEAN), ("prev2full", P2)]:
    for c_i, c in enumerate(cols1):
        F[f"{name}_{c}"] = pd.Series(A[:, c_i], index=o).reindex(both.index).to_numpy()
        L.append(f"{name}_{c}")
for name, A in [("hist_n_t2", NPREV), ("hist_consistency", CONS), ("hist_entropy", ENT)]:
    F[name] = pd.Series(A, index=o).reindex(both.index).to_numpy()
    L.append(name)
log(f"v12 · 2-stage over all earlier calls: {len(L)} columns · rows with ≥ 1 earlier T2 call: "
    f"train {(F.loc[TR, 'hist_n_t2'] > 0).mean():.1%} · test {(F.loc[TE, 'hist_n_t2'] > 0).mean():.1%} · "
    f"≥ 2: train {(F.loc[TR, 'hist_n_t2'] > 1).mean():.1%} · test {(F.loc[TE, 'hist_n_t2'] > 1).mean():.1%}")

# 2) typology of earlier NON-T2 contacts (information, purchase, administrative…)
R3 = con.execute(f"select contact_id, msisdn, creation_date, typologie, type_reclamation "
                 f"from read_csv_auto('{LOT}reclamations/*.csv', union_by_name=true)").df().drop_duplicates("contact_id")
R3["creation_date"] = pd.to_datetime(R3.creation_date).astype("datetime64[ns]")
R3 = R3[~R3.contact_id.isin(set(both.contact_id))].copy()
R3["code"] = R3.typologie.astype("string").str.split("-").str[0].str.strip()
cust_tr, cust_te = set(both.loc[TR, "msisdn"]), set(both.loc[TE, "msisdn"])
fill_tr = R3[R3.msisdn.isin(cust_tr)].code.notna().mean()
fill_te = R3[R3.msisdn.isin(cust_te)].code.notna().mean()
log(f"v12 · earlier non-T2 contacts: {len(R3):,} · typology filled: train customers {fill_tr:.1%} · test customers {fill_te:.1%}")
L2 = []
if abs(fill_tr - fill_te) < 0.05 and fill_te > 0.2:
    TOPC = R3.code.value_counts().index[:25].tolist()
    R3["cid"] = R3.code.map({c: i for i, c in enumerate(TOPC)}).fillna(len(TOPC)).where(R3.code.notna())
    R3["tr_fam"] = R3.type_reclamation.astype("string").str[:4].map(
        {f: i for i, f in enumerate(R3.type_reclamation.astype("string").str[:4].value_counts().index[:8])})
    tgt = both[["msisdn", "creation_date"]].assign(_i=both.index).sort_values("creation_date")
    for lag_name, src in [("nt2_last", R3)]:
        m = pd.merge_asof(tgt, src[["msisdn", "creation_date", "cid", "tr_fam"]].rename(columns={"creation_date": "t_p"}).sort_values("t_p"),
                          left_on="creation_date", right_on="t_p", by="msisdn", direction="backward",
                          allow_exact_matches=False).set_index("_i").sort_index()
        F[f"{lag_name}_code"] = m.cid.to_numpy()
        F[f"{lag_name}_fam"] = m.tr_fam.astype(float).to_numpy()
        F[f"{lag_name}_gap_d"] = ((m.creation_date - m.t_p).dt.total_seconds() / 86400).to_numpy()
        L2 += [f"{lag_name}_code", f"{lag_name}_fam", f"{lag_name}_gap_d"]
    # counts of each frequent non-T2 code in the 30 days before
    for c in TOPC[:10]:
        F[f"nt2_30d_{c}"] = count_before(R3[R3.code == c], 30)
        L2.append(f"nt2_30d_{c}")
    cov = pd.DataFrame({"tr": F.loc[TR, L2].notna().mean(), "te": F.loc[TE, L2].notna().mean()})
    log("v12 · non-T2 typology columns: " + ", ".join(f"{c} {cov.loc[c, 'tr']:.0%}/{cov.loc[c, 'te']:.0%}" for c in L2[:3]))
else:
    log("v12 · non-T2 typology NOT used: filled very differently for train and test customers (or almost empty)")
NEW12 = L + L2
cov = pd.DataFrame({"tr": F.loc[TR, NEW12].notna().mean(), "te": F.loc[TE, NEW12].notna().mean()})
bad = cov.index[(cov.tr - cov.te).abs() > 0.05].tolist()
NEW12 = [c for c in NEW12 if c not in bad]
log(f"v12 · {len(NEW12)} legal columns · dropped for coverage gap: {bad}")
adv = cross_val_score(HistGradientBoostingClassifier(max_iter=200), F[NEW12].fillna(-1), both.split.eq("test").astype(int),
                      cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="roc_auc").mean()
log(f"v12 · adversarial AUC train vs test on the new columns: {adv:.3f} (~0.50 = same distribution)")


def run12(name, cols):
    f_oof, f_te = MODELS / f"v12_{name}_oof.npy", MODELS / f"v12_{name}_test.npy"
    if f_oof.exists() and f_te.exists():
        return np.load(f_oof), np.load(f_te)
    oof, test, t0 = np.zeros((len(tr), K_CLS)), np.zeros((len(TE), K_CLS)), time.time()
    for k in range(N_FOLDS):
        fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
        Xf = make_X(TR[fit_i], MIX_FIT[k], cols).to_numpy(np.float32)
        Xv = make_X(TR[val_i], MIX_VAL[k], cols).to_numpy(np.float32)
        Xt = make_X(TE, MIX_TE[k], cols).to_numpy(np.float32)
        m = fit("xgb", make_model("xgb", best["xgb"], FAST_LR, SEED), Xf, y[fit_i], Xv, y[val_i], FAST_LR)
        oof[val_i] = m.predict_proba(Xv)
        test += m.predict_proba(Xt) / N_FOLDS
    np.save(f_oof, oof)
    np.save(f_te, test)
    log(f"  {name:28s} OOF wF1 {wf1(codes_tr, decode(oof, prod_tr)):.4f} · log-loss {mlogloss(y, oof):.4f} · {(time.time() - t0) / 60:.1f} min")
    return oof, test


PRODS = list(np.unique(prod_tr))
TOP_P = {p: [CLS_IDX[c] for c in tr.loc[prod_tr == p, "code"].value_counts().index if c in CLS_IDX][:12] for p in PRODS}
TOP_G = [CLS_IDX[c] for c in vc.index if c in CLS_IDX][:15]


def decode_pp(P, prod, W):
    Q = P.copy()
    for p, w in W.items():
        Q[prod == p] *= w
    return decode(Q, prod)


def fit_w(P, idx, per_product):
    W = {p: np.ones(K_CLS) for p in PRODS}
    sc = lambda W_: wf1(codes_tr[idx], decode_pp(P[idx], prod_tr[idx], W_))
    best_s = sc(W)
    for _ in range(2):
        for p in (PRODS if per_product else [None]):
            for c in (TOP_P[p] if per_product else TOP_G):
                for f in [0.6, 0.8, 1.25, 1.6]:
                    W2 = {q: w.copy() for q, w in W.items()}
                    for q in ([p] if per_product else PRODS):
                        W2[q][c] *= f
                    s = sc(W2)
                    if s > best_s + 1e-4:
                        best_s, W = s, W2
    return W


def honest(P, per_product):
    pred = np.empty(len(tr), dtype=object)
    for k in range(N_FOLDS):
        vi = folds == k
        pred[vi] = decode_pp(P[vi], prod_tr[vi], fit_w(P, folds != k, per_product))
    return wf1(codes_tr, pred), [wf1(codes_tr[folds == k], pred[folds == k]) for k in range(N_FOLDS)]


Q_oof, Q_test = np.load(MODELS / "v5_spec_oof.npy"), np.load(MODELS / "v5_spec_test.npy")
RET_IDX = [i for i, c in enumerate(CLASSES) if c.startswith("RET")]
TI = [CLS_IDX[c] for c in ["RET632", "RET634", "RET633"]]
OTH = [i for i in RET_IDX if i not in TI]


def combine(P, Q, a):
    P = P.copy()
    pR = np.maximum(P[:, RET_IDX].sum(1), 1e-12)
    q = a * Q + (1 - a) * (np.c_[P[:, TI], P[:, OTH].sum(1)] / pR[:, None])
    oth = np.maximum(P[:, OTH].sum(1), 1e-12)
    P[:, TI] = q[:, :3] * pR[:, None]
    P[:, OTH] *= (q[:, 3] * pR / oth)[:, None]
    return P


Q_oof, Q_test = np.load(MODELS / "v5_spec_oof.npy"), np.load(MODELS / "v5_spec_test.npy")
RET_IDX = [i for i, c in enumerate(CLASSES) if c.startswith("RET")]
TI = [CLS_IDX[c] for c in ["RET632", "RET634", "RET633"]]
OTH = [i for i in RET_IDX if i not in TI]


def combine(P, Q, a):
    P = P.copy()
    pR = np.maximum(P[:, RET_IDX].sum(1), 1e-12)
    q = a * Q + (1 - a) * (np.c_[P[:, TI], P[:, OTH].sum(1)] / pR[:, None])
    oth = np.maximum(P[:, OTH].sum(1), 1e-12)
    P[:, TI] = q[:, :3] * pR[:, None]
    P[:, OTH] *= (q[:, 3] * pR / oth)[:, None]
    return P




def finish(Po, Pt, name):
    Po, Pt = combine(Po, Q_oof, 0.5), combine(Pt, Q_test, 0.5)
    hs, hf = honest(Po, True)
    W = fit_w(Po, slice(None), True)
    sub = pd.DataFrame({"contact_id": te.contact_id.to_numpy(), "typologie": decode_pp(Pt, prod_te, W)})
    sub = ss[["contact_id"]].merge(sub, on="contact_id", how="left")
    assert len(sub) == len(ss) and sub.typologie.notna().all() and not sub.contact_id.duplicated().any()
    sub.to_csv(OUT / name, index=False)
    pt = sub.typologie.value_counts(normalize=True)
    log(f"{name} · plain {wf1(codes_tr, decode(Po, prod_tr)):.4f} · HONEST {hs:.4f} [{' '.join(f'{s:.4f}' for s in hf)}] · "
        "test shares: " + ", ".join(f"{c} {pt.get(c, 0):.1%}" for c in vc.index[:4]))
    return hs




# ════════════════════════ v13: reverse 2-stage — guesses of the customer's NEXT T2 calls (dated after creation_date) ════════════════════════
R13 = []
same_t = both.loc[o, "creation_date"]
g13 = both.loc[o, "msisdn"].to_numpy()
for lead in [1, 2]:
    nxt = S1.loc[o].groupby(g13).shift(-lead)
    gap = (same_t.groupby(g13).shift(-lead) - same_t).dt.total_seconds() / 86400
    nxt[gap <= 0] = np.nan
    cols = list(S1.columns) if lead == 1 else ["p_RET", "p_REC", "p_RES"]
    for c in cols:
        F[f"next{lead}_{c}"] = nxt[c].set_axis(o).reindex(both.index).to_numpy()
        R13.append(f"next{lead}_{c}")
    F[f"next{lead}_t2_gap_d"] = gap.where(gap > 0).set_axis(o).reindex(both.index).to_numpy()
    R13.append(f"next{lead}_t2_gap_d")
# mean guess over every OTHER T2 call of the customer (past + future)
Sv = S1.loc[o].to_numpy()
tot = pd.DataFrame(Sv).groupby(g13).transform("sum").to_numpy()
cnt = pd.Series(g13).map(pd.Series(g13).value_counts()).to_numpy()[:, None]
other = np.where(cnt > 1, (tot - Sv) / np.maximum(cnt - 1, 1), np.nan)
for i, c in enumerate(S1.columns):
    F[f"others_mean_{c}"] = pd.Series(other[:, i], index=o).reindex(both.index).to_numpy()
    R13.append(f"others_mean_{c}")
F["n_t2_customer"] = pd.Series(cnt[:, 0].astype(float), index=o).reindex(both.index).to_numpy()
R13.append("n_t2_customer")
cov = pd.DataFrame({"tr": F.loc[TR, R13].notna().mean(), "te": F.loc[TE, R13].notna().mean()})
log(f"v13 · {len(R13)} reverse 2-stage columns · next1 present: train {cov.loc['next1_p_RET', 'tr']:.1%} / test {cov.loc['next1_p_RET', 'te']:.1%}")
bad = cov.index[(cov.tr - cov.te).abs() > 0.05].tolist()
R13 = [c for c in R13 if c not in bad]
adv = cross_val_score(HistGradientBoostingClassifier(max_iter=200), F[R13].fillna(-1), both.split.eq("test").astype(int),
                      cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="roc_auc").mean()
log(f"v13 · dropped for coverage gap: {bad} · adversarial AUC on the new columns: {adv:.3f}")


def run13(name, cols):
    f_oof, f_te = MODELS / f"v13_{name}_oof.npy", MODELS / f"v13_{name}_test.npy"
    if f_oof.exists() and f_te.exists():
        return np.load(f_oof), np.load(f_te)
    oof, test, t0 = np.zeros((len(tr), K_CLS)), np.zeros((len(TE), K_CLS)), time.time()
    for k in range(N_FOLDS):
        fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
        Xf = make_X(TR[fit_i], MIX_FIT[k], cols).to_numpy(np.float32)
        Xv = make_X(TR[val_i], MIX_VAL[k], cols).to_numpy(np.float32)
        Xt = make_X(TE, MIX_TE[k], cols).to_numpy(np.float32)
        m = fit("xgb", make_model("xgb", best["xgb"], FAST_LR, SEED), Xf, y[fit_i], Xv, y[val_i], FAST_LR)
        oof[val_i] = m.predict_proba(Xv)
        test += m.predict_proba(Xt) / N_FOLDS
    np.save(f_oof, oof)
    np.save(f_te, test)
    log(f"  {name:28s} OOF wF1 {wf1(codes_tr, decode(oof, prod_tr)):.4f} · log-loss {mlogloss(y, oof):.4f} · {(time.time() - t0) / 60:.1f} min")
    return oof, test


PRODS = list(np.unique(prod_tr))
TOP_P = {p: [CLS_IDX[c] for c in tr.loc[prod_tr == p, "code"].value_counts().index if c in CLS_IDX][:12] for p in PRODS}
TOP_G = [CLS_IDX[c] for c in vc.index if c in CLS_IDX][:15]


def decode_pp(P, prod, W):
    Q = P.copy()
    for p, w in W.items():
        Q[prod == p] *= w
    return decode(Q, prod)


def fit_w(P, idx, per_product):
    W = {p: np.ones(K_CLS) for p in PRODS}
    sc = lambda W_: wf1(codes_tr[idx], decode_pp(P[idx], prod_tr[idx], W_))
    best_s = sc(W)
    for _ in range(2):
        for p in (PRODS if per_product else [None]):
            for c in (TOP_P[p] if per_product else TOP_G):
                for f in [0.6, 0.8, 1.25, 1.6]:
                    W2 = {q: w.copy() for q, w in W.items()}
                    for q in ([p] if per_product else PRODS):
                        W2[q][c] *= f
                    s = sc(W2)
                    if s > best_s + 1e-4:
                        best_s, W = s, W2
    return W


def honest(P, per_product):
    pred = np.empty(len(tr), dtype=object)
    for k in range(N_FOLDS):
        vi = folds == k
        pred[vi] = decode_pp(P[vi], prod_tr[vi], fit_w(P, folds != k, per_product))
    return wf1(codes_tr, pred), [wf1(codes_tr[folds == k], pred[folds == k]) for k in range(N_FOLDS)]


Q_oof, Q_test = np.load(MODELS / "v5_spec_oof.npy"), np.load(MODELS / "v5_spec_test.npy")
RET_IDX = [i for i, c in enumerate(CLASSES) if c.startswith("RET")]
TI = [CLS_IDX[c] for c in ["RET632", "RET634", "RET633"]]
OTH = [i for i in RET_IDX if i not in TI]


def combine(P, Q, a):
    P = P.copy()
    pR = np.maximum(P[:, RET_IDX].sum(1), 1e-12)
    q = a * Q + (1 - a) * (np.c_[P[:, TI], P[:, OTH].sum(1)] / pR[:, None])
    oth = np.maximum(P[:, OTH].sum(1), 1e-12)
    P[:, TI] = q[:, :3] * pR[:, None]
    P[:, OTH] *= (q[:, 3] * pR / oth)[:, None]
    return P


Q_oof, Q_test = np.load(MODELS / "v5_spec_oof.npy"), np.load(MODELS / "v5_spec_test.npy")
RET_IDX = [i for i, c in enumerate(CLASSES) if c.startswith("RET")]
TI = [CLS_IDX[c] for c in ["RET632", "RET634", "RET633"]]
OTH = [i for i in RET_IDX if i not in TI]


def combine(P, Q, a):
    P = P.copy()
    pR = np.maximum(P[:, RET_IDX].sum(1), 1e-12)
    q = a * Q + (1 - a) * (np.c_[P[:, TI], P[:, OTH].sum(1)] / pR[:, None])
    oth = np.maximum(P[:, OTH].sum(1), 1e-12)
    P[:, TI] = q[:, :3] * pR[:, None]
    P[:, OTH] *= (q[:, 3] * pR / oth)[:, None]
    return P




def finish(Po, Pt, name):
    Po, Pt = combine(Po, Q_oof, 0.5), combine(Pt, Q_test, 0.5)
    hs, hf = honest(Po, True)
    W = fit_w(Po, slice(None), True)
    sub = pd.DataFrame({"contact_id": te.contact_id.to_numpy(), "typologie": decode_pp(Pt, prod_te, W)})
    sub = ss[["contact_id"]].merge(sub, on="contact_id", how="left")
    assert len(sub) == len(ss) and sub.typologie.notna().all() and not sub.contact_id.duplicated().any()
    sub.to_csv(OUT / name, index=False)
    pt = sub.typologie.value_counts(normalize=True)
    log(f"{name} · plain {wf1(codes_tr, decode(Po, prod_tr)):.4f} · HONEST {hs:.4f} [{' '.join(f'{s:.4f}' for s in hf)}] · "
        "test shares: " + ", ".join(f"{c} {pt.get(c, 0):.1%}" for c in vc.index[:4]))
    return hs




log("V13 LAB · fast XGBoost · reference v11 fast 0.3923 (v12 lab gives v11 + legal)")
Wo, Wt = run13("v11_rev", FINAL_COLS + V11_NEW + NEW12 + R13)
finish(Wo, Wt, "submission_t2_v13_quick.csv")
log("DONE · v13 lab")
