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


# ════════════════════════ v9: CatBoost tuned with Optuna + 2 seeds, final soft vote ════════════════════════
CAT_FAST_LR, CAT_LR = 0.2, 0.08
TUNE_FOLDS = [0, 1, 2]
N_TRIALS_CAT = 12


def cat_model(params, lr, seed, es):
    return CatBoostClassifier(iterations=3000, learning_rate=lr, loss_function="MultiClass", early_stopping_rounds=es,
                              thread_count=8, random_seed=seed, verbose=0, **params)


def cat_space(t):
    p = {"depth": t.suggest_int("depth", 4, 9),
         "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True),
         "random_strength": t.suggest_float("random_strength", 0.1, 10, log=True),
         "bootstrap_type": "Bayesian",
         "bagging_temperature": t.suggest_float("bagging_temperature", 0, 2),
         "border_count": t.suggest_categorical("border_count", [64, 128, 254])}
    return p


study = optuna.create_study(direction="minimize", study_name="t2_v9_cat", storage=f"sqlite:///{OUT}/t2_optuna.db",
                            load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=SEED),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=0))
study.enqueue_trial({"depth": 6, "l2_leaf_reg": 5.0, "random_strength": 1.0, "bagging_temperature": 1.0, "border_count": 254},
                    skip_if_exists=True)    # v6 default, as the reference


def objective(trial):
    params, losses, t0 = cat_space(trial), [], time.time()
    for i, k in enumerate(TUNE_FOLDS):
        fd = FOLD[k]
        m = cat_model(params, CAT_FAST_LR, SEED, 50).fit(fd["Xf"], y[fd["fit"]], eval_set=(fd["Xv"], y[fd["val"]]))
        losses.append(mlogloss(y[fd["val"]], m.predict_proba(fd["Xv"])))
        trial.report(float(np.mean(losses)), i)
        if trial.should_prune():
            log(f"  cat trial {trial.number}: pruned after fold {k} ({np.mean(losses):.4f}) · {(time.time() - t0) / 60:.1f} min")
            raise optuna.TrialPruned()
    log(f"  cat trial {trial.number}: log-loss {np.mean(losses):.4f} · {(time.time() - t0) / 60:.1f} min · {params}")
    return float(np.mean(losses))


done = len([t for t in study.trials if t.state.is_finished()])
if N_TRIALS_CAT - done > 0:
    study.optimize(objective, n_trials=N_TRIALS_CAT - done)
best_cat = {k: v for k, v in study.best_params.items()}
best_cat["bootstrap_type"] = "Bayesian"
ref = study.trials[0].value
log(f"Optuna cat: best log-loss {study.best_value:.4f} (v6 default {ref:.4f}) · {best_cat}")
_json.dump(best_cat, open(OUT / "t2_v9_cat_params.json", "w"), indent=1)


def cat_run(seed):
    f_oof, f_te = MODELS / f"v9_cat_s{seed}_oof.npy", MODELS / f"v9_cat_s{seed}_test.npy"
    if f_oof.exists() and f_te.exists():
        log(f"cat tuned s{seed}: already done, loaded")
        return np.load(f_oof), np.load(f_te)
    oof, test, t0 = np.zeros((len(tr), K_CLS)), np.zeros((len(TE), K_CLS)), time.time()
    for k, fd in enumerate(FOLD):
        m = cat_model(best_cat, CAT_LR, seed, 100).fit(fd["Xf"], y[fd["fit"]], eval_set=(fd["Xv"], y[fd["val"]]))
        oof[fd["val"]] = m.predict_proba(fd["Xv"])
        test += m.predict_proba(fd["Xt"]) / N_FOLDS
        log(f"  cat tuned s{seed} · fold {k}: {m.get_best_iteration() + 1} trees · {(time.time() - t0) / 60:.1f} min")
    np.save(f_oof, oof)
    np.save(f_te, test)
    log(f"cat tuned s{seed}: OOF wF1 {wf1(codes_tr, decode(oof, prod_tr)):.4f} · log-loss {mlogloss(y, oof):.4f} · "
        f"{(time.time() - t0) / 60:.1f} min")
    return oof, test


CT = [cat_run(s) for s in [42, 43]]

# ── ensemble: v8 recipe (soft vote + per-product weights + RET specialist 0.5), with the new CatBoost ──
BASES = {}
for kind in ["xgb", "lgb", "cat"]:
    stems = [str(p)[:-len("_oof.npy")] for p in sorted(MODELS.glob(f"v6_{kind}*_oof.npy"))]
    BASES[kind] = (np.mean([np.load(f"{s}_oof.npy") for s in stems], 0), np.mean([np.load(f"{s}_test.npy") for s in stems], 0))
BASES["xgb_smote_v5"] = (np.load(MODELS / "v5_main_oof.npy"), np.load(MODELS / "v5_main_test.npy"))
CAT_T = (np.mean([c[0] for c in CT], 0), np.mean([c[1] for c in CT], 0))
CAT_ALL = ((BASES["cat"][0] + 2 * CAT_T[0]) / 3, (BASES["cat"][1] + 2 * CAT_T[1]) / 3)
log(f"cat tuned (2 seeds): OOF wF1 {wf1(codes_tr, decode(CAT_T[0], prod_tr)):.4f} · log-loss {mlogloss(y, CAT_T[0]):.4f} "
    f"(v6 cat: {wf1(codes_tr, decode(BASES['cat'][0], prod_tr)):.4f} / {mlogloss(y, BASES['cat'][0]):.4f})")

PRODS = list(np.unique(prod_tr))
TOP_P = {p: [CLS_IDX[c] for c in tr.loc[prod_tr == p, "code"].value_counts().index if c in CLS_IDX][:12] for p in PRODS}


def decode_pp(P, prod, W):
    Q = P.copy()
    for p, w in W.items():
        Q[prod == p] *= w
    return decode(Q, prod)


def fit_w(P, idx):
    W = {p: np.ones(K_CLS) for p in PRODS}
    sc = lambda W_: wf1(codes_tr[idx], decode_pp(P[idx], prod_tr[idx], W_))
    best_s = sc(W)
    for _ in range(2):
        for p in PRODS:
            for c in TOP_P[p]:
                for f in [0.6, 0.8, 1.25, 1.6]:
                    W2 = {q: w.copy() for q, w in W.items()}
                    W2[p][c] *= f
                    s = sc(W2)
                    if s > best_s + 1e-4:
                        best_s, W = s, W2
    return W


def honest(P):
    pred = np.empty(len(tr), dtype=object)
    for k in range(N_FOLDS):
        vi = folds == k
        pred[vi] = decode_pp(P[vi], prod_tr[vi], fit_w(P, folds != k))
    return wf1(codes_tr, pred), [wf1(codes_tr[folds == k], pred[folds == k]) for k in range(N_FOLDS)]


Q_oof, Q_test = np.load(MODELS / "v5_spec_oof.npy"), np.load(MODELS / "v5_spec_test.npy")
RET_IDX = [i for i, c in enumerate(CLASSES) if c.startswith("RET")]
TI = [CLS_IDX[c] for c in ["RET632", "RET634", "RET633"]]
OTH = [i for i in RET_IDX if i not in TI]


def combine(P, Q, a=0.5):
    P = P.copy()
    pR = np.maximum(P[:, RET_IDX].sum(1), 1e-12)
    q = a * Q + (1 - a) * (np.c_[P[:, TI], P[:, OTH].sum(1)] / pR[:, None])
    oth = np.maximum(P[:, OTH].sum(1), 1e-12)
    P[:, TI] = q[:, :3] * pR[:, None]
    P[:, OTH] *= (q[:, 3] * pR / oth)[:, None]
    return P


def vote(cat):
    parts = [BASES["xgb"], BASES["lgb"], cat, BASES["xgb_smote_v5"]]
    return np.mean([p[0] for p in parts], 0), np.mean([p[1] for p in parts], 0)


RECIPES = {"v8 (v6 cat)": vote(BASES["cat"]), "tuned cat (2 seeds)": vote(CAT_T), "all 3 cat runs": vote(CAT_ALL),
           "tuned cat, double weight": ((vote(CAT_T)[0] * 4 + CAT_T[0]) / 5, (vote(CAT_T)[1] * 4 + CAT_T[1]) / 5)}
rows = []
for rname, (Po, Pt) in RECIPES.items():
    Po = combine(Po, Q_oof)
    hs, hf = honest(Po)
    rows.append({"recipe": rname, "OOF plain": wf1(codes_tr, decode(Po, prod_tr)), "log-loss": mlogloss(y, Po), "HONEST": hs,
                 "folds": " ".join(f"{s:.4f}" for s in hf)})
    log(f"  {rname}: plain {rows[-1]['OOF plain']:.4f} · honest {hs:.4f}")
res = pd.DataFrame(rows).sort_values("HONEST", ascending=False)
res.to_csv(OUT / "t2_v9_results.csv", index=False)
log("V9 RESULTS (soft vote · per-product weights · RET specialist 0.5):\n" + res.round(4).to_string(index=False))
win = res.iloc[0]
Po, Pt = RECIPES[win["recipe"]]
Po, Pt = combine(Po, Q_oof), combine(Pt, Q_test)
W = fit_w(Po, slice(None))
sub = pd.DataFrame({"contact_id": te.contact_id.to_numpy(), "typologie": decode_pp(Pt, prod_te, W)})
sub = ss[["contact_id"]].merge(sub, on="contact_id", how="left")
assert len(sub) == len(ss) and sub.typologie.notna().all() and not sub.contact_id.duplicated().any()
sub.to_csv(OUT / "submission_t2_v9.csv", index=False)
np.save(MODELS / "v9_final_oof.npy", Po)
np.save(MODELS / "v9_final_test.npy", Pt)
pt = sub.typologie.value_counts(normalize=True)
log("test shares: " + ", ".join(f"{c} {pt.get(c, 0):.1%}" for c in vc.index[:5]))
log(f"DONE · submission_t2_v9.csv · {win['recipe']} · HONEST {win['HONEST']:.4f} (v8_cv 0.3728)")
