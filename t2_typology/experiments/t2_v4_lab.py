"""T2 v3 (built on v2): files + lot_teams features, greedy ablation (fast XGBoost), final XGBoost, class weights, submission.
Run:  nohup ~/.venvs/odc-hackathon/bin/python -u t2_v4_lab.py > out/t2_v4_lab.log 2>&1 &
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

# ── step 3: 2-stage ─ stage-1 (v2) predictions of the customer's earlier T2 contacts ──
P1 = np.zeros((len(both), len(CLASSES)))
P1[TR] = np.load(OUT / "t2_v2_oof.npy")
P1[TE] = np.load(OUT / "t2_v2_test.npy")
TOPK = [CLS_IDX[c] for c in vc.index if c in CLS_IDX][:12]
fam_of = np.array([c[:3] for c in CLASSES])
S1 = pd.DataFrame({f"p_{CLASSES[i]}": P1[:, i] for i in TOPK}, index=both.index)
for fm in ["RET", "REC", "RES"]:
    S1[f"p_{fm}"] = P1[:, fam_of == fm].sum(1)
# T2 contacts of one customer are all train or all test, so "previous" never crosses train/test
o = both.sort_values(["msisdn", "creation_date"]).index
g = both.loc[o, "msisdn"]
same_t = both.loc[o, "creation_date"]
S2 = pd.DataFrame(index=both.index)
for lag in [1, 2]:
    prev = S1.loc[o].groupby(g.to_numpy()).shift(lag)
    gap = (same_t - same_t.groupby(g.to_numpy()).shift(lag)).dt.total_seconds() / 86400
    prev[gap <= 0] = np.nan                                   # same-timestamp pairs: not "earlier"
    cols = list(S1.columns) if lag == 1 else ["p_RET", "p_REC", "p_RES"]
    S2[[f"prev{lag}_{c}" for c in cols]] = prev[cols].set_axis(o).reindex(both.index).to_numpy()
    S2[f"prev{lag}_gap_d"] = gap.where(gap > 0).set_axis(o).reindex(both.index).to_numpy()
# mean stage-1 family probabilities over the earlier T2 contacts of the last 7 days
fam_cols = ["p_RET", "p_REC", "p_RES"]
x = S1.loc[o, fam_cols].copy()
x["t"] = same_t.to_numpy()
x["g"] = g.to_numpy()
roll = x.set_index("t").groupby("g")[fam_cols].rolling("7D", closed="left").mean().reset_index(level=0, drop=True)
S2[[f"prev7d_mean_{c}" for c in fam_cols]] = roll.set_axis(o).reindex(both.index).to_numpy()
for c in S2:
    F[c] = S2[c]
G_STACK = list(S2.columns)
log(f"step 3 · {len(G_STACK)} stacked features · with a previous T2 contact: {F.loc[TR, 'prev1_gap_d'].notna().mean():.1%} (train), "
    f"{F.loc[TE, 'prev1_gap_d'].notna().mean():.1%} (test)")

# ════════════════════════ v4 lab: new feature candidates tested on top of the v3 set (fast XGBoost) ════════════════════════
V3_COLS = BASE_COLS + G_CRM + G_STACK
raw = lot.reindex(both.contact_id.to_numpy())
both["offer"] = pd.array(raw["bss_offer_name"].astype("string").to_numpy(), dtype="string")
both["loc"] = pd.array(raw["bss_localisation"].astype("string").to_numpy(), dtype="string")
both["site_bss"] = pd.array(raw["site_used"].astype("string").to_numpy(), dtype="string")
log(f"v4 lab · base = v3 set: {len(V3_COLS)} features · offer known {both.offer.notna().mean():.1%} · "
    f"localisation known {both['loc'].notna().mean():.1%} · BSS site known {both.site_bss.notna().mean():.1%}")


def mix_extra(target, labels, specs):
    """Fold-safe code mix of other customers' labelled contacts in [t - days, t), per group."""
    out = {}
    for name, days, by in specs:
        allc = counts_before(target, labels, days, by, MIX_CODES)
        own = counts_before(target, labels, days, ["msisdn"] + by, MIX_CODES)
        cnt = allc - own.fillna(0)
        out[f"{name}_n"] = cnt.n
        for c in MIX_CODES:
            out[f"{name}_{c}"] = cnt[c] / cnt.n.where(cnt.n > 0)
    return pd.DataFrame(out, index=target.index)


def lastn_mix(target, labels, N, by, name):
    """Code mix of the last N labelled contacts of other customers in the same group (adapts to night/day),
    plus how many hours those N contacts span (small span = busy period)."""
    gt, gl = group_ids(target, labels, by)
    tt = (target.creation_date - T0).dt.total_seconds().to_numpy()
    tl = (labels.creation_date - T0).dt.total_seconds().to_numpy()
    okl = ~np.isnan(gl)
    kl = (gl * 1e10 + tl)[okl]
    o = np.argsort(kl, kind="stable")
    kl = kl[o]
    codes_l = labels.code.to_numpy()[okl][o]
    okt = ~np.isnan(gt)
    g0 = np.where(okt, gt, 0)
    hi = np.searchsorted(kl, g0 * 1e10 + tt, "left")
    gs = np.searchsorted(kl, g0 * 1e10, "left")
    lo = np.maximum(hi - N, gs)
    n_all = hi - lo
    t_lo = np.where(n_all > 0, kl[np.clip(lo, 0, max(len(kl) - 1, 0))] - g0 * 1e10, tt)
    ot, ol = group_ids(target, labels, ["msisdn"] + by)
    okol = ~np.isnan(ol)
    kol = (ol * 1e10 + tl)[okol]
    oo = np.argsort(kol, kind="stable")
    kol = kol[oo]
    codes_o = labels.code.to_numpy()[okol][oo]
    has_o = ~np.isnan(ot)
    o0 = np.where(has_o, ot, 0)
    ohi = np.searchsorted(kol, o0 * 1e10 + tt, "left")
    olo = np.searchsorted(kol, o0 * 1e10 + t_lo, "left")
    own_n = np.where(has_o, ohi - olo, 0)
    n = n_all - own_n
    out = {f"{name}_span_h": np.where(n_all > 0, (tt - t_lo) / 3600, np.nan)}
    for c in MIX_CODES:
        cum = np.r_[0, np.cumsum(codes_l == c)]
        cumo = np.r_[0, np.cumsum(codes_o == c)]
        cnt = (cum[hi] - cum[lo]) - np.where(has_o, cumo[ohi] - cumo[olo], 0)
        out[f"{name}_{c}"] = cnt / np.where(n > 0, n, np.nan)
    res = pd.DataFrame(out, index=target.index)
    res[~okt] = np.nan
    return res


SPEC_TIME = [("w1h", 1 / 24, ["product"]), ("w3h", 3 / 24, ["product"]), ("w6h", 6 / 24, ["product"]), ("w12h", 12 / 24, ["product"])]
SPEC_OFFER = [("off7", 7, ["offer"]), ("off30", 30, ["offer"])]
SPEC_LOC = [("loc1", 1, ["product", "loc"]), ("loc7", 7, ["product", "loc"])]
LAB_FNS = {
    "time": lambda t, l: mix_extra(t, l, SPEC_TIME),
    "lastn": lambda t, l: pd.concat([lastn_mix(t, l, 30, ["product"], "last30"), lastn_mix(t, l, 100, ["product"], "last100")], axis=1),
    "offer": lambda t, l: mix_extra(t, l, SPEC_OFFER),
    "loc": lambda t, l: mix_extra(t, l, SPEC_LOC),
}
EX = {}
for gname, fn in LAB_FNS.items():
    EX[gname] = {"fit": [], "val": []}
    for k in range(N_FOLDS):
        fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
        lab = both.loc[TR[fit_i]]
        EX[gname]["fit"].append(fn(both.loc[TR[fit_i]], lab))
        EX[gname]["val"].append(fn(both.loc[TR[val_i]], lab))
    v = EX[gname]["val"][0]
    log(f"lab group '{gname}': {v.shape[1]} columns · non-empty on fold 0: {v.notna().any(axis=1).mean():.1%}")


# label-free: other customers' T2 calls (train + test) in the same place, strictly before
def lf(days, by):
    return (counts_before(both, both, days, by).n - counts_before(both, both, days, ["msisdn"] + by).n).to_numpy()


F["burst_site_24h"] = lf(1, ["site_bss"])
F["burst_site_7d"] = lf(7, ["site_bss"])
F["burst_site_24h_vs_30d"] = F.burst_site_24h / (lf(30, ["site_bss"]) / 30 + 0.1)
F["burst_loc_1h"] = lf(1 / 24, ["loc"])
F["burst_loc_24h"] = lf(1, ["loc"])
F["burst_offer_24h"] = lf(1, ["offer"])
G_BURST = ["burst_site_24h", "burst_site_7d", "burst_site_24h_vs_30d", "burst_loc_1h", "burst_loc_24h", "burst_offer_24h"]
d_ = both.creation_date
F["ramadan"] = d_.between("2026-02-18", "2026-03-19 23:59:59").astype(int).to_numpy()
F["holiday"] = d_.dt.strftime("%m-%d").isin(["01-01", "01-14", "03-20", "03-21", "04-09", "05-01", "05-26", "05-27", "05-28",
                                             "06-16", "07-25", "08-13", "08-25", "10-15"]).astype(int).to_numpy()
F["days_to_month_end"] = (d_.dt.days_in_month - d_.dt.day).to_numpy()
G_CAL = ["ramadan", "holiday", "days_to_month_end"]
log(f"label-free groups ready · burst_site_24h > 0 on {np.mean(F.loc[TR, 'burst_site_24h'] > 0):.1%} of train")


def cv_fast(cols, groups, name):
    t0 = time.time()
    oof = np.zeros((len(tr), len(CLASSES)))
    scores, imps = [], []
    for k in range(N_FOLDS):
        fit_i, val_i = np.where(folds != k)[0], np.where(folds == k)[0]
        Xf = pd.concat([F.loc[TR[fit_i], cols], MIX_FIT[k]] + [EX[g]["fit"][k] for g in groups], axis=1).fillna(-1).astype(float)
        Xv = pd.concat([F.loc[TR[val_i], cols], MIX_VAL[k]] + [EX[g]["val"][k] for g in groups], axis=1).fillna(-1).astype(float)
        m = XGBClassifier(**dict(XGB_PARAMS, learning_rate=ABL_LR, early_stopping_rounds=30)).fit(
            Xf, y[fit_i], eval_set=[(Xv, y[val_i])], verbose=False)
        oof[val_i] = m.predict_proba(Xv)
        scores.append(wf1(tr.code.iloc[val_i], decode(oof[val_i], tr["product"].iloc[val_i])))
        imps.append(pd.Series(m.feature_importances_, index=Xf.columns))
    r = {"scores": np.array(scores), "oof": oof, "imp": pd.concat(imps, axis=1).mean(axis=1), "minutes": (time.time() - t0) / 60,
         "n_features": Xf.shape[1]}
    log(f"  {name}: {r['scores'].mean():.4f} · {r['n_features']} columns · {r['minutes']:.1f} min")
    return r


rows = []
cur_cols, cur_groups = list(V3_COLS), []
ref = cv_fast(cur_cols, cur_groups, "v3 set")
rows.append({"step": "v3 set", "wF1": ref["scores"].mean(), "gain": np.nan, "± noise": np.nan, "folds won": np.nan, "verdict": "base"})
TESTS = [("+ code mix of the last 1-12 h", [], ["time"]),
         ("+ code mix of the last 30/100 calls", [], ["lastn"]),
         ("+ same-offer code mix", [], ["offer"]),
         ("+ same-localisation code mix", [], ["loc"]),
         ("+ local bursts (no labels)", G_BURST, []),
         ("+ calendar flags", G_CAL, []),
         ("+ complaint/question history", G_HIST, [])]
for name, add_cols, add_groups in TESTS:
    r = cv_fast(cur_cols + add_cols, cur_groups + add_groups, name)
    dlt = r["scores"] - ref["scores"]
    noise = dlt.std(ddof=1) / np.sqrt(len(dlt))
    keep = dlt.mean() > noise and (dlt > 0).sum() >= N_FOLDS - 1
    rows.append({"step": name, "wF1": r["scores"].mean(), "gain": dlt.mean(), "± noise": noise, "folds won": int((dlt > 0).sum()),
                 "verdict": "KEEP" if keep else "noise"})
    log(f"{name}: gain {dlt.mean():+.4f} ± {noise:.4f} · {(dlt > 0).sum()}/{N_FOLDS} folds → {'KEEP' if keep else 'noise'}")
    if keep:
        cur_cols, cur_groups, ref = cur_cols + add_cols, cur_groups + add_groups, r
best = ref
allr = cv_fast(V3_COLS + G_BURST + G_CAL + G_HIST, list(LAB_FNS), "everything at once")
dlt = allr["scores"] - best["scores"]
rows.append({"step": "(reference) everything at once", "wF1": allr["scores"].mean(), "gain": np.nan, "± noise": np.nan,
             "folds won": np.nan, "verdict": f"vs kept set {dlt.mean():+.4f}"})
lab = pd.DataFrame(rows)
lab.to_csv(OUT / "t2_v4_lab.csv", index=False)
_json.dump({"kept_cols": cur_cols, "kept_groups": cur_groups, "rows": rows}, open(OUT / "t2_v4_lab.json", "w"), indent=1, default=float)
log("LAB RESULTS:\n" + lab.round(4).to_string(index=False))
imp = best["imp"].sort_values(ascending=False)
log("top 30 columns of the kept set (gain importance, mean over folds):\n" + (imp.head(30) / imp.sum()).round(4).to_string())
log("LAB DONE")
