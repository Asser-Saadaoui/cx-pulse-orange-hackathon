import matplotlib; matplotlib.use('Agg')
# %% [markdown]
# # T1 v6 - more kinds of models, neighbours, tuning
#
# v4 scored **0.5267** in our test. Same features here, with four additions:
#
# 1. **Random Forest and ExtraTrees**: trees too, but built independently instead of one correcting the other;
# 2. **neighbours (KNN)**: "among the 50 or 200 customers most like this one in the previous months, how many left?";
# 3. **vote**: average of the models, a new model is kept only if it improves the average;
# 4. **tuning** of LightGBM and CatBoost, and more random seeds.
#
# **How we stay honest:** every choice is made on **August -> September**. The hidden customers of **September -> October** are only used at the end, to compare with v4.
#
# Independent notebook, for a workspace with at least 16 GB of memory.
# %% [markdown]
# ## 1. Settings
# %%
import gc, os, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
# If one of these three fails, run in a cell:  %pip install lightgbm catboost xgboost   then restart the kernel
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import NearestNeighbors
import optuna                                     # if it fails:  %pip install optuna
from IPython.display import display

BUCKET, OWNER = "YOUR-BUCKET", "630013976956"
LOCAL = os.environ.get("DATA_DIR")           # None = read from S3 (normal case)
T1, LOT = "competition/t1_churn/", "lot_teams/"
CACHE = Path(os.environ.get("TABLES_DIR", "tables")) / "bss_2026.pkl"    # compact copy of the two BSS files, for the next runs

# Real column names: if one is different in your files, change it here only
ID, MONTH, PRODUCT, SITE = "msisdn", "month", "ligne_pdt", "site"
# Text columns. Everything else in the BSS history is a number
TEXT = [PRODUCT, "offer_name", "type_offre", "prgname", "contract_status", "flag_facturation", "localisation", SITE, "entity_name", "entity_type_name"]
# Usage columns followed month by month
USAGE = ["total_usage_data", "total_forfait", "total_option", "total_bonus", "total_others", "usage_voix", "total_in", "incoming_contacts", "outgoing_contacts",
         "total_contacts", "incoming_messages", "outgoing_messages", "total_recharge", "revenu_total"]

TRAIN_MONTHS = [202607, 202608, 202609]   # values of M used to train
WINDOW = 6                                        # months of history used: M, M-1, ... M-5
LAST = 202609                                     # last month known for the test customers
TABLES = CACHE.parent
USE_RADIO = False                                 # it did not help in v3
KEEP_NEGATIVES = 1                                # 1 = keep every MAXBOX row (3 = keep 1 non-churner out of 3 in the old months, to save memory)
# %% [markdown]
# ## 2. Load the data (same as v1)
# %%
if not LOCAL:
    import boto3
    s3 = boto3.client("s3", region_name="eu-north-1")

def stream(path):
    """Open a file of the bucket without copying it to the disk."""
    if LOCAL: return open(Path(LOCAL) / path, "rb")
    return s3.get_object(Bucket=BUCKET, Key=f"Data/{path}", ExpectedBucketOwner=OWNER)["Body"]

# The customers we must predict
test = pd.read_csv(stream(T1 + "test.csv"), dtype={ID: str})

def load_bss():
    """The two BSS files, read in pieces, stacked, and stored in a compact form to fit in 4 GB."""
    parts = []
    for product, label in {"mobile": "churn_mobile", "maxbox": "churn_max"}.items():
        for c in pd.read_csv(stream(LOT + f"bss/bss_{product}_2026.csv"), dtype={ID: str}, chunksize=200_000, low_memory=False):
            c = c.rename(columns={label: "churn"})                 # the same label name for both products
            c["is_mobile"] = int(product == "mobile")
            c[MONTH] = c[MONTH].astype(str).str.replace(r"\D", "", regex=True).str[:6].astype(int)     # 202601 ... 202610
            for col in c.columns.difference([ID, MONTH] + TEXT):
                c[col] = pd.to_numeric(c[col], errors="coerce").astype("float32")
            parts.append(c)
    h = pd.concat(parts, ignore_index=True)
    for col in [ID] + TEXT: h[col] = h[col].astype("category")
    return h

if CACHE.exists():
    hist = pd.read_pickle(CACHE)                                   # already prepared: a few seconds
else:
    hist = load_bss()
    CACHE.parent.mkdir(parents=True, exist_ok=True); hist.to_pickle(CACHE)
hist = hist.drop_duplicates([ID, MONTH])
hist = hist[(hist[MONTH] <= LAST) | ~hist[ID].isin(test[ID])]      # safety: nothing after September for the test customers

# Complaints: mobile and MAXBOX together
complaints = pd.concat([pd.read_csv(stream(LOT + f"reclamations/reclamations_{p}_2026.csv"), usecols=[ID, "creation_date", "typologie"], dtype={ID: str}) for p in ("mobile", "maxbox")])
complaints["creation_date"] = pd.to_datetime(complaints.creation_date, errors="coerce", format="mixed")
complaints = complaints[complaints.creation_date.notna() & complaints[ID].isin(hist[ID].cat.categories)]
complaints["family"] = complaints.typologie.astype("string").str.strip().str.upper().str[:3]        # RET technical, REC commercial, RES cancellation

# Incidents, with the sites they touched
incidents = pd.read_csv(stream(LOT + "incidents/incidents_2026.csv"), usecols=["incident_id", "date_debut", "date_fin"])
links = pd.read_csv(stream(LOT + "incidents/incidents_sites_2026.csv"), usecols=["incident_id", "site_code"]).drop_duplicates()
for c in ("date_debut", "date_fin"): incidents[c] = pd.to_datetime(incidents[c], errors="coerce", format="mixed")

print(f"BSS {len(hist):,} rows | customers {hist[ID].nunique():,} | to predict {len(test):,} | complaints {len(complaints):,} | incidents {len(incidents):,}")
# %% [markdown]
# ## 3. Features
# ### 3.1 One table per variable: one row per customer, one column per month
# %%
# Text columns that change over time become numbers
hist["status"] = hist.contract_status.astype(str).str.lower().str[:1].map({"a": 0, "s": 1, "d": 2}).astype("float32")      # active, suspended, deactivated
hist["bill"] = pd.to_numeric(hist.flag_facturation.astype(object), errors="coerce").astype("float32")
hist["offer"] = hist.offer_name.cat.codes.astype("float32")
hist["site_code"] = hist[SITE].cat.codes.astype("float32")

def wide(col):
    w = hist.pivot(index=ID, columns=MONTH, values=col)
    w.index = w.index.astype(str)
    return w.astype("float32")

WIDE = {c: wide(c) for c in ["churn", "flag_30", "status", "bill", "offer", "site_code"] + USAGE}
IS_MOBILE = hist.drop_duplicates(ID).set_index(ID).is_mobile; IS_MOBILE.index = IS_MOBILE.index.astype(str)
# Emergency credit (SOS) taken minus repaid, each month
taken, repaid = [c for c in hist if c.startswith("montant_achat_sos")], [c for c in hist if c.startswith("montant_remb_sos")]
hist["sos"] = hist[taken].sum(axis=1) - hist[repaid].sum(axis=1)
SOS = wide("sos"); hist = hist.drop(columns="sos")
# Position of each customer among the customers of the same product and month (0 = lowest, 1 = highest)
RANK = {c: WIDE[c].groupby(IS_MOBILE.reindex(WIDE[c].index).to_numpy()).rank(pct=True).astype("float32") for c in USAGE}

# Hours of outage per site and month (24 h at most per incident)
hours = ((incidents.date_fin - incidents.date_debut).dt.total_seconds() / 3600).fillna(24).clip(0, 24)
outage = links.merge(incidents.assign(hours=hours, m=incidents.date_debut.dt.year * 100 + incidents.date_debut.dt.month), on="incident_id")
OUTAGE = outage.pivot_table(index="site_code", columns="m", values="hours", aggfunc="sum", fill_value=0).reindex(columns=range(202601, 202611), fill_value=0)

# Reason of each complaint: the 30 most common codes, the others together
code = complaints.typologie.astype("string").str.split("-").str[0].str.strip().str.upper()
top = code[complaints.creation_date < "2026-10-01"].value_counts().index[:30]
complaints["reason"] = pd.Categorical(code.where(code.isin(top), "OTHER").where(code.notna(), "HIDDEN").astype(object))
# %% [markdown]
# ### Customers at risk
# Who can churn next month? Mobile: lines that are active now. MAXBOX: boxes that are not suspended or deactivated for 2 months in a row.
# We check the rule on all the churns we know: the first two numbers should be close to 100 %.
# %%
hist = hist.sort_values([ID, MONTH], ignore_index=True)
same = (hist[ID].cat.codes == hist[ID].cat.codes.shift()) & (hist[MONTH] == hist[MONTH].shift() + 1)     # the line above is the same customer, one month before
previous = lambda c: hist[c].shift().where(same)
hist["at_risk"] = np.where(hist.is_mobile == 1, hist.flag_30 != 0, ~((hist.status >= 1) & (previous("status") >= 1))).astype("float32")
hist["was_at_risk"] = previous("at_risk")                           # at risk the month before, so able to churn this month

known = hist[(hist.churn == 1) & hist.was_at_risk.notna()]
print("Churners who were at risk the month before (%):", (known.groupby("is_mobile").was_at_risk.mean() * 100).round(2).rename({1: "mobile", 0: "MAXBOX"}).to_dict())
m = same & (hist.is_mobile == 1) & hist.churn.notna()
print(f"Mobile, rule 'active then inactive' = churn: agrees for {((previous('flag_30') == 1) & (hist.flag_30 == 0))[m].eq(hist.churn[m] == 1).mean():.2%} of the rows")
m = same & (hist.is_mobile == 0) & hist.churn.notna()
print(f"MAXBOX, rule 'active then suspended/deactivated' = churn: agrees for {((previous('status') == 0) & (hist.status >= 1))[m].eq(hist.churn[m] == 1).mean():.2%} of the rows")
# %% [markdown]
# ### Position of each customer in the cycle, every month
# For each row: months in a row active, months since the last churn, billing flag, start month of the line.
# `before_...` is the same thing one month earlier: to measure a risk, we look at the position **before** the churn.
# %%
number = (hist[MONTH] - 202601).astype("int16")                     # January = 0, February = 1...
hist["shop"] = hist.entity_name.cat.codes.astype("float32"); hist["gov"] = hist.localisation.cat.codes.astype("float32")
hist["started"] = (number - hist.life_time).fillna(-999).astype("float32")      # month when the line was activated
on = np.where(hist.is_mobile == 1, hist.flag_30 == 1, hist.status == 0)         # working: active line, or box not suspended
hist["on"] = on.astype("float32")
run = (~on | ~same.to_numpy()).cumsum()                              # a new run starts when the line is off, or when the customer changes
hist["run"] = hist["on"].groupby(run).cumsum().astype("float32")
last_churn = pd.Series(np.where(hist.churn == 1, number, np.nan)).groupby(hist[ID].cat.codes.to_numpy()).ffill().to_numpy()
hist["since"] = np.where(np.isnan(last_churn), 99, number - last_churn).astype("float32")
hist["bill0"] = hist.bill.fillna(-1).astype("float32"); hist["run3"] = hist.run.clip(upper=4); hist["young"] = (hist.life_time <= 3).astype("float32")
# Identities, as text categories (the same list of values for all the months)
hist["id_shop"] = hist.entity_name; hist["id_site"] = hist[SITE]
start = hist.started.where(hist.started > -999).groupby(hist[ID].cat.codes).transform("median")        # one start month per customer
hist["id_shop_start"] = (hist.entity_name.astype(str) + "_" + start.astype(str)).astype("category")
STATE = ["run", "run3", "since", "bill0", "offer", "shop", "gov", "started"]
for c in STATE: hist["before_" + c] = previous(c).astype("float32")
# %% [markdown]
# ### Radio quality of each site, per month
# 4G and 5G daily files, read in pieces (2.4 GB in total): only the average per site and month is kept, and saved for the next runs.
# %%
RADIO = {"4g": ["dl_user_thr_mbps", "dl_prb_load_pct", "drop_rate_pct", "avg_cqi", "dl_volume_gb"], "5g": ["dl_user_thr_kbps", "dl_prb_load_pct", "drb_drop_rate_pct", "dl_volume_gb"]}
def load_radio():
    out = []
    for tech, wanted in RADIO.items():
        path = LOT + f"kpi_radio/kpi_radio_{tech}_daily.csv"
        real = list(pd.read_csv(stream(path), nrows=0).columns); use = [c for c in wanted if c in real]
        if len(use) < len(wanted): print(tech, "columns not found:", sorted(set(wanted) - set(use)), "| real names:", real)
        total = None
        for c in pd.read_csv(stream(path), usecols=["date", "cell"] + use, chunksize=500_000, low_memory=False):
            c = c[c.date.astype(str).str[:10] <= "2026-09-30"]       # nothing after September
            if c.empty: continue
            keys = [c.cell.astype(str).str[:8].rename("site"), c.date.astype(str).str.replace("-", "").str[:6].astype(int).rename("m")]
            s = c[use].apply(pd.to_numeric, errors="coerce").groupby(keys).agg(["sum", "count"])
            total = s if total is None else total.add(s, fill_value=0)
        out.append(pd.DataFrame({f"radio_{tech}_{c}": total[(c, "sum")] / total[(c, "count")].where(total[(c, "count")] > 0) for c in use}).astype("float32"))
        print(tech, "read")
    return pd.concat(out, axis=1)

if USE_RADIO:
    file = TABLES / "radio_site_month.pkl"
    if file.exists(): radio = pd.read_pickle(file)
    else: radio = load_radio(); radio.to_pickle(file)
    print(f"{len(radio):,} site-months | home sites found in the radio data: {pd.Series(hist[SITE].cat.categories).isin(radio.index.get_level_values(0)).mean():.1%}")
# %% [markdown]
# ### 3.2 Everything known at the end of month M
# The function only reads month M and earlier, so it cannot cheat.
# %%
def streak(condition):
    """Number of months in a row, going back from M, where the condition is true. [True, True, False, True] -> 2"""
    return condition.astype("int8").cumprod(axis=1).sum(axis=1).astype("float32")

def past_churn_rate(M, keys, now, at_risk_only=False):
    """Churn rate of the last 3 months (M included) in a group of customers: same site, same shop...
    Small groups are pulled towards the average, so 1 churn out of 2 customers does not become 50 %."""
    chosen = hist[MONTH].between(M - 2, M)
    if at_risk_only: chosen &= hist.was_at_risk == 1
    h = hist.loc[chosen, list(dict.fromkeys(["is_mobile", "churn"] + keys))]
    g = h.groupby(["is_mobile"] + keys, observed=True).churn.agg(["sum", "count"])
    mean = h.groupby("is_mobile").churn.mean().reindex(g.index.get_level_values(0)).to_numpy()
    rate = ((g["sum"] + 50 * mean) / (g["count"] + 50)).rename("r").reset_index()
    return now[["is_mobile"] + keys].astype({k: object for k in keys}).merge(rate.astype({k: object for k in keys}), on=["is_mobile"] + keys, how="left").r.to_numpy(dtype="float32")

def others_rate(M, keys, now, first_month, k=20):
    """Churn rate of the OTHER customers of the same group, among those who could churn, from first_month to M.
    Small groups are pulled towards the average of the product (as if they had k more average customers)."""
    h = hist[(hist.was_at_risk == 1) & hist[MONTH].between(first_month, M)]
    group = [h.is_mobile] + [h["before_" + c].fillna(-1).rename(c) for c in keys]
    g = h.churn.groupby(group).agg(["sum", "count"])
    own = h.groupby(h[ID].cat.codes).churn.agg(["sum", "count"]).reindex(now[ID].cat.codes).fillna(0).to_numpy()      # the customer's own months
    index = pd.MultiIndex.from_arrays([now.is_mobile] + [now[c].fillna(-1) for c in keys])
    found = g.reindex(index).fillna(0).to_numpy()
    churns, months = np.maximum(found[:, 0] - own[:, 0], 0), np.maximum(found[:, 1] - own[:, 1], 0)
    average = h.groupby("is_mobile").churn.mean().reindex(now.is_mobile).to_numpy()
    return ((churns + k * average) / (months + k)).astype("float32"), months.astype("float32")

def group_now(keys, now):
    """The group today: number of customers, share still working, share that has just stopped, share of new lines (others only)."""
    group = [now.is_mobile] + [now[c].fillna(-1) for c in keys]
    just_off = ((now["on"] == 0) & (now.churn == 1)).astype("float32")
    size = now.churn.groupby(group).transform("size").to_numpy() - 1; out = {"size": size}
    for name, v in {"on": now["on"], "just_off": just_off, "new": now.young}.items():
        out[name] = np.where(size > 0, (v.groupby(group).transform("sum").to_numpy() - v.to_numpy()) / np.maximum(size, 1), np.nan)
    return out

def cycle_risk(M, keys, now, k=50):
    """Churn rate, in all the months known, of the customers who were at the same point of the cycle."""
    return others_rate(M, keys, now, 202601, k)[0]

HELPERS = ["shop", "gov", "started", "on", "run", "run3", "since", "bill0", "young"] + ["before_" + c for c in STATE]

def features(M):
    now = hist[hist[MONTH] == M].copy()
    now.index = now[ID].astype(str)
    months = [M - k for k in range(WINDOW)]                          # M, M-1, ... M-5
    W = {c: w.reindex(index=now.index, columns=months).to_numpy() for c, w in WIDE.items()}     # column 0 = month M, column 1 = M-1...
    R = {c: w.reindex(index=now.index, columns=months[:2]).to_numpy() for c, w in RANK.items()}
    f = now.drop(columns=[ID, MONTH, SITE, "entity_name", "offer", "site_code", "status", "bill", "was_at_risk"] + HELPERS)
    new = {}

    # --- 1. Timing: what happened each month, and for how long
    for c in ("churn", "flag_30", "status", "bill"):
        for k in range(WINDOW): new[f"{c}_m{k}"] = W[c][:, k]         # m0 = month M, m1 = the month before...
    new["inactive_streak"] = streak(W["flag_30"] == 0)               # months in a row without activity
    new["active_streak"] = streak(W["flag_30"] == 1)
    new["inactive_months"] = (W["flag_30"] == 0).sum(axis=1)
    new["same_status_streak"] = streak(W["status"] == W["status"][:, [0]])
    new["suspended_months"] = (W["status"] == 1).sum(axis=1)
    new["no_bill_streak"] = streak(W["bill"] == 0)
    new["no_churn_streak"] = streak(W["churn"] == 0)                 # 0 = churn this month, 6 = none in 6 months
    new["churn_count"] = np.nansum(W["churn"], axis=1)
    new["months_known"] = np.isfinite(W["churn"]).sum(axis=1)
    new["offer_changed"] = (W["offer"][:, 0] != W["offer"][:, 1]).astype(int); new["same_site_streak"] = streak(W["site_code"] == W["site_code"][:, [0]])

    # --- 2. Usage: month by month, trend, silence, position
    quiet = np.ones((len(now), WINDOW), bool)
    with np.errstate(all="ignore"):
        for c in USAGE:
            w = W[c]; past3 = w[:, 1:4]; filled = np.isfinite(past3).sum(axis=1)
            mean3 = np.where(filled > 0, np.nansum(past3, axis=1) / filled, np.nan); best = np.fmax.reduce(w, axis=1)
            for k in (1, 2, 3): new[f"{c}_m{k}"] = w[:, k]
            new[c + "_mean3"] = mean3
            new[c + "_trend"] = np.where(mean3 > 0, w[:, 0] / mean3, np.nan)       # 1 = as usual, 0 = stopped
            new[c + "_vs_last"] = np.where(w[:, 1] > 0, w[:, 0] / w[:, 1], np.nan)
            new[c + "_last_vs_before"] = np.where(w[:, 2] > 0, w[:, 1] / w[:, 2], np.nan)     # was it already falling a month ago?
            new[c + "_vs_best"] = np.where(best > 0, w[:, 0] / best, np.nan)
            new[c + "_zero_streak"] = np.where(np.isfinite(w[:, 0]), streak(w == 0), np.nan)
            new[c + "_rank"] = R[c][:, 0]; new[c + "_rank_change"] = R[c][:, 0] - R[c][:, 1]
            if c in ("total_usage_data", "usage_voix", "total_in", "total_recharge"): quiet &= ~(w > 0)
    new["silent_streak"] = streak(quiet & np.isfinite(W["churn"]))   # months in a row without data, calls or top-up

    # --- 3. Churn of similar customers in the last 3 months
    for name, keys in {"site": [SITE], "shop": ["entity_name"], "offer": ["offer_name"], "gov": ["localisation"], "tenure": ["life_time"], "offer_status": ["offer_name", "contract_status"]}.items():
        new[f"rate_{name}"] = past_churn_rate(M, keys, now)

    # --- 4. Complaints up to the end of month M
    end = pd.Timestamp(M // 100, M % 100, 1) + pd.offsets.MonthBegin(1)
    past = complaints[complaints.creation_date < end]
    count = lambda d: d.groupby(ID).size().reindex(now.index).fillna(0).to_numpy()
    for m in (1, 3, 6): new[f"rec_{m}m"] = count(past[past.creation_date >= end - pd.DateOffset(months=m)])
    recent = past[past.creation_date >= end - pd.DateOffset(months=3)]
    for family, name in {"RET": "technical", "REC": "commercial", "RES": "cancel"}.items(): new[f"rec_{name}_3m"] = count(recent[recent.family == family])
    new["rec_cancel_ever"] = count(past[past.family == "RES"])
    newest = past.sort_values("creation_date").drop_duplicates(ID, keep="last").set_index(ID).reindex(now.index)
    new["rec_days_since"] = (end - newest.creation_date).dt.days.to_numpy()

    # --- 5. Outages on the home site
    site = now[SITE].astype(object)
    new["out_1m"] = site.map(OUTAGE[M]).fillna(0).to_numpy(); new["out_3m"] = site.map(OUTAGE[[M, M - 1, M - 2]].sum(axis=1)).fillna(0).to_numpy()

    # --- 6. NEW in v3 (names start with "v3_")
    past_months = [m for m in range(202601, M + 1)]                  # all the history, from January to M
    A = {c: WIDE[c].reindex(index=now.index, columns=past_months[::-1]).to_numpy() for c in ("churn", "flag_30", "status", "bill")}
    seen = np.isfinite(A["churn"]).sum(axis=1)
    churned = A["churn"] == 1
    new["v3_months_known"] = seen
    new["v3_churns_per_month"] = churned.sum(axis=1) / seen
    new["v3_months_since_churn"] = np.where(churned.any(axis=1), churned.argmax(axis=1), np.nan)            # empty = no churn since January
    second = churned & (churned.cumsum(axis=1) == 2)                 # the churn before the last one
    new["v3_between_churns"] = np.where(second.any(axis=1), second.argmax(axis=1) - churned.argmax(axis=1), np.nan)   # some lines stop at regular intervals
    new["v3_active_share"] = (A["flag_30"] == 1).sum(axis=1) / seen
    new["v3_active_streak"] = streak(A["flag_30"] == 1); new["v3_status_streak"] = streak(A["status"] == 0); new["v3_bill_streak"] = streak(A["bill"] == 1)
    new["v3_comebacks"] = ((A["flag_30"][:, :-1] == 1) & (A["flag_30"][:, 1:] == 0)).sum(axis=1)             # inactive, then active again
    # Number of services used in the month (data, calls, messages, top-up...), and one month before
    used = np.stack([W[c] > 0 for c in USAGE]).sum(axis=0)
    new["v3_services"] = used[:, 0]; new["v3_services_change"] = used[:, 0] - used[:, 1]; new["v3_services_min3"] = used[:, :3].min(axis=1)
    # Emergency credit taken and not repaid, since January
    S = SOS.reindex(index=now.index, columns=past_months[::-1]).to_numpy()
    new["v3_sos_debt"] = np.nansum(S, axis=1); new["v3_sos_debt_month"] = S[:, 0]
    with np.errstate(all="ignore"):
        ranks = np.stack([RANK[c].reindex(index=now.index, columns=months).to_numpy() for c in ("total_usage_data", "usage_voix", "total_in", "incoming_contacts", "total_recharge")])
        low = np.nan_to_num(ranks, nan=2).min(axis=0); high = np.nan_to_num(ranks, nan=-1).max(axis=0)       # weakest and strongest activity
        new["v3_strongest_rank"] = high[:, 0]; new["v3_weakest_rank"] = low[:, 0]; new["v3_strongest_change"] = high[:, 0] - high[:, 1]
        for c in ("total_usage_data", "total_in", "incoming_contacts", "total_recharge"):
            w = W[c][:, :4]; mean = np.nansum(w, axis=1) / np.maximum(np.isfinite(w).sum(axis=1), 1)
            new[f"v3_{c}_unstable"] = np.where(mean > 0, (np.nanmax(np.nan_to_num(w), axis=1) - np.nanmin(np.where(np.isfinite(w), w, np.inf), axis=1)) / mean, np.nan)
        new["v3_recharge_per_revenue"] = np.where(W["revenu_total"][:, 0] > 0, W["total_recharge"][:, 0] / W["revenu_total"][:, 0], np.nan)
        new["v3_in_per_contact"] = np.where(W["incoming_contacts"][:, 0] > 0, W["total_in"][:, 0] / W["incoming_contacts"][:, 0], np.nan)
    # Churn rate of similar customers, counting only those who could churn
    for name, keys in {"site": [SITE], "shop": ["entity_name"], "offer": ["offer_name"], "gov": ["localisation"], "tenure": ["life_time"], "offer_gov": ["offer_name", "localisation"], "status": ["contract_status", "flag_30"]}.items():
        new[f"v3_rate_{name}"] = past_churn_rate(M, keys, now, at_risk_only=True)
    # --- 7. NEW in v4
    # The shop
    for name, first in {"1m": M, "3m": M - 2, "all": 202601}.items(): new[f"s_rate_{name}"], months_seen = others_rate(M, ["shop"], now, first)
    new["s_months_seen"] = months_seen
    new["s_trend"] = new["s_rate_1m"] / new["s_rate_all"]
    for name, v in group_now(["shop"], now).items(): new[f"s_{name}"] = v
    new["s_offer_rate"] = others_rate(M, ["shop", "offer"], now, 202601)[0]; new["s_gov_rate"] = others_rate(M, ["shop", "gov"], now, 202601)[0]
    new["s_run_rate"] = others_rate(M, ["shop", "run3"], now, 202601)[0]                       # same shop, same number of months in a row active
    # The group: lines started in the same month
    for name, keys in {"shop": ["shop", "started"], "offer": ["offer", "started"], "gov": ["gov", "started"]}.items():
        new[f"c_{name}_rate"], new[f"c_{name}_months"] = others_rate(M, keys, now, 202601, k=10)
        new[f"c_{name}_rate_1m"] = others_rate(M, keys, now, M, k=10)[0]
        for part, v in group_now(keys, now).items(): new[f"c_{name}_{part}"] = v
    # The cycle
    for name, keys in {"run": ["run"], "since": ["since"], "since_bill": ["since", "bill0"], "offer_run": ["offer", "run3"], "run_since": ["run", "since"]}.items(): new[f"p_risk_{name}"] = cycle_risk(M, keys, now)
    O = np.where(now.is_mobile.to_numpy()[:, None] == 1, A["flag_30"] == 1, A["status"] == 0)               # column 0 = M, then M-1...
    current = streak(O); stops = (O[:, 1:] & ~O[:, :-1]).sum(axis=1); starts = (~O[:, 1:] & O[:, :-1] & np.isfinite(A["churn"][:, 1:])).sum(axis=1)
    usual = np.where(stops > 0, (O.sum(axis=1) - current) / np.maximum(stops, 1), np.nan)
    new["p_stops"] = stops; new["p_starts"] = starts
    new["p_usual_active"] = usual                                    # usual length of its active periods
    new["p_current_vs_usual"] = current / usual                      # 1 = the line has reached its usual length
    new["p_usual_pause"] = np.where(starts > 0, ((~O) & np.isfinite(A["churn"])).sum(axis=1) / np.maximum(starts, 1), np.nan)
    # Usage compared with the customers of the same offer
    for c in ("total_usage_data", "total_in", "incoming_contacts", "total_recharge"): new[f"p_{c}_in_offer"] = now[c].groupby([now.is_mobile, now.offer]).rank(pct=True).to_numpy()
    # Radio quality of the home site: this month, and change against the 3 months before
    if USE_RADIO:
        r = lambda m: radio.xs(m, level="m").reindex(site).to_numpy() if m in radio.index.get_level_values("m") else np.full((len(site), radio.shape[1]), np.nan)
        this = r(M); before3 = np.stack([r(M - k) for k in (1, 2, 3)]); n = np.isfinite(before3).sum(axis=0)
        with np.errstate(all="ignore"): usual = np.where(n > 0, np.nansum(before3, axis=0) / n, np.nan); change = this / np.where(usual > 0, usual, np.nan)
        for i, c in enumerate(radio.columns): new[c] = this[:, i]; new[c + "_change"] = change[:, i]

    f = pd.concat([f, pd.DataFrame(new, index=f.index)], axis=1)
    f["rec_last_reason"] = pd.Categorical(newest.reason, categories=complaints.reason.cat.categories)
    num = f.select_dtypes(["number", "bool"]).columns
    f[num] = f[num].astype("float32").replace([np.inf, -np.inf], np.nan)
    return f
# %% [markdown]
# ### 3.3 Training table
# September keeps everybody, because the score is measured on everybody. The older months keep only the customers at risk.
# %%
parts = []; rng = np.random.default_rng(0)
for M in TRAIN_MONTHS:
    f = features(M)
    f["target"] = WIDE["churn"][M + 1].reindex(f.index)              # the answer: churn of the next month
    f["M"] = M; f["weight"] = np.float32(1)
    f = f[f.target.notna()]
    if M < LAST:
        f = f[f.at_risk == 1]
        optional = ((f.is_mobile == 0) & (f.target == 0)).to_numpy()
        f.loc[optional, "weight"] = np.float32(KEEP_NEGATIVES)       # each kept non-churner stands for 3
        f = f[~optional | (rng.random(len(f)) < 1 / KEEP_NEGATIVES)]
    parts.append(f); print(M, f"{len(f):,} rows", flush=True)
data = pd.concat(parts); del parts, f
data["target"] = data.target.astype("int8")
X_test = features(LAST).reindex(test[ID])                            # same order as test.csv
del hist, RANK, WIDE, SOS, complaints; gc.collect()
FEATURES = [c for c in data.columns if c not in ("target", "M", "weight", "at_risk") and data[c].nunique() > 1]
SHOP, GROUP, CYCLE = ([c for c in FEATURES if c.startswith(p)] for p in ("s_", "c_", "p_"))
IDS = [c for c in FEATURES if c.startswith("id_")]
V3 = [c for c in FEATURES if c not in SHOP + GROUP + CYCLE + IDS]
BASE = {1: V3, 0: V3 + CYCLE}                                         # the best columns of v4 for mobile and MAXBOX
print(f"training table: {len(data):,} rows, {data.memory_usage().sum()/1e6:.0f} MB | features: {len(V3)} from v3, {len(SHOP)} shop, {len(GROUP)} group, {len(CYCLE)} cycle | identities: { {c: data[c].nunique() for c in IDS} }")
# %% [markdown]
# ## 4. The models
# %%
AP = average_precision_score; TUNE = 202608                           # choices are made on August -> September
TRIALS = {"lgbm": 2, "catboost": 2}; MAX_SECONDS = 480               # tuning: number of tries, and time limit, per product
SEEDS_TEST, SEEDS_FINAL = (0, 1), (0,)
DEFAULT = {"lgbm": dict(n_estimators=20, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, colsample_bytree=0.4, reg_lambda=10),
           "catboost": dict(iterations=20, learning_rate=0.06, depth=6, l2_leaf_reg=8, rsm=0.4),
           "xgboost": dict(n_estimators=20, learning_rate=0.04, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.4, reg_lambda=10),
           "forest": dict(n_estimators=16, min_samples_leaf=8, max_features=0.12, max_samples=0.35),
           "extratrees": dict(n_estimators=16, min_samples_leaf=6, max_features=0.3, max_samples=0.6)}
MAKERS = {"lgbm": lambda seed, p: lgb.LGBMClassifier(**p, subsample_freq=1, random_state=seed, verbose=-1),
          "catboost": lambda seed, p: CatBoostClassifier(**p, border_count=64, random_seed=seed, verbose=0, allow_writing_files=False),
          "xgboost": lambda seed, p: xgb.XGBClassifier(**p, tree_method="hist", random_state=seed),
          "forest": lambda seed, p: RandomForestClassifier(**p, bootstrap=True, n_jobs=-1, random_state=seed),
          "extratrees": lambda seed, p: ExtraTreesClassifier(**p, bootstrap=True, n_jobs=-1, random_state=seed)}

def prepare(d, kind):
    """Each library wants text categories (and empty values) in its own way."""
    text = d.select_dtypes("category").columns
    if kind == "lgbm": return d
    if kind == "catboost": return d.assign(**{c: d[c].astype(object).where(d[c].notna(), "empty").astype(str) for c in text})
    d = d.assign(**{c: d[c].cat.codes.astype("float32") for c in text})
    return d if kind == "xgboost" else d.astype("float32").replace([np.inf, -np.inf], np.nan).fillna(-1)

def learn(kind, rows, new, columns, params=None, seed=0):
    """Train on data[rows] (one product), return the churn probability of `new` and the model."""
    cols = [c for c in columns if data.loc[rows, c].nunique() > 1]
    a = prepare(data.loc[rows, cols], kind); text = [c for c in cols if not pd.api.types.is_numeric_dtype(a[c])]
    model = MAKERS[kind](seed, {**DEFAULT[kind], **(params or {})}).fit(a, data.target[rows], **({"cat_features": text} if kind == "catboost" else {}))
    return model.predict_proba(prepare(new[cols], kind))[:, 1], model

own = {m: ((data.is_mobile == m) & (data.at_risk == 1)).to_numpy() for m in (1, 0)}; NAME = {1: "mobile", 0: "MAXBOX"}
old = {m: own[m] & (data.M < TUNE).to_numpy() for m in own}           # to learn: March ... July
val = {m: own[m] & (data.M == TUNE).to_numpy() for m in own}          # to choose: August -> September
# %% [markdown]
# ## 5. Neighbours
# Two customers are "near" when they have similar values in the most useful columns (chosen by a LightGBM trained on March to July, and weighted by their usefulness).
#
# For month M we only look at neighbours in **earlier months**, whose answer is already known at the end of M. The customer itself is never its own neighbour.
# %%
KNN = ["knn_50", "knn_200", "knn_near"]; choice = {m: {} for m in own}   # choice = predictions for August -> September
for c in KNN: data[c] = np.nan; X_test[c] = np.nan
for m in (1, 0):
    t0 = time.time(); choice[m]["lgbm, v4"], model = learn("lgbm", old[m], data[val[m]], BASE[m])
    gain = pd.Series(model.booster_.feature_importance("gain"), index=model.feature_name_); gain = gain[[pd.api.types.is_numeric_dtype(data[c]) for c in gain.index]].nlargest(25)
    weight = np.sqrt(gain / gain.sum()).to_numpy("float32")
    def space(d): return (d[gain.index].rank(pct=True).fillna(-.2).to_numpy("float32")) * weight        # position among the customers of the month, 0 to 1
    months = {M: np.flatnonzero(own[m] & (data.M == M).to_numpy()) for M in TRAIN_MONTHS}
    test_rows = np.flatnonzero(((X_test.is_mobile == m) & (X_test.at_risk == 1)).to_numpy())
    # September: train and test customers are ranked together, so that they are on the same scale
    both = pd.concat([data.iloc[months[LAST]][gain.index], X_test.iloc[test_rows][gain.index]]); both = space(both)
    points = {M: space(data.iloc[r]) for M, r in months.items() if M != LAST}; points[LAST] = both
    people = {M: data.index[r].to_numpy() for M, r in months.items()}; people[LAST] = np.r_[people[LAST], X_test.index[test_rows].to_numpy()]
    target = data.target.to_numpy()
    for M in TRAIN_MONTHS[1:]:
        before = [b for b in TRAIN_MONTHS if M - 3 <= b < M]
        P, who, left = np.concatenate([points[b] for b in before]), np.concatenate([people[b] for b in before]), np.concatenate([target[months[b]] for b in before])
        distance, near = NearestNeighbors(n_neighbors=min(204, len(P)), algorithm="brute", n_jobs=-1).fit(P).kneighbors(points[M])
        other = who[near] != people[M][:, None]; rank = other.cumsum(axis=1); y_near = left[near] * 1.0       # itself in an earlier month: ignored
        values = {"knn_50": other & (rank <= 50), "knn_200": other & (rank <= 200)}
        new = {c: (y_near * w).sum(1) / w.sum(1) for c, w in values.items()}
        w = values["knn_200"] / (distance + .02) ** 2; new["knn_near"] = (y_near * w).sum(1) / w.sum(1)       # the nearest count more
        for c in KNN:
            data.iloc[months[M], data.columns.get_loc(c)] = new[c][:len(months[M])]
            if M == LAST: X_test.iloc[test_rows, X_test.columns.get_loc(c)] = new[c][len(months[M]):]
    v = data[val[m]]; print(f"{NAME[m]}: neighbours alone, August -> September:", {c: round(AP(v.target, v[c]), 4) for c in KNN}, f"| LightGBM v4: {AP(v.target, choice[m]['lgbm, v4']):.4f}   ({time.time() - t0:.0f} s)", flush=True)
for c in KNN: data[c] = data[c].astype("float32"); X_test[c] = X_test[c].astype("float32")
# %% [markdown]
# Do the neighbours help LightGBM? If not, they are not given to the models.
# %%
COLUMNS = {}
for m in (1, 0):
    choice[m]["lgbm, v4 + neighbours"], _ = learn("lgbm", old[m], data[val[m]], BASE[m] + KNN); v = data.target[val[m]]
    a, b = AP(v, choice[m]["lgbm, v4"]), AP(v, choice[m]["lgbm, v4 + neighbours"]); COLUMNS[m] = BASE[m] + (KNN if b > a else [])
    print(f"{NAME[m]}: without {a:.4f}, with {b:.4f} ->", "kept" if b > a else "not kept", flush=True)
# %% [markdown]
# ## 6. Tuning LightGBM and CatBoost
# Optuna tries settings, starting from those of v4, and learns which ones work. Tuned settings are used only if they beat v4's by more than 0.001.
# %%
optuna.logging.set_verbosity(optuna.logging.WARNING)
SPACE = {"lgbm": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 10, 30), learning_rate=t.suggest_float("learning_rate", .015, .05, log=True), num_leaves=t.suggest_int("num_leaves", 12, 80, log=True),
                                min_child_samples=t.suggest_int("min_child_samples", 40, 600, log=True), subsample=t.suggest_float("subsample", .6, 1), colsample_bytree=t.suggest_float("colsample_bytree", .1, .6), reg_lambda=t.suggest_float("reg_lambda", 1, 100, log=True)),
         "catboost": lambda t: dict(iterations=t.suggest_int("iterations", 10, 30), learning_rate=t.suggest_float("learning_rate", .03, .1, log=True), depth=t.suggest_int("depth", 4, 8), l2_leaf_reg=t.suggest_float("l2_leaf_reg", 2, 40, log=True), rsm=t.suggest_float("rsm", .15, .6))}
PARAMS = {m: {} for m in own}
for kind in ("lgbm", "catboost"):
    for m in (1, 0):
        t0 = time.time(); v = data.target[val[m]]; saved = {}
        def trial(t): saved[t.number], _ = learn(kind, old[m], data[val[m]], COLUMNS[m], SPACE[kind](t)); return AP(v, saved[t.number])
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=5)); study.enqueue_trial(DEFAULT[kind])
        study.optimize(trial, n_trials=TRIALS[kind], timeout=MAX_SECONDS)
        start, best = study.trials[0].value, study.best_trial; keep = best.value > start + .001
        PARAMS[m][kind] = best.params if keep else {}; choice[m][kind] = saved[best.number if keep else 0]
        print(f"{kind}, {NAME[m]}: v4 settings {start:.4f}, best of {len(study.trials)} tries {best.value:.4f} ->", {k: round(x, 3) for k, x in best.params.items()} if keep else "v4 settings kept", f"({time.time() - t0:.0f} s)", flush=True)
# %% [markdown]
# ## 7. Who votes?
# We start from the three models of v4. Random Forest, ExtraTrees and the neighbours join only if they improve the average by more than 0.0005, for each product.
# %%
VOTERS = {}; lines = {}
for m in (1, 0):
    for kind in ("xgboost", "forest", "extratrees"): choice[m][kind], _ = learn(kind, old[m], data[val[m]], COLUMNS[m])
    v = data.target[val[m]]; choice[m]["neighbours"] = data.loc[val[m], "knn_200"].fillna(0).to_numpy()
    VOTERS[m] = ["lgbm", "catboost", "xgboost"]; vote = lambda names: AP(v, np.mean([choice[m][k] for k in names], axis=0)); now = first = vote(VOTERS[m])
    while True:
        tries = {k: vote(VOTERS[m] + [k]) for k in ("forest", "extratrees", "neighbours") if k not in VOTERS[m]}
        if not tries or max(tries.values()) <= now + .0005: break
        k = max(tries, key=tries.get); VOTERS[m].append(k); now = tries[k]
    lines[NAME[m]] = {**{k: AP(v, p) for k, p in choice[m].items()}, "vote of the 3 models": first, "chosen vote": now}; print(NAME[m], "voters:", VOTERS[m], flush=True)
print("August -> September (used to choose, so a little optimistic)"); display(pd.DataFrame(lines).round(4))
# %% [markdown]
# ## 8. The honest test: September -> October
# Same hidden customers as in all the other notebooks; all their months are removed from training. Nothing is chosen here.
# %%
final_rows = data.loc[data.M == LAST, ["target", "is_mobile"]]
strata = final_rows.is_mobile.astype(int).astype(str) + "_" + final_rows.target.astype(int).astype(str)
folds = [hidden for _, hidden in StratifiedKFold(3, shuffle=True, random_state=0).split(final_rows, strata)]
y = final_rows.target; mob = final_rows.is_mobile == 1
def report(p): return pd.DataFrame({c: {"all": AP(y, v), "mobile": AP(y[mob], v[mob]), "MAXBOX": AP(y[~mob], v[~mob])} for c, v in p.items()}).T.round(4)

KINDS = ["lgbm", "catboost", "xgboost", "forest", "extratrees"]; seeds_of = lambda kind, seeds: seeds if kind in KINDS[:3] else (0,)      # a forest is already an average of many trees
one = pd.DataFrame(0.0, index=final_rows.index, columns=KINDS); oof = one.copy()       # one seed, like v4 / average of the seeds
is_last = (data.M == LAST).to_numpy()
for kind in KINDS:
    t0 = time.time()
    for part in folds:
        away = data.index.isin(final_rows.index[part])
        for m in (1, 0):
            new = data[own[m] & is_last & away]; p = [learn(kind, own[m] & ~away, new, COLUMNS[m], PARAMS[m].get(kind), seed)[0] for seed in seeds_of(kind, SEEDS_TEST)]
            one.loc[new.index, kind] = p[0]; oof.loc[new.index, kind] = np.mean(p, axis=0)
    print(f"{kind}: {AP(y, oof[kind]):.4f}   ({time.time() - t0:.0f} s)", flush=True)
near = data.loc[is_last, "knn_200"].reindex(final_rows.index).fillna(0); one["neighbours"] = near; oof["neighbours"] = near
def vote(p, voters): return p[voters[1]].mean(axis=1).where(mob, p[voters[0]].mean(axis=1))
THREE = {m: KINDS[:3] for m in (1, 0)}
results = report({**{c: oof[c] for c in oof}, "vote of the 3 models, 1 seed": vote(one, THREE), "vote of the 3 models": vote(oof, THREE), "chosen vote, 1 seed": vote(one, VOTERS), "chosen vote (v6)": vote(oof, VOTERS)})
oof.to_pickle(TABLES / "quick_oof.pkl"); display(results); print("v4, average of 3, 1 seed: all 0.5267, mobile 0.6814, MAXBOX 0.1754")
# %% [markdown]
# Is the difference with v5 (same level as v4) real? We draw the customers at random 300 times and compare both on the same draw.
# %%
file = TABLES / "t1_v5_oof.pkl"
if file.exists():
    saved = pd.read_pickle(file).reindex(final_rows.index); before = saved[["catboost, September x4", "lgbm", "xgboost"]].mean(axis=1).where(mob, saved[["catboost + identities", "lgbm"]].mean(axis=1)).to_numpy()
    now, answer, g = vote(oof, VOTERS).to_numpy(), y.to_numpy(), np.random.default_rng(0); gaps = []
    for _ in range(300): d = g.integers(0, len(answer), len(answer)); gaps.append(AP(answer[d], now[d]) - AP(answer[d], before[d]))
    print(f"v6 - v5: {AP(answer, now) - AP(answer, before):+.4f}, between {np.percentile(gaps, 2.5):+.4f} and {np.percentile(gaps, 97.5):+.4f}; v6 is better in {np.mean(np.array(gaps) > 0):.0%} of the draws")
# %% [markdown]
# ## 9. Submission
# Trained on everybody, more seeds, only the models that vote.
# %%
score = np.zeros(len(X_test))
for m in (1, 0):
    b = ((X_test.is_mobile == m) & (X_test.at_risk == 1)).to_numpy(); new = X_test[b]; votes = []
    for kind in VOTERS[m]:
        votes.append(new["knn_200"].fillna(0).to_numpy() if kind == "neighbours" else np.mean([learn(kind, own[m], new, COLUMNS[m], PARAMS[m].get(kind), seed)[0] for seed in seeds_of(kind, SEEDS_FINAL)], axis=0)); print(NAME[m], kind, "trained", flush=True)
    score[b] = np.mean(votes, axis=0)
submission = pd.DataFrame({ID: test[ID], "score": score})
assert submission[ID].is_unique and len(submission) == len(test) and submission.score.notna().all(), "one score per test customer expected"
OUTPUT = Path("quick_test.csv")
submission.to_csv(OUTPUT, index=False); print(f"{OUTPUT} written: {len(submission):,} customers, {(score == 0).mean():.0%} cannot churn (score 0)")
