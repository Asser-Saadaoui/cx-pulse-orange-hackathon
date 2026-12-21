# %% [markdown]
# # T1 v4 - the shop, the group and the cycle
#
# v3 scored **0.5252** in our test and **0.5596** in public. Its tables showed three leads that v4 follows:
#
# | New in v4 | Why |
# |---|---|
# | **Shop** (`s_`): churn over 1 month, 3 months and all the history, trend, size, share of new lines, share of lines still active | mobile churn goes from 4 % to 39 % depending on the shop |
# | **Group** (`c_`): customers of the same shop, offer or site who started in the same month | lines activated together may stop together |
# | **Cycle** (`p_`): usual length of the active periods of a customer, and the usual risk at this exact point of the cycle | lines that stop and start again, MAXBOX risk 3 to 4 months after a churn |
# | all the MAXBOX rows | the workspace has enough memory |
#
# In every group rate, **the customer's own history is left out**, so a small group really describes the others.
#
# Each idea is measured alone, then together. Independent notebook, made for a workspace with at least 16 GB of memory.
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold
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

TRAIN_MONTHS = [202603, 202604, 202605, 202606, 202607, 202608, 202609]   # values of M used to train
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
V3 = [c for c in FEATURES if c not in SHOP + GROUP + CYCLE]
print(f"training table: {len(data):,} rows, {data.memory_usage().sum()/1e6:.0f} MB | features: {len(V3)} from v3, {len(SHOP)} shop, {len(GROUP)} group, {len(CYCLE)} cycle")
# %% [markdown]
# ## 4. What the new features show
# Churn next month (%) among the customers at risk. A column of numbers that goes up or down clearly = a useful feature.
# %%
risk = data[data.at_risk == 1]
def table(values, title, top=12):
    d = pd.DataFrame({"g": values, "t": risk.target * 1.0, "w": risk.weight, "p": risk.is_mobile.map({1: "mobile", 0: "MAXBOX"})})
    d["t"] *= d.w
    s = d.groupby(["g", "p"], observed=True).agg(t=("t", "sum"), w=("w", "sum")); s = s[s.w >= 200]
    print(title); display(pd.DataFrame({"churn next month %": (s.t / s.w * 100).round(1), "customers": s.w.astype(int)}).unstack().head(top))

level = lambda c: pd.cut(risk[c] / risk.groupby("is_mobile")[c].transform("mean"), [0, .4, .6, .8, 1, 1.25, 1.6, 2.5, 99]).astype(str)      # 1 = average of the product
table(level("s_rate_all"), "Churn of the shop since January, other customers (1 = average)")
table(level("s_run_rate"), "Same shop and same number of months active (1 = average)")
table(level("c_shop_rate"), "Same shop, started the same month (1 = average)")
table(pd.cut(risk.c_shop_on, [-.01, .2, .4, .6, .8, .95, 1]).astype(str), "Share of that group still working")
table(pd.cut(risk.p_current_vs_usual, [0, .3, .6, .99, 1.01, 2, 99]).astype(str), "Current active period / usual length (1 = reached)")
table(level("p_risk_run_since"), "Usual risk at this point of the cycle (1 = average)")
del risk; gc.collect()
# %% [markdown]
# ## 5. Which version is the best?
# We add the new ideas one by one, with LightGBM only because it is the fastest. Same hidden customers as before: compare with **LightGBM v3: all 0.5208, mobile 0.6774, MAXBOX 0.1611**.
# %%
def lgbm(seed=0, **params):
    """LightGBM: fast, good with many columns."""
    p = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10)
    return lgb.LGBMClassifier(**{**p, **params}, random_state=seed, verbose=-1)

def xgbm(seed=0, **params):
    """XGBoost: same idea, trees grown level by level."""
    p = dict(n_estimators=400, learning_rate=0.04, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.4, reg_lambda=10)
    return xgb.XGBClassifier(**{**p, **params}, tree_method="hist", random_state=seed)

def catb(seed=0, **params):
    """CatBoost: symmetric trees, very good with text categories."""
    p = dict(iterations=500, learning_rate=0.06, depth=6, l2_leaf_reg=8, rsm=0.4, border_count=64)
    return CatBoostClassifier(**{**p, **params}, random_seed=seed, verbose=0, allow_writing_files=False)

class ScoreCard:
    """Logistic regression on ranges: every number is cut into 12 ranges of equal size (empty = its own range), every text value is a range."""
    def fit(self, a, target, sample_weight=None):
        self.numbers = [c for c in a if pd.api.types.is_numeric_dtype(a[c])]
        sample = a.iloc[np.random.default_rng(0).permutation(len(a))[:60_000]]
        self.edges = {c: np.unique(np.nanquantile(sample[c], np.linspace(0, 1, 13)[1:-1])) for c in self.numbers if sample[c].notna().any()}
        self.encoder = OneHotEncoder(min_frequency=150, handle_unknown="infrequent_if_exist", dtype=np.float32)      # rare ranges are grouped together
        self.model = LogisticRegression(C=0.02, max_iter=400).fit(self.encoder.fit_transform(self.ranges(a)), target, sample_weight=sample_weight)
        return self
    def ranges(self, a):
        out = {c: np.where(a[c].isna(), -1, np.searchsorted(self.edges[c], a[c].to_numpy(), side="left")).astype("int16") for c in self.edges}
        out.update({c: a[c].cat.codes.to_numpy().astype("int16") for c in a if c not in self.numbers})
        return pd.DataFrame(out, index=a.index)
    def predict_proba(self, a): return self.model.predict_proba(self.encoder.transform(self.ranges(a)))

MAKERS = {"lgbm": lgbm, "catboost": catb, "xgboost": xgbm, "logistic": lambda seed=0: ScoreCard()}

def prepare(d, kind):
    """The three libraries do not accept text categories in the same way."""
    text = d.select_dtypes("category").columns
    if kind == "xgboost": return d.assign(**{c: d[c].cat.codes.astype("float32") for c in text})                       # category -> number
    if kind == "catboost": return d.assign(**{c: d[c].astype(object).where(d[c].notna(), "empty").astype(str) for c in text})   # category -> text
    return d

def fit_predict(kind, learn_mask, new, setup, seed=0):
    """Train one model per product on data[learn_mask], return the churn probability of `new`.
    setup = {product: (first month used, columns)}. Customers who cannot churn get 0."""
    out = np.zeros(len(new))
    for mobile in (1, 0):
        first_month, columns = setup[mobile]
        rows = learn_mask & ((data.is_mobile == mobile) & (data.at_risk == 1) & (data.M >= first_month)).to_numpy()
        b = ((new.is_mobile == mobile) & (new.at_risk == 1)).to_numpy()
        if not b.any(): continue
        cols = [c for c in columns if data.loc[rows, c].nunique() > 1]
        a = prepare(data.loc[rows, cols], kind); text = [c for c in cols if not pd.api.types.is_numeric_dtype(a[c])]
        extra = {"cat_features": text} if kind == "catboost" else {}
        model = MAKERS[kind](seed).fit(a, data.target[rows], sample_weight=data.weight[rows], **extra); del a
        out[b] = model.predict_proba(prepare(new.loc[b, cols], kind))[:, 1]
        if kind == "lgbm": GAIN[mobile] = pd.Series(model.booster_.feature_importance("gain"), index=cols)
        del model; gc.collect()
    return out
GAIN = {}
# %%
final_rows = data.loc[data.M == LAST, ["target", "is_mobile"]]      # September -> October: the real task
strata = final_rows.is_mobile.astype(int).astype(str) + "_" + final_rows.target.astype(int).astype(str)
folds = [hidden for _, hidden in StratifiedKFold(3, shuffle=True, random_state=0).split(final_rows, strata)]      # the same hidden customers as in v1
y = final_rows.target; mob = final_rows.is_mobile == 1
AP = average_precision_score

def report(predictions):
    """Score of each column of predictions: all customers, then each product."""
    return pd.DataFrame({c: {"all": AP(y, p), "mobile": AP(y[mob], p[mob]), "MAXBOX": AP(y[~mob], p[~mob])} for c, p in predictions.items()}).T.round(4)

def predict_hidden(kind, setup, seed=0):
    """Predictions for the hidden customers, each third predicted by a model that never saw it."""
    out = pd.Series(index=final_rows.index, dtype=float)
    for position in folds:
        hidden = final_rows.index[position]; learn_mask = ~data.index.isin(hidden)      # all the months of the hidden customers are removed
        out[hidden] = fit_predict(kind, learn_mask, data[(data.M == LAST).to_numpy() & ~learn_mask].loc[hidden], setup, seed)
    return out

FIRST = TRAIN_MONTHS[0]
STEPS = {"1. v3, all MAXBOX rows": (FIRST, V3), "2. + shop": (FIRST, V3 + SHOP), "3. + group": (FIRST, V3 + GROUP), "4. + cycle": (FIRST, V3 + CYCLE), "5. + all": (FIRST, FEATURES)}
steps = {}
for name, (month, columns) in STEPS.items():
    t0 = time.time(); steps[name] = predict_hidden("lgbm", {1: (month, columns), 0: (month, columns)})
    print(f"{name}: {AP(y, steps[name]):.4f}   ({time.time() - t0:.0f} s)", flush=True)
comparison = report(steps); display(comparison)
# %% [markdown]
# We keep the best version **for each product**. Differences of a few thousandths are chance, so this choice is not very important when the numbers are close.
# %%
SETUP = {mobile: STEPS[comparison[name].idxmax()] for mobile, name in ((1, "mobile"), (0, "MAXBOX"))}
print("mobile:", comparison["mobile"].idxmax(), "| MAXBOX:", comparison["MAXBOX"].idxmax())

# Free memory: only the columns of the chosen versions are kept
keep = [c for c in data.columns if c in set(SETUP[1][1]) | set(SETUP[0][1]) | {"target", "M", "weight", "at_risk", "is_mobile"}]
data = data[keep].copy(); X_test = X_test[[c for c in keep if c in X_test]]; gc.collect()
if os.name == "posix":
    try: import ctypes; ctypes.CDLL("libc.so.6").malloc_trim(0)          # gives the freed memory back to the system
    except OSError: pass
# %% [markdown]
# ## 6. The models with this version
# %%
oof = pd.DataFrame(index=final_rows.index)
for kind in MAKERS:
    t0 = time.time(); oof[kind] = predict_hidden(kind, SETUP); print(f"{kind}: {AP(y, oof[kind]):.4f}   ({time.time() - t0:.0f} s)", flush=True)
TREES = ["lgbm", "catboost", "xgboost"]
results = report({**{c: oof[c] for c in oof}, "average of 3 trees": oof[TREES].mean(axis=1), "average of 4": oof.mean(axis=1), "lgbm + catboost": oof[["lgbm", "catboost"]].mean(axis=1), "lgbm + catboost + logistic": oof[["lgbm", "catboost", "logistic"]].mean(axis=1)})
display(results); print("v3, average of 3: all 0.5252, mobile 0.6812, MAXBOX 0.1676")
# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
for ax, (mobile, name) in zip(axes, ((1, "mobile"), (0, "MAXBOX"))):
    gain = GAIN[mobile]; (gain / gain.sum() * 100).nlargest(25)[::-1].plot.barh(ax=ax, color="#257de0", title=f"LightGBM, {name}: most used features (% of the gain)")
plt.show()
# %% [markdown]
# ## 7. Final models and submission
# Trained on everybody, 2 random seeds per model, then the simple average. The logistic regression is used only if it clearly helps.
# %%
everyone = np.ones(len(data), bool)
USED = list(MAKERS) if results.loc["average of 4", "all"] > results.loc["average of 3 trees", "all"] + 0.001 else TREES
print("models used:", USED)
score = np.mean([np.mean([fit_predict(kind, everyone, X_test, SETUP, seed) for seed in ((0,) if kind == "logistic" else (0, 1))], axis=0) for kind in USED], axis=0)
submission = pd.DataFrame({ID: test[ID], "score": score})
assert submission[ID].is_unique and len(submission) == len(test) and submission.score.notna().all(), "one score per test customer expected"
OUTPUT = Path.home() / "submission_t1_v4.csv"
submission.to_csv(OUTPUT, index=False); print(f"{OUTPUT} written: {len(submission):,} customers, {(score == 0).mean():.0%} cannot churn (score 0)")
