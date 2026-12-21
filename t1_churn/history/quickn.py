import matplotlib; matplotlib.use('Agg')
# %% [markdown]
# # T1 - neural network that reads the months in order
#
# The trees see one row per customer, with features made by hand. Here, a **recurrent neural network (GRU)** reads January, February, ... like the words of a sentence, keeps a memory of what it has seen, and **at each month predicts the churn of the next month**.
#
# Two versions:
# - **months only**: the raw BSS columns, nothing made by hand;
# - **months + features**: it also receives the features of v4.
#
# Alone, it will probably not beat the trees. What matters is whether the **mix** of both is better: that happens when they make different mistakes.
#
# Same hidden customers as the other notebooks. For the mix, it uses the predictions saved by `T1_v5.ipynb` in `tables/` if they are there.
# %% [markdown]
# ## 1. Settings
# %%
import gc, os, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
# If it fails, run in a cell:  %pip install torch --index-url https://download.pytorch.org/whl/cpu   then restart the kernel
import torch
from torch import nn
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
# ## 4. Prepare the inputs
# A neural network needs small numbers, without empty values. For each raw column and each month:
# - the **position** of the customer among those of the same product and month (0 to 1; 0 = no usage);
# - the **level** on a logarithmic scale, to follow its own ups and downs.
# %%
MONTHS = list(range(202601, 202610)); T = len(MONTHS)               # January ... September: nothing after
names = hist[ID].cat.categories.astype(str); N = len(names)
row, step = hist[ID].cat.codes.to_numpy(), (hist[MONTH] - 202601).to_numpy(); keep = step < T
def cube(values, empty=np.nan):
    """Column -> table customers x months."""
    out = np.full((N, T), empty, "float32"); out[row[keep], step[keep]] = np.asarray(values, "float32")[keep]; return out

product = hist.groupby(hist[ID].cat.codes).is_mobile.first().reindex(range(N)).to_numpy()
label = np.full((N, T), np.nan, "float32"); nxt = step - 1; ok = (nxt >= 0) & (nxt < T); label[row[ok], nxt[ok]] = hist.churn.to_numpy()[ok]      # label[m] = churn of the month after m
risk = cube(hist.at_risk) == 1
FLAGS = ["churn", "flag_30", "bill", "on", "young"]; COUNTS = ["run", "since", "life_time"]
AMOUNTS = [c for c in hist.select_dtypes("number") if c not in FLAGS + COUNTS + [MONTH, "is_mobile", "status", "offer", "site_code", "at_risk", "was_at_risk", "shop", "gov", "started", "run3", "bill0"] and not c.startswith("before_") and hist[c].nunique() > 2]
TEXT_IN = ["offer_name", "localisation", "entity_type_name", "type_offre", "prgname"]

channels = [cube(hist[c] == v) for c, v in (("status", 0), ("status", 1), ("status", 2))]
channels = [np.nan_to_num(c) for c in channels]
for c in FLAGS: x = cube(hist[c]); channels += [np.nan_to_num(x), np.isnan(x).astype("float32")]
for c in COUNTS: x = cube(hist[c]); channels.append(np.nan_to_num(np.log1p(np.clip(x, 0, 200)) / 3))
for c in AMOUNTS:
    v = hist[c].where(hist[c] > 0); position = v.groupby([hist.is_mobile, hist[MONTH]]).rank(pct=True)
    level = np.log1p(hist[c].clip(lower=0)); level = level / max(level.quantile(.99), 1e-6)
    channels += [np.nan_to_num(cube(position)), np.nan_to_num(cube(level))]
sequence = np.stack(channels, axis=2); del channels                 # customers x months x inputs
texts = np.stack([cube(hist[c].cat.codes + 1, 0) for c in TEXT_IN], axis=2).astype("int64"); sizes = [hist[c].cat.codes.max() + 2 for c in TEXT_IN]
print(f"{N:,} customers x {T} months x {sequence.shape[2]} inputs, {sequence.nbytes/1e6:.0f} MB")
# %% [markdown]
# The v4 features, for the second version (March to September), put on a scale from -1 to 1.
# %%
place = pd.Series(np.arange(N), index=names); tables = []
for M in range(202603, 202610):
    f = features(M); num = [c for c in f.select_dtypes("number") if c not in ("at_risk", "is_mobile")]
    tables.append(f[num].assign(_i=place.reindex(f.index).to_numpy(), _t=M - 202601)); print(M, "done", flush=True)
tables = pd.concat(tables); where = tables._i.to_numpy(), tables._t.to_numpy(); sept = tables._t.to_numpy() == T - 1
HAND = [c for c in tables if c[0] != "_" and not c.startswith(("s_", "c_"))]
extra = np.zeros((N, T, 2 * len(HAND)), "float32"); is_mob = pd.Series(product[where[0]])
for k, c in enumerate(HAND):
    v = tables[c].reset_index(drop=True); extra[where[0], where[1], 2 * k] = (v.groupby(is_mob).rank(pct=True) * 2 - 1).fillna(0); extra[where[0], where[1], 2 * k + 1] = v.isna()
extra = extra[:, :, (extra != 0).reshape(-1, extra.shape[2]).any(axis=0)]
del tables; gc.collect(); print(f"{extra.shape[2]} inputs from the features, {extra.nbytes/1e9:.1f} GB")
# %% [markdown]
# ## 5. The network
# %%
torch.set_num_threads(os.cpu_count())
class Reader(nn.Module):
    """Reads the months in order (GRU), and gives a churn score after each month. It cannot look at later months."""
    def __init__(self, n_in, n_extra, size=96):
        super().__init__()
        self.words = nn.ModuleList([nn.Embedding(s, 6) for s in sizes])                  # each offer, governorate... becomes 6 numbers, learned
        self.enter = nn.Sequential(nn.Linear(n_in + 6 * len(sizes), size), nn.LayerNorm(size), nn.SiLU(), nn.Dropout(.15))
        self.memory = nn.GRU(size, size, batch_first=True)
        self.side = nn.Sequential(nn.Dropout(.1), nn.Linear(n_extra, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.35)) if n_extra else None
        self.out = nn.Sequential(nn.Linear(2 * size + (128 if n_extra else 0), 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(.3), nn.Linear(96, 1))
    def forward(self, x, w, e):
        z = self.enter(torch.cat([x] + [emb(w[:, :, k]) for k, emb in enumerate(self.words)], 2)); h, _ = self.memory(z)
        return self.out(torch.cat([z, h] + ([self.side(e)] if self.side is not None else []), 2))[:, :, 0]

def train_and_predict(mobile, hidden, use_features, seed=0, epochs=1, batch=512):
    """Train on all the customers of a product except the hidden ones, predict October for every customer of the product."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    own = np.flatnonzero(product == mobile); learn = own[~np.isin(own, hidden)]
    useful = np.isfinite(label) & risk; useful[:, :2] = False        # months to learn from: the customer can churn and the next month is known
    learn = learn[useful[learn].any(axis=1)]
    net = Reader(sequence.shape[2], extra.shape[2] if use_features else 0); steps = epochs * (len(learn) // batch + 1)
    best = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.02); plan = torch.optim.lr_scheduler.OneCycleLR(best, 3e-3, total_steps=steps, pct_start=.15)
    average = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.995))      # smoothed weights: more stable
    take = lambda i: (torch.from_numpy(sequence[i]), torch.from_numpy(texts[i]), torch.from_numpy(extra[i]) if use_features else None)
    target, mask = np.nan_to_num(label), useful.astype("float32")
    net.train()
    for _ in range(epochs):
        order = rng.permutation(learn)
        for k in range(0, len(order), batch):
            i = np.sort(order[k:k + batch]); m = torch.from_numpy(mask[i])
            loss = (nn.functional.binary_cross_entropy_with_logits(net(*take(i)), torch.from_numpy(target[i]), reduction="none") * m).sum() / m.sum().clamp(min=1)
            best.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); best.step(); plan.step(); average.update_parameters(net)
    average.eval(); out = np.zeros(N)
    with torch.no_grad():
        for k in range(0, len(own), 4096): i = own[k:k + 4096]; out[i] = torch.sigmoid(average(*take(i))[:, -1]).numpy()
    return np.where(risk[:, -1], out, 0)                             # who cannot churn gets 0
# %% [markdown]
# ## 6. Train and measure
# Same three groups of hidden customers as in the other notebooks. A hidden customer is removed completely: none of their months is used.
# %%
AP = average_precision_score
f = hist[(hist[MONTH] == LAST)]; order_ids = f[ID].astype(str).to_numpy(); answer = label[place.reindex(order_ids), T - 1]
final_rows = pd.DataFrame({"target": answer, "is_mobile": f.is_mobile.to_numpy()}, index=order_ids); final_rows = final_rows[final_rows.target.notna()]
strata = final_rows.is_mobile.astype(int).astype(str) + "_" + final_rows.target.astype(int).astype(str)
folds = [hidden for _, hidden in StratifiedKFold(3, shuffle=True, random_state=0).split(final_rows, strata)]
y = final_rows.target; mob = final_rows.is_mobile == 1; position = place.reindex(final_rows.index).to_numpy()
def report(p): return pd.DataFrame({c: {"all": AP(y, v), "mobile": AP(y[mob], v[mob]), "MAXBOX": AP(y[~mob], v[~mob])} for c, v in p.items()}).T.round(4)

SEEDS = (0,); VERSIONS = {"months only": False, "months + features": True}
oof = pd.DataFrame(0.0, index=final_rows.index, columns=list(VERSIONS))
for name, use_features in VERSIONS.items():
    for k, part in enumerate(folds):
        t0 = time.time(); p = np.zeros(N)
        for mobile in (1, 0):
            for seed in SEEDS: p += train_and_predict(mobile, position[part], use_features, seed) / len(SEEDS)
        oof.iloc[part, oof.columns.get_loc(name)] = p[position[part]]
        print(f"{name}, fold {k + 1}: {AP(y.iloc[part], p[position[part]]):.4f}   ({time.time() - t0:.0f} s)", flush=True)
oof.to_pickle(TABLES / "quick_oof.pkl"); display(report(oof))
# %% [markdown]
# ## 7. Mix with the trees
# The weight of the network is chosen on 2/3 of the customers and scored on the last 1/3, so the last line is honest.
# %%
TREE_MIX = {1: ["catboost, September x4", "lgbm", "xgboost"], 0: ["catboost + identities", "lgbm"]}      # the mix of v5
have_trees = (TABLES / "t1_v5_oof.pkl").exists() and (TABLES / "t1_v5_test.pkl").exists()
WEIGHT = {1: 1.0, 0: 1.0}; NET = report(oof)["all"].idxmax()
if have_trees:
    saved = pd.read_pickle(TABLES / "t1_v5_oof.pkl"); assert list(saved.index) == list(oof.index), "the hidden customers are not the same as in T1_v5"
    trees = saved[TREE_MIX[1]].mean(axis=1).where(mob, saved[TREE_MIX[0]].mean(axis=1))
    print("Do they think alike? Correlation of the rankings (customers at risk):", {p: round(trees[m & (trees > 0)].corr(oof.loc[m & (trees > 0), NET], method="spearman"), 3) for p, m in (("mobile", mob), ("MAXBOX", ~mob))})
    mixes = {"trees (v5)": trees, "network": oof[NET]}
    for w in (.2, .35, .5): mixes[f"trees + {w:.0%} network"] = (1 - w) * trees + w * oof[NET]
    mixes["trees + both networks"] = (trees * 2 + oof.sum(axis=1)) / 4
    honest = pd.Series(0.0, index=oof.index); grid = np.arange(0, .85, .05)
    choose = lambda m: max(grid, key=lambda w: AP(y[m], (1 - w) * trees[m] + w * oof.loc[m, NET]))
    for mobile, m in ((1, mob), (0, ~mob)):
        WEIGHT[mobile] = float(choose(m))
        for part in folds:
            inside = m & np.isin(np.arange(len(oof)), part); w = choose(m & ~inside); honest[inside] = (1 - w) * trees[inside] + w * oof.loc[inside, NET]
    mixes["best weights (honest)"] = honest; table = report(mixes); display(table); print("network used:", NET, "| its weight:", WEIGHT)
else: print("tables/t1_v5_*.pkl not found: run T1_v5.ipynb first to mix with the trees. The submission uses the network alone.")
# %% [markdown]
# ## 8. Submission
# Trained on all the customers, 5 seeds.
# %%
final = np.zeros(N)
for mobile in (1, 0):
    for seed in range(1): final += 5 * train_and_predict(mobile, [], VERSIONS[NET], seed) / 5
score = final[place.reindex(test[ID]).to_numpy()]
if have_trees:
    saved = pd.read_pickle(TABLES / "t1_v5_test.pkl").loc[test[ID]]; m = product[place.reindex(test[ID]).to_numpy()] == 1
    tree_score = np.where(m, saved[TREE_MIX[1]].mean(axis=1), saved[TREE_MIX[0]].mean(axis=1)); w = np.where(m, WEIGHT[1], WEIGHT[0]); score = (1 - w) * tree_score + w * score
submission = pd.DataFrame({ID: test[ID], "score": score})
assert submission[ID].is_unique and len(submission) == len(test) and submission.score.notna().all(), "one score per test customer expected"
OUTPUT = Path("quick_test.csv")
submission.to_csv(OUTPUT, index=False); print(f"{OUTPUT} written: {len(submission):,} customers")
