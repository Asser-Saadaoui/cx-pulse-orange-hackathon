"""T3 · the QoE formula, shared by t3_score.py (submission) and t3_eval.py (homemade test).

No ML: every number below is a count, a guide mark, a rank or a hand-set weight.

v1 = guide formula (§8)
    mark(dimension) = 100 × (good + 0.5 × degraded) / eligible events
    usage score     = Σ mark × guide weight (weights renormalised over the marks that exist)
    QoE             = usage scores mixed by the customer's own event counts
v2 = v1 + repetition + worst moment, each turned into a percentile within the product
    level  = percentile of the v1 QoE                       (weight W[0])
    repeat = percentile of (1 − share of bad days)         (weight W[1])
             bad day = daily QoE in the worst BAD_Q of all customer-days of that product
    worst  = percentile of the worst daily QoE              (weight W[2])
    v2     = 100 × Σ weight × percentile (renormalised over the parts that exist)
v3 = v1 without the dimensions that pointed the wrong way on the homemade pairs (speed, call setup),
     usages mixed with fixed weights (messaging 30, VoIP 20, voice 20, data 15, streaming 15)
v4 = (1 − IM_EXTRA) × v1 QoE + IM_EXTRA × messaging-delay mark   (v1 QoE alone when no messaging)
v5 = v1 without call setup time · v6 = v5 + the messaging extra of v4
v7 = 100 × percentile of v1 inside the product (same ranking, evenly spread)
v8 = 100 × (1 − deficit²), deficit = (100 − v1)/100: stretches the bad tail · v9 = same with √deficit
v10 = mobile √deficit, Maxbox deficit², each product rescaled to 70 ± 15 · v11 Maxbox linear · v12 both √
v13 = v10 rescaled to 60 ± 8 instead (no clipping at 0)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"

MIN_EVENTS = 5        # per usage over the period, else "non évalué"
MIN_DAY = 3           # per usage on one day, for the daily score
BAD_Q = float(os.environ.get("T3_BAD_Q", 0.10))
W = tuple(float(x) for x in os.environ.get("T3_W", "0.5,0.3,0.2").split(","))

UP_SUMS = """
    sum(n) AS up_n,
    sum(rtt_n) AS rtt_n, sum(rtt_good) AS rtt_good, sum(rtt_deg) AS rtt_deg,
    sum(thr_n) AS thr_n, sum(thr_good) AS thr_good, sum(thr_deg) AS thr_deg,
    sum(rt_n) AS rt_n, sum(cut_bad) AS cut_bad,
    sum(page_n) + sum(http_n) + sum(dns_n) AS try_n,
    sum(page_fail) + sum(http_err) + sum(dns_fail) AS try_fail,
    sum(str_good) + sum(str_deg) + sum(str_bad) AS str_n, sum(str_good) AS str_good, sum(str_deg) AS str_deg,
    sum(im_n) AS im_n, sum(im_good) AS im_good, sum(im_deg) AS im_deg,
    sum(vq_n) AS vq_n, sum(vq_good) AS vq_good, sum(vq_deg) AS vq_deg"""
VOICE_SUMS = """
    sum(elig) AS v_elig, sum(ok) AS v_ok,
    sum(setup_n) AS setup_n, sum(setup_good) AS setup_good, sum(setup_deg) AS setup_deg,
    sum(drop_radio) AS v_drop"""

# usage score column → event count used to mix usages
# v3 · dimensions that pointed the wrong way on the homemade pairs are left out,
# usages mixed with fixed weights (messaging and VoIP were the only clear signals)
V3_DROP = tuple(x for x in os.environ.get("T3_V3_DROP", "m_d_thr,m_v_setup").split(",") if x)
V3_UW = {k: float(v) for k, v in (x.split(":") for x in
         os.environ.get("T3_V3_UW", "s_im:0.30,s_voip:0.20,s_voice:0.20,s_data:0.15,s_stream:0.15").split(","))}

IM_EXTRA = float(os.environ.get("T3_IM_EXTRA", 0.3))   # v4 / v6: extra weight of messaging delay

USAGES = {"s_voice": "v_elig", "s_data": "rtt_n", "s_stream": "str_n", "s_im": "im_n", "s_voip": "vq_n"}


def daily(con, day_max=None):
    """one row per customer × day, counts summed over cells and technologies"""
    where = f"WHERE day <= DATE '{day_max}'" if day_max is not None else ""
    up = con.sql(f"SELECT msisdn, day, {UP_SUMS} FROM read_parquet('{OUT}/up_*_mdrc.parquet') {where} GROUP BY msisdn, day").df()
    vo = con.sql(f"SELECT msisdn, day, {VOICE_SUMS} FROM '{OUT}/voice_mdtc.parquet' {where} GROUP BY msisdn, day").df()
    d = up.merge(vo, on=["msisdn", "day"], how="outer")
    num = d.columns.difference(["msisdn", "day"])
    d[num] = d[num].fillna(0)
    return d


def marks(df, min_n, drop=()):
    """guide marks, usage scores and QoE on summed counts (any level: period or day).
    drop: dimension names left out of their usage score (weights renormalised)."""
    def mark(good, deg, n):
        m = 100 * (good + 0.5 * deg) / n.where(n > 0)
        return m.where(n >= min_n)

    def use(name):
        return o[name] * np.nan if name in drop else o[name]

    def binary(bad, n):
        return mark(n - bad, 0, n)

    def usage(parts):
        w = pd.Series({k: v[1] for k, v in parts.items()}, dtype=float)
        m = pd.DataFrame({k: v[0] for k, v in parts.items()})
        present = m.notna().astype(float) * w
        return (m.fillna(0) * w).sum(axis=1) / present.sum(axis=1).replace(0, np.nan)

    o = pd.DataFrame(index=df.index)
    # voice · guide 30 / 15 / 25 (MOS 30 not available per call → left out, weights renormalised)
    o["m_v_success"] = binary(df.v_elig - df.v_ok, df.v_elig)
    o["m_v_setup"] = mark(df.setup_good, df.setup_deg, df.setup_n)
    o["m_v_nodrop"] = binary(df.v_drop, df.v_ok)
    o["s_voice"] = usage({"a": (use("m_v_success"), 30), "b": (use("m_v_setup"), 15), "c": (use("m_v_nodrop"), 25)})
    # data · guide 25 / 25 / 35 / 15
    o["m_d_success"] = binary(df.try_fail, df.try_n)
    o["m_d_latency"] = mark(df.rtt_good, df.rtt_deg, df.rtt_n)
    o["m_d_thr"] = mark(df.thr_good, df.thr_deg, df.thr_n)
    o["m_d_nocut"] = binary(df.cut_bad, df.rt_n)
    o["s_data"] = usage({"a": (use("m_d_success"), 25), "b": (use("m_d_latency"), 25), "c": (use("m_d_thr"), 35),
                         "d": (use("m_d_nocut"), 15)})
    # streaming (buffering only), messaging delay, VoIP quality
    o["s_stream"] = mark(df.str_good, df.str_deg, df.str_n)
    o["s_im"] = mark(df.im_good, df.im_deg, df.im_n)
    o["s_voip"] = mark(df.vq_good, df.vq_deg, df.vq_n)
    S = o[list(USAGES)]
    Wt = pd.DataFrame({u: df[c] for u, c in USAGES.items()}).where(S.notna(), 0)
    o["qoe"] = (S.fillna(0) * Wt).sum(axis=1) / Wt.sum(axis=1).replace(0, np.nan)
    return o


def pct_within(df, col, higher_is_better=True):
    """percentile 0-1 inside the customer's product (NaN stays NaN)"""
    s = df[col] if higher_is_better else -df[col]
    return s.groupby(df["product"]).rank(pct=True)


def compute(con, cust, day_max=None, w=W, bad_q=BAD_Q):
    """cust: msisdn, product. Returns one row per customer with every mark, v1 and v2."""
    d = daily(con, day_max)
    d = d[d.msisdn.isin(cust.msisdn)]

    tot = d.drop(columns="day").groupby("msisdn").sum()
    per = pd.concat([tot[["up_n", "v_elig"]], marks(tot, MIN_EVENTS)], axis=1)
    per["active_days"] = d.groupby("msisdn").day.nunique()

    # daily QoE → bad days and worst day
    dm = marks(d, MIN_DAY)[["qoe"]].assign(msisdn=d.msisdn.values).dropna()
    dm = dm.merge(cust[["msisdn", "product"]], on="msisdn")
    thr = dm.groupby("product").qoe.quantile(bad_q)
    dm["bad"] = dm.qoe < dm["product"].map(thr)
    g = dm.groupby("msisdn")
    per["days_scored"] = g.size()
    per["bad_share"] = g.bad.mean()
    per["worst_day"] = g.qoe.min()

    df = cust.merge(per.reset_index(), on="msisdn", how="left")
    df[["up_n", "v_elig", "active_days"]] = df[["up_n", "v_elig", "active_days"]].fillna(0)
    df["evaluated"] = df.qoe.notna()

    # v1 · guide formula, missing → product median
    df["v1"] = df.qoe.fillna(df.groupby("product").qoe.transform("median")).clip(0, 100)

    # v3 · v1 without the backward dimensions, usages mixed with fixed weights V3_UW
    o3 = marks(tot, MIN_EVENTS, drop=V3_DROP)
    U = o3[list(V3_UW)]
    wu = pd.Series(V3_UW)
    q3 = (U.fillna(0) * wu).sum(axis=1) / (U.notna().astype(float) * wu).sum(axis=1).replace(0, np.nan)
    df = df.merge(q3.rename("qoe3").reset_index(), on="msisdn", how="left")
    df["v3"] = df.qoe3.fillna(df.groupby("product").qoe3.transform("median")).clip(0, 100)

    # v4 · v1 + messaging delay counted again with weight IM_EXTRA (the one consistent signal)
    # v5 · v1 without call setup time (pointed the wrong way in both runs)
    # v6 · v5 + messaging extra
    q5 = marks(tot, MIN_EVENTS, drop=("m_v_setup",)).qoe
    df = df.merge(q5.rename("qoe5").reset_index(), on="msisdn", how="left")
    for v, base in (("v4", "qoe"), ("v6", "qoe5")):
        mix = (1 - IM_EXTRA) * df[base] + IM_EXTRA * df.s_im
        df[f"qoe_{v}"] = mix.fillna(df[base])
    df["qoe_v5"] = df.qoe5
    for v in ("v4", "v5", "v6"):
        q = df[f"qoe_{v}"]
        df[v] = q.fillna(q.groupby(df["product"]).transform("median")).clip(0, 100)

    # v7 · v1 as a percentile inside the product (same order, evenly spread 0-100 → Pearson ≈ Spearman)
    df["v7"] = 100 * df.v1.groupby(df["product"]).rank(pct=True)

    # v8 · stretch the bad tail: deficit squared (a customer at 60 falls much further than one at 85)
    # v9 · the opposite (square root of the deficit), to check the direction
    deficit = (100 - df.v1) / 100
    df["v8"] = 100 * (1 - deficit ** 2)
    df["v9"] = 100 * (1 - deficit ** 0.5)

    # v10-v12 · one shape per product (power of the deficit), then each product's scores put on the same
    # mean / spread (70 ± 15) so mobile and Maxbox mix fairly; the order inside a product never changes
    def shaped(powers, mean=70, sd=15):
        sc = pd.Series(np.nan, index=df.index)
        for prod, pw in powers.items():
            m = df["product"] == prod
            sc[m] = 100 * (1 - deficit[m] ** pw)
        z = (sc - sc.groupby(df["product"]).transform("mean")) / sc.groupby(df["product"]).transform("std")
        return (mean + sd * z).clip(0, 100)
    df["v10"] = shaped({"mobile": 0.5, "maxbox": 2.0})
    df["v11"] = shaped({"mobile": 0.5, "maxbox": 1.0})
    df["v12"] = shaped({"mobile": 0.5, "maxbox": 0.5})
    df["v13"] = shaped({"mobile": 0.5, "maxbox": 2.0}, mean=60, sd=8)     # v10 without clipping the tail

    # v2 · level + repetition + worst moment, as percentiles within the product
    parts = pd.DataFrame({
        "level": pct_within(df, "qoe"),
        "repeat": pct_within(df, "bad_share", higher_is_better=False),
        "worst": pct_within(df, "worst_day"),
    })
    wv = pd.Series(dict(zip(parts.columns, w)))
    present = parts.notna().astype(float) * wv
    comb = (parts.fillna(0) * wv).sum(axis=1) / present.sum(axis=1).replace(0, np.nan)
    df["p_level"], df["p_repeat"], df["p_worst"] = parts.level, parts.repeat, parts.worst
    df["v2"] = (100 * comb.fillna(0.5)).clip(0, 100)
    return df
