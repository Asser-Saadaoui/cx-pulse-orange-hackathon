"""T3 · final formula: the spec's global customer score, every pillar graded with the guide's rule.

    Score = 0.4 × Behaviour + 0.2 × QoS + 0.4 × QoE          (weights imposed by the spec, Output 1)
    pillar = Σ w_i × mark_i / Σ w_i over the indicators that exist (missing → weights renormalised)
    mark   = 100 × (good + 0.5 × degraded) / eligible       (guide §8: good 1 · degraded ½ · bad 0)

QoE        guide formula v1 (voice, data, streaming, messaging, VoIP), see t3_formula.py
QoS        the customer's home site (BSS October `site`):
             4G KPIs of its cells over the QoE window, dictionary thresholds (bon · dégradé · mauvais):
               E-RAB setup ≥98 · 96-98 · <96      RRC setup ≥98 · 97-98 · <97      CSFB ≥98 · 95-98 · <95
               drop ≤1.5 · 1.5-2 · >2             DL user thr ≥5 · 4-5 · <4 Mbit/s
               radio DL delay ≤190 · 190-200 · >200 ms                             CQI ≥7.5 · 7-7.5 · <7
             incidents on the site in the window: none = good · ≤ 24 h = degraded · > 24 h = bad
             QoS = 0.8 × mean KPI mark + 0.2 × incident mark
Behaviour  stability of the relationship (each indicator good / degraded / bad):
             stability   state (status, used-in-30-days) changes over 2026: 0 · 1 · ≥2 or reactivated in Oct
             credit      SOS share of October top-ups: none · ≤ 50 % · > 50 %   (guide: "dépendance SOS > 50 %")
             history     months of 2026 flagged churned: 0 · 1 · ≥2
             complaints  contacts Oct-Nov: 0 · 1-2 · ≥3                          (spec: multi-réclamant ≥ 3)
           f2 adds   engagement  October state: dormant / suspended = good · active unused = degraded
                                  · active and used = bad   (probe p4: strongest link with November churn)
Writes out/submission_t3_f1.csv, out/submission_t3_f2.csv, out/t3_final_detail.parquet; prints aggregates.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
RAW = Path.home() / "data" / "raw"
WIN = ("2026-11-12", "2026-12-10")
con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
n = lambda c: f"coalesce(TRY_CAST({c} AS DOUBLE), 0)"
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()


def grade(x, good, bad, higher_is_better=True):
    """1 / 0.5 / 0 per the dictionary thresholds; NaN stays NaN"""
    x = pd.Series(x, dtype=float)
    if higher_is_better:
        g = np.where(x >= good, 1.0, np.where(x >= bad, 0.5, 0.0))
    else:
        g = np.where(x <= good, 1.0, np.where(x <= bad, 0.5, 0.0))
    return pd.Series(g, index=x.index).where(x.notna())


def pillar(parts):
    """Σ w × mark / Σ w over present marks (marks in 0-1) → 0-100"""
    m = pd.DataFrame({k: v[0] for k, v in parts.items()})
    w = pd.Series({k: v[1] for k, v in parts.items()}, dtype=float)
    return 100 * (m.fillna(0) * w).sum(axis=1) / (m.notna() * w).sum(axis=1).replace(0, np.nan)


# ── QoE pillar (v1) ──────────────────────────────────────────────────────────
qoe = pd.read_parquet(OUT / "t3_v1_detail.parquet", columns=["msisdn", "qoe"])

# ── QoS pillar: 4G cells of the home site ────────────────────────────────────
k = con.sql(f"""
SELECT i.site_code, k.* EXCLUDE (cell) FROM '{OUT}/kpi_4g_window.parquet' k
JOIN (SELECT DISTINCT cell_name, site_code FROM read_csv('{RAW}/inventaire/inventaire_cellules.csv')) i
  ON k.cell = i.cell_name""").df()
cells = pd.DataFrame({
    "site": k.site_code,
    "erab": grade(k.erab_sr_pct, 98, 96), "rrc": grade(k.rrc_sr_pct, 98, 97), "csfb": grade(k.csfb_sr_pct, 98, 95),
    "drop": grade(k.drop_rate_pct, 1.5, 2, False), "thr": grade(k.dl_user_thr_mbps, 5, 4),
    "delay": grade(k.dl_radio_delay_ms, 190, 200, False), "cqi": grade(k.avg_cqi, 7.5, 7),
})
site_kpi = cells.groupby("site").mean().mean(axis=1, skipna=True)          # mean mark over cells, then KPIs
inc = con.sql(f"SELECT site_code AS site, sum(minutes) AS minutes FROM '{OUT}/site_incidents_window.parquet' GROUP BY 1").df()
sites = pd.DataFrame({"kpi": site_kpi})
sites = sites.join(inc.set_index("site"), how="outer")
sites["minutes"] = sites.minutes.fillna(0)
sites["inc"] = grade(sites.minutes, 0, 24 * 60, False)
sites["qos"] = 100 * (0.8 * sites.kpi.fillna(sites.inc) + 0.2 * sites.inc)

# ── Behaviour pillar ─────────────────────────────────────────────────────────
m = con.sql(f"""
SELECT msisdn, month, site, lower(contract_status) AS st, {n('flag_30')} AS f30,
       CASE WHEN product = 'mobile' THEN {n('churn_mobile')} ELSE {n('churn_max')} END AS churned,
       {n('total_recharge')} AS recharge,
       {n('montant_achat_sos_data')} + {n('montant_achat_sos_voix')} + {n('montant_achat_sos_2en1')} AS sos
FROM '{OUT}/bss_t3.parquet' ORDER BY msisdn, month""").df()
m["state"] = m.st + m.f30.astype(int).astype(str)
prev = m.groupby("msisdn").state.shift()
m["changed"] = prev.notna() & prev.ne(m.state)
oct_ = m[m.month == "202610"].set_index("msisdn")
w = m.pivot_table(index="msisdn", columns="month", values="f30")
reactivated = (w["202610"] == 1) & ((w["202609"] == 0) | (w["202608"] == 0))
changes = m.groupby("msisdn").changed.sum()
rec = con.sql(f"""SELECT msisdn, count(*) AS contacts FROM read_csv('{RAW}/reclamations/reclamations_*_2026.csv',
                  all_varchar=true, union_by_name=true) WHERE mois_crm IN ('202610', '202611') GROUP BY 1""").df()

b = pd.DataFrame(index=m.msisdn.unique())
b["changes"] = changes
b["reactivated"] = reactivated.reindex(b.index).fillna(False)
b["stability"] = grade(b.changes, 0, 1, False).where(~b.reactivated, 0.0)
sos_share = oct_.sos / (oct_.sos + oct_.recharge).replace(0, np.nan)
b["credit"] = grade(sos_share.reindex(b.index).fillna(0), 0, 0.5, False)
b["history"] = grade(m.groupby("msisdn").churned.sum().reindex(b.index), 0, 1, False)
b["contacts"] = rec.set_index("msisdn").contacts.reindex(b.index).fillna(0)
b["complaints"] = grade(b.contacts, 0, 2, False)
st = oct_.state.reindex(b.index)
b["engagement"] = np.where(st == "a1", 0.0, np.where(st == "a0", 0.5, 1.0))
b["engagement"] = b.engagement.where(st.notna())
b["site"] = oct_.site.reindex(b.index)

base = {"stability": 1.0, "credit": 1.0, "history": 1.0, "complaints": 1.0}
b["beh_f1"] = pillar({c: (b[c], wt) for c, wt in base.items()})
b["beh_f2"] = pillar({**{c: (b[c], wt) for c, wt in base.items()}, "engagement": (b.engagement, 2.0)})

# ── global score ─────────────────────────────────────────────────────────────
df = cust.merge(qoe, on="msisdn", how="left").merge(b.reset_index(names="msisdn"), on="msisdn", how="left")
df = df.merge(sites[["qos"]].reset_index(names="site"), on="site", how="left")
for f in ("f1", "f2"):
    df[f] = pillar({"beh": (df[f"beh_{f}"] / 100, 0.4), "qos": (df.qos / 100, 0.2), "qoe": (df.qoe / 100, 0.4)})
    df[f] = df[f].fillna(df.groupby("product")[f].transform("median")).clip(0, 100)

print("coverage per pillar:", {c: f"{df[c].notna().mean():.1%}" for c in ["qoe", "qos", "beh_f1"]})
print("pillar means per product:\n", df.groupby("product")[["qoe", "qos", "beh_f1", "beh_f2", "f1", "f2"]].mean().round(1))
print("pillar spread (std) per product:\n", df.groupby("product")[["qoe", "qos", "beh_f1", "beh_f2"]].std().round(1))
print("behaviour indicator marks (share good / degraded / bad):")
for c in ["stability", "credit", "history", "complaints", "engagement"]:
    print(f"  {c:11}", df[c].value_counts(normalize=True).reindex([1.0, 0.5, 0.0]).fillna(0).round(3).tolist())

df.drop(columns=["site"]).to_parquet(OUT / "t3_final_detail.parquet", index=False)
for f in ("f1", "f2"):
    df["score"] = df[f].round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{f}.csv", index=False)
    print(f"{f} → submission_t3_{f}.csv · quantiles {df.score.quantile([.05, .25, .5, .75, .95]).round(1).tolist()}")
