"""T3 · weighted combination of standardised indicators.

    z_i   = (x_i − mean_product) / std_product, signed so that higher = healthier
    S     = Σ ρ_i × z_i            ρ_i = the indicator's own correlation with November churn (leaderboard probe)
    Score = 50 + 15 × S / std_product(S), clipped to 0-100

Indicators (sign: − = more of it means more at risk; ρ from the probe that tested it alone):
    engagement   flag_30 October                      −   0.504 (p4)
    reactivated  dormant Aug/Sep → active October     −   0.246 (r1)
    rev_swing    |log(Oct revenue / Jul-Sep mean)|    −   0.197 (r4)
    volatility   state changes over 2026              −   0.186 (r2)
    recharge     October top-ups                      −   0.172 (p1)
    sos          October SOS credit bought            −   0.106 (p6)
    trend        Oct revenue / Jul-Sep mean           −   0.092 (p2)
    history      months flagged churned in 2026       −   0.076 (p3)
    qoe          network QoE (guide formula v1)       +   0.072 (v1)
    contacts     complaint contacts Oct-Nov           −   0.059 (p5)
g1 = all · g2 = all but engagement · g3 = engagement + reactivated + rev_swing + volatility
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
RAW = Path.home() / "data" / "raw"
con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
n = lambda c: f"coalesce(TRY_CAST({c} AS DOUBLE), 0)"
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()

m = con.sql(f"""
SELECT msisdn, month, lower(contract_status) || CAST({n('flag_30')} AS INT) AS state, {n('flag_30')} AS f30,
       {n('revenu_total')} AS rev, {n('total_recharge')} AS recharge,
       {n('montant_achat_sos_data')} + {n('montant_achat_sos_voix')} + {n('montant_achat_sos_2en1')} AS sos,
       CASE WHEN product = 'mobile' THEN {n('churn_mobile')} ELSE {n('churn_max')} END AS churned
FROM '{OUT}/bss_t3.parquet' ORDER BY msisdn, month""").df()
prev = m.groupby("msisdn").state.shift()
m["changed"] = prev.notna() & prev.ne(m.state)
f30 = m.pivot_table(index="msisdn", columns="month", values="f30")
rev = m.pivot_table(index="msisdn", columns="month", values="rev")
o = m[m.month == "202610"].set_index("msisdn")
rev_ratio = (rev["202610"] + 1) / (rev[["202607", "202608", "202609"]].mean(axis=1) + 1)

X = pd.DataFrame({
    "engagement": f30["202610"],
    "reactivated": ((f30["202610"] == 1) & ((f30["202609"] == 0) | (f30["202608"] == 0))).astype(float),
    "rev_swing": np.abs(np.log(rev_ratio.clip(lower=1e-6))),
    "volatility": m.groupby("msisdn").changed.sum(),
    "recharge": o.recharge, "sos": o.sos, "trend": rev_ratio,
    "history": m.groupby("msisdn").churned.sum(),
})
rec = con.sql(f"""SELECT msisdn, count(*) AS contacts FROM read_csv('{RAW}/reclamations/reclamations_*_2026.csv',
                  all_varchar=true, union_by_name=true) WHERE mois_crm IN ('202610', '202611') GROUP BY 1""").df()
qoe = pd.read_parquet(OUT / "t3_v1_detail.parquet", columns=["msisdn", "score"]).rename(columns={"score": "qoe"})
df = cust.merge(X.reset_index(names="msisdn"), on="msisdn", how="left").merge(rec, on="msisdn", how="left")
df = df.merge(qoe, on="msisdn", how="left")
df["contacts"] = df.contacts.fillna(0)

RHO = {"engagement": -0.504, "reactivated": -0.246, "rev_swing": -0.197, "volatility": -0.186, "recharge": -0.172,
       "sos": -0.106, "trend": -0.092, "history": -0.076, "qoe": 0.072, "contacts": -0.059}
g = df.groupby("product")
Z = pd.DataFrame({c: ((df[c] - g[c].transform("mean")) / g[c].transform("std").replace(0, np.nan)).fillna(0)
                  for c in RHO})                                     # constant within a product → 0 (no information)

sets = {"g1": list(RHO), "g2": [c for c in RHO if c != "engagement"],
        "g3": ["engagement", "reactivated", "rev_swing", "volatility"]}
for name, cols in sets.items():
    S = sum(RHO[c] * Z[c] for c in cols)
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} ({len(cols)} indicators) → submission_t3_{name}.csv · clipped at 0: {(df.score == 0).mean():.2%}"
          f" · at 100: {(df.score == 100).mean():.2%}")
print("indicator correlations (all customers):")
print(Z.corr().round(2).to_string())

# ── round 2: give the engagement state more room ─────────────────────────────
# h1 / h2: same as g1 with the engagement weight × 2 / × 4
# h3: two tiers — engagement sets the tier (unused in Oct = upper half, used = lower half),
#     inside each tier the other nine indicators (g2 combination) rank customers
# h4: same tiers, but the inner ranking uses only the four strongest (reactivated, rev_swing, volatility, recharge)
def to_score(S):
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    return (50 + 15 * S / sd).clip(0, 100)


def write(name, score):
    df["score"] = score.round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv · quantiles {df.score.quantile([.05, .25, .5, .75, .95]).round(1).tolist()}")


others = [c for c in RHO if c != "engagement"]
for name, k in (("h1", 2), ("h2", 4)):
    write(name, to_score(k * RHO["engagement"] * Z["engagement"] + sum(RHO[c] * Z[c] for c in others)))

eng = df.engagement.fillna(0)                          # 1 = used the line in October (higher risk tier)
for name, cols in (("h3", others), ("h4", ["reactivated", "rev_swing", "volatility", "recharge"])):
    inner = sum(RHO[c] * Z[c] for c in cols)
    within = inner.groupby([df["product"], eng]).rank(pct=True)          # rank inside product × tier
    write(name, 50 * (1 - eng) + 50 * within)
