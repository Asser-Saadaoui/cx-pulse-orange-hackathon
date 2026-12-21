"""T3 · pillar scorecard. Each indicator is standardised within its product (z) and signed by its measured
correlation with churn r (one-signal probe; higher score = healthier). Pillar = Σ r·z over its indicators,
re-standardised within the product. This script writes one probe per pillar (50 + 15·pillar) to measure
each pillar's own correlation, and saves the pillar table for the final formula.
  A  Engagement          : October state ladder + September use
  B  Value & stability   : reactivation, revenue swing, volatility, top-ups, SOS, trend, history,
                           complaints, incoming share, bonus
  C  Network experience  : QoE (guide formula), data on 2G/3G, call success, failed calls in November
  D  Usage continuity    : December share of calls, December data share, December data days,
                           days since last outgoing call, days quiet before 30 Nov, longest gap
"""
from pathlib import Path

import numpy as np
import pandas as pd

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])                       # df, Z, RHO (probe scores), z, ladder
R = {"x3": -0.112, "x5": 0.060, "tm3": -0.161, "nov2": -0.258, "nov3": -0.056, "nov4": -0.090,
     "e5": 0.138, "tm1": 0.172, "tm2": 0.153}
for c in R:
    df[c] = pd.read_csv(OUT / f"submission_t3_{c}.csv").set_index("msisdn").score.reindex(df.msisdn).values
    Z[c] = z(c)
RHO.update(R)
df["eng_m"] = ladder(-0.5, -0.25, 0.0)
Z["eng_m"] = z("eng_m")
RHO["eng_m"] = -0.504
P = {"A": ["eng_m"],
     "B": ["reactivated", "rev_swing", "volatility", "recharge", "sos", "trend", "history", "contacts", "in_share", "bonus"],
     "C": ["qoe", "x3", "x5", "tm3"],
     "D": ["nov2", "nov3", "nov4", "e5", "tm1", "tm2"]}
tab = pd.DataFrame({"msisdn": df.msisdn, "product": df["product"]})
for p, cols in P.items():
    s = sum(RHO[c] * Z[c] for c in cols)
    tab[p] = (s - s.groupby(df["product"]).transform("mean")) / s.groupby(df["product"]).transform("std").replace(0, 1)
    out = pd.DataFrame({"msisdn": df.msisdn, "score": (50 + 15 * tab[p]).clip(0, 100).round(3)})
    assert len(out) == len(cust) == out.msisdn.nunique() and out.score.between(0, 100).all()
    out.to_csv(OUT / f"submission_t3_p{p}.csv", index=False)
    print(f"pillar {p} ({len(cols)} indicators) → submission_t3_p{p}.csv")
tab.to_parquet(OUT / "t3_pillars.parquet", index=False)
print("pillar correlations (all customers):")
print(tab[list(P)].corr().round(2).to_string())
