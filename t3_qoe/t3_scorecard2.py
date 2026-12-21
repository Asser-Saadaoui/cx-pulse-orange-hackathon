"""T3 · pillar scorecard, weight = r² (share of churn variance each pillar explains).
  F3  w ∝ r²; each product centred on its customers with QoE data
  F4  F3 + Maxbox spread × 0.6 (Maxbox score alone explains almost no churn: 0.014 vs mobile 0.567)
Also prints the pillar shares jn3 uses in effect (least squares of jn3 on the pillars, mobile).
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
tab = pd.read_parquet(OUT / "t3_pillars.parquet")
jn3 = pd.read_csv(OUT / "submission_t3_jn3.csv").set_index("msisdn").score.reindex(tab.msisdn).values
mob = tab["product"].eq("mobile").values
X = np.c_[tab.loc[mob, ["A", "B", "C", "D"]].values, np.ones(mob.sum())]
b = np.linalg.lstsq(X, jn3[mob], rcond=None)[0][:4]
print("jn3 effective pillar shares (mobile):", dict(zip("ABCD", (b / b.sum()).round(3))))
seen = set(con.sql(f"""SELECT DISTINCT msisdn FROM read_parquet('{OUT}/up_*_mdrc.parquet')
                       UNION SELECT DISTINCT msisdn FROM '{OUT}/voice_mdtc.parquet'""").df().msisdn)
qd = tab.msisdn.isin(seen)
r = np.array([0.5206, 0.3376, 0.1810, 0.2718])
w = r ** 2
print("r² shares:", dict(zip("ABCD", (w / w.sum()).round(3))))
S = pd.Series(tab[["A", "B", "C", "D"]].values @ w, index=tab.index)
g = tab["product"]
mu = S[qd].groupby(g[qd]).mean()
y = 50 + 15 * (S - g.map(mu)) / S.groupby(g).transform("std")
for name, k in (("F3", 1.0), ("F4", 0.6)):
    sc = np.where(mob, y, 50 + k * (y - 50))
    out = pd.DataFrame({"msisdn": tab.msisdn, "score": np.clip(sc, 0, 100).round(3)})
    assert len(out) == 109465 == out.msisdn.nunique() and out.score.between(0, 100).all()
    out.to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
