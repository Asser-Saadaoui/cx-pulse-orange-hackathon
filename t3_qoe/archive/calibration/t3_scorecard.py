"""T3 · final pillar scorecard.
    S = wA·A + wB·B + wC·C + wD·D        (pillars standardised within product, higher = healthier)
    Score = 50 + 15 · (S − mean_QoE) / sd(S)      per product; mean_QoE = mean of S over the product's
                                                  customers with SmartCare data (the evaluated population)
  F1  w = each pillar's measured correlation r           (A .521 · B .338 · C .181 · D .272)
  F2  w = R⁻¹ r  (r corrected for the overlap R between pillars: best linear combination)
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
tab = pd.read_parquet(OUT / "t3_pillars.parquet")
seen = set(con.sql(f"""SELECT DISTINCT msisdn FROM read_parquet('{OUT}/up_*_mdrc.parquet')
                       UNION SELECT DISTINCT msisdn FROM '{OUT}/voice_mdtc.parquet'""").df().msisdn)
qd = tab.msisdn.isin(seen)
r = np.array([0.5206, 0.3376, 0.1810, 0.2718])
R = tab[["A", "B", "C", "D"]].corr().values
for name, w in (("F1", r), ("F2", np.linalg.solve(R, r))):
    print(name, "weights (share):", dict(zip("ABCD", (w / w.sum()).round(3))))
    S = tab[["A", "B", "C", "D"]].values @ w
    S = pd.Series(S, index=tab.index)
    g = tab["product"]
    mu = S[qd].groupby(g[qd]).mean()
    sc = 50 + 15 * (S - g.map(mu)) / S.groupby(g).transform("std")
    out = pd.DataFrame({"msisdn": tab.msisdn, "score": sc.clip(0, 100).round(3)})
    assert len(out) == 109465 == out.msisdn.nunique() and out.score.between(0, 100).all()
    out.to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"  → submission_t3_{name}.csv · mean among QoE customers by product:",
          out[qd].groupby(g[qd]).score.mean().round(1).to_dict())
