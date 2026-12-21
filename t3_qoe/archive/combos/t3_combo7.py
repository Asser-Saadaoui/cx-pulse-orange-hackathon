"""T3 · around y1 (0.5737 = m1 + 2G/3G data share + call success):
  y3  y1 with the 2G/3G weight doubled (it is nearly independent of the engagement signals)
  y4  y1 + share of voice calls on 2G (vs 3G), weighted −0.112 like data (oldest technology)
"""
from pathlib import Path

import pandas as pd

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])
for c in ["x3", "x5"]:
    df[c] = pd.read_csv(OUT / f"submission_t3_{c}.csv").set_index("msisdn").score.reindex(df.msisdn).values
    Z[c] = z(c)
v2g = con.sql(f"""SELECT msisdn, sum(calls) FILTER (tech = '2G') / sum(calls) AS g2
                  FROM '{OUT}/voice_mdtc.parquet' GROUP BY 1""").df().set_index("msisdn").g2
df["g2"] = v2g.reindex(df.msisdn).values
df["g2"] = (100 * df.g2.groupby(df["product"]).rank(pct=True)).fillna(50)
Z["g2"] = z("g2")
print("voice 2G share: coverage", round(v2g.reindex(df.msisdn).notna().mean(), 3), "median", round(v2g.median(), 3))
df["eng_m"] = ladder(-0.5, -0.25, 0.0)
for name, w in (("y3", {"x3": -0.224, "x5": 0.060}), ("y4", {"x3": -0.112, "x5": 0.060, "g2": -0.112})):
    RHO.update(w)
    S = 4 * -0.504 * z("eng_m") + rest(tuple(w))
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
