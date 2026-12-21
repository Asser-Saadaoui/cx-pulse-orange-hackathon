"""T3 · product calibration of y8 on the evaluated population (customers with QoE data):
  d1  each product re-centred to 50 (sd 15) on its customers with SmartCare data
  d2  Maxbox shifted −7.5 (best offset fitted from y8 / c3 / c4)
  d3  d2 with the Maxbox spread × 0.6 (Maxbox ranking is weak: alone 0.014)
  d4  d2 with the Maxbox spread × 1.5
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
seen = set(con.sql(f"""SELECT DISTINCT msisdn FROM read_parquet('{OUT}/up_*_mdrc.parquet')
                       UNION SELECT DISTINCT msisdn FROM '{OUT}/voice_mdtc.parquet'""").df().msisdn)
df = cust.merge(pd.read_csv(OUT / "submission_t3_y8.csv"), on="msisdn")
df["qd"] = df.msisdn.isin(seen)
mob = df["product"].eq("mobile")
st = df[df.qd].groupby("product").score.agg(["mean", "std"])
print("with QoE data:", df.groupby("product").qd.mean().round(3).to_dict(), "· y8 among them:", st.round(2).to_dict())
d1 = 50 + 15 * (df.score - df["product"].map(st["mean"])) / df["product"].map(st["std"])
print("d1 implied Maxbox − mobile shift vs y8:",
      round((st.loc["mobile", "mean"] - 50) - (st.loc["maxbox", "mean"] - 50), 2))
mb = lambda k: np.where(mob, df.score, 50 - 7.5 + k * (df.score - 50))
for name, sc in (("d1", d1), ("d2", mb(1.0)), ("d3", mb(0.6)), ("d4", mb(1.5))):
    out = pd.DataFrame({"msisdn": df.msisdn, "score": np.clip(sc, 0, 100).round(3)})
    assert len(out) == len(cust) == out.msisdn.nunique() and out.score.between(0, 100).all()
    out.to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
