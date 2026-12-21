"""T3 · product calibration of y8 (score checked on both products pooled, 50 % churners in each):
  c1  mobile = y8 · Maxbox = constant (its mean)   → how much mobile alone explains
  c2  Maxbox = y8 · mobile = constant (its mean)   → how much Maxbox alone explains
  c3  y8 with Maxbox shifted +6      c4  y8 with Maxbox shifted −6
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
df = cust.merge(pd.read_csv(OUT / "submission_t3_y8.csv"), on="msisdn")
mob = df["product"].eq("mobile")
print("y8 mean/sd by product:", df.groupby("product").score.agg(["mean", "std"]).round(2).to_dict())
variants = {
    "c1": np.where(mob, df.score, df.score[~mob].mean()),
    "c2": np.where(~mob, df.score, df.score[mob].mean()),
    "c3": np.where(mob, df.score, df.score + 6),
    "c4": np.where(mob, df.score, df.score - 6),
}
for name, sc in variants.items():
    out = pd.DataFrame({"msisdn": df.msisdn, "score": np.clip(sc, 0, 100).round(3)})
    assert len(out) == len(cust) == out.msisdn.nunique() and out.score.between(0, 100).all()
    out.to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
