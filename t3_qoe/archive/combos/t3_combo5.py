"""T3 · w1 = m1 + three SmartCare context indicators (weight = probe score, sign from the probe):
    away from home site (u4 +0.099) · distinct phones (u2 −0.068) · roaming share (u1 −0.051)
"""
from pathlib import Path

import numpy as np
import pandas as pd

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])                                    # m1 set-up: df, Z, RHO, z, ladder, rest
ctx = pd.concat([pd.read_csv(OUT / f"submission_t3_{c}.csv").set_index("msisdn").score.rename(c)
                 for c in ["u1", "u2", "u4"]], axis=1)              # percentile scores (50 = no data)
for c in ctx:
    df[c] = ctx[c].reindex(df.msisdn).values
    Z[c] = z(c)
RHO.update({"u4": 0.099, "u2": -0.068, "u1": -0.051})
df["eng_m"] = ladder(-0.5, -0.25, 0.0)
S = 4 * -0.504 * z("eng_m") + rest(("u4", "u2", "u1"))
sd = S.groupby(df["product"]).transform("std").replace(0, 1)
df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
df[["msisdn", "score"]].to_csv(OUT / "submission_t3_w1.csv", index=False)
print("w1 → submission_t3_w1.csv")
