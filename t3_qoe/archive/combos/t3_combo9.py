"""T3 · d3 + November call behaviour (weights = probe scores), same calibration as d3
(Maxbox shifted −7.5, its spread × 0.6):
  j1  + failed outgoing calls (e2 −0.118) + days since last outgoing call (e5 +0.138)
  j2  j1 with these two weights doubled
  j3  j1 + failed data sessions (e3 +0.055) + empty data sessions (e4 +0.041)
"""
from pathlib import Path

import numpy as np
import pandas as pd

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])                                    # m1 set-up: df, Z, RHO, z, ladder, rest
for c in ["x3", "x5", "e2", "e3", "e4", "e5"]:
    df[c] = pd.read_csv(OUT / f"submission_t3_{c}.csv").set_index("msisdn").score.reindex(df.msisdn).values
    Z[c] = z(c)
RHO.update({"x3": -0.336, "x5": 0.120, "qoe": 2 * RHO["qoe"]})       # y8 network layer
df["eng_m"] = ladder(-0.5, -0.25, 0.0)
mob = df["product"].eq("mobile").values
for name, w in (("j1", {"e2": -0.118, "e5": 0.138}), ("j2", {"e2": -0.236, "e5": 0.276}),
                ("j3", {"e2": -0.118, "e5": 0.138, "e3": 0.055, "e4": 0.041})):
    RHO.update(w)
    S = 4 * -0.504 * z("eng_m") + rest(("x3", "x5", *w))
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    y = 50 + 15 * S / sd
    sc = np.where(mob, y, 50 - 7.5 + 0.6 * (y - 50))
    df["score"] = np.clip(sc, 0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
# check: rebuilding d3 from this script must match the d3 file
