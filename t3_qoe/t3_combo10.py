"""T3 · j1 (0.5896) + timing of activity (probe score = weight, d3 calibration kept):
  jn1  + share of successful outgoing calls in December (nov2 −0.258)
  jn2  same with weight doubled
  jn3  jn1 + December share of data volume (nov3 −0.056) + data days in December (nov4 −0.090)
"""
from pathlib import Path

import numpy as np
import pandas as pd

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])
for c in ["x3", "x5", "e2", "e5", "nov2", "nov3", "nov4"]:
    df[c] = pd.read_csv(OUT / f"submission_t3_{c}.csv").set_index("msisdn").score.reindex(df.msisdn).values
    Z[c] = z(c)
RHO.update({"x3": -0.336, "x5": 0.120, "qoe": 2 * RHO["qoe"], "e2": -0.118, "e5": 0.138})   # j1
df["eng_m"] = ladder(-0.5, -0.25, 0.0)
mob = df["product"].eq("mobile").values
for name, w in (("jn1", {"nov2": -0.258}), ("jn2", {"nov2": -0.516}),
                ("jn3", {"nov2": -0.258, "nov3": -0.056, "nov4": -0.090})):
    RHO.update(w)
    S = 4 * -0.504 * z("eng_m") + rest(("x3", "x5", "e2", "e5", *w))
    y = 50 + 15 * S / S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = np.clip(np.where(mob, y, 50 - 7.5 + 0.6 * (y - 50)), 0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
