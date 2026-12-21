"""T3 · around y7 (0.5777 = 2G/3G × 2, QoE × 2, call success × 2):
  y8  2G/3G × 3, QoE × 2, call success × 2
  y9  2G/3G × 3, QoE × 3, call success × 3     y10  2G/3G × 2, QoE × 3, call success × 3
"""
from pathlib import Path

import pandas as pd

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])
for c in ["x3", "x5"]:
    df[c] = pd.read_csv(OUT / f"submission_t3_{c}.csv").set_index("msisdn").score.reindex(df.msisdn).values
    Z[c] = z(c)
df["eng_m"] = ladder(-0.5, -0.25, 0.0)
qoe0 = RHO["qoe"]
for name, w, qoe in (("y8", {"x3": -0.336, "x5": 0.120}, 2 * qoe0), ("y9", {"x3": -0.336, "x5": 0.180}, 3 * qoe0),
                     ("y10", {"x3": -0.224, "x5": 0.180}, 3 * qoe0)):
    RHO.update(w)
    RHO["qoe"] = qoe
    S = 4 * -0.504 * z("eng_m") + rest(tuple(w))
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
