"""T3 · m1 + network-experience indicators found by the x-probes (weight = probe score):
  y1  m1 + share of data on 2G/3G (x3 −0.112) + call success/no-drop (x5 +0.060)
  y2  m1 + share of data on 2G/3G only
"""
from pathlib import Path

import pandas as pd

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])                                    # m1 set-up: df, Z, RHO, z, ladder, rest
for c in ["x3", "x5"]:
    df[c] = pd.read_csv(OUT / f"submission_t3_{c}.csv").set_index("msisdn").score.reindex(df.msisdn).values
    Z[c] = z(c)
RHO.update({"x3": -0.112, "x5": 0.060})
df["eng_m"] = ladder(-0.5, -0.25, 0.0)
for name, extra in (("y1", ("x3", "x5")), ("y2", ("x3",))):
    S = 4 * -0.504 * z("eng_m") + rest(extra)
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
