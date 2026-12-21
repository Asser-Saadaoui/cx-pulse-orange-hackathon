"""T3 · round 4 of combinations, on top of k4 (0.5675).
Engagement history: the 3-level state (unused 0 · used 1 · used but suspended 2) per month, summed.
  l1  eng = state Oct + state Sep                       (k4 used flag_30 Sep, not the 3-level state)
  l2  eng = state Oct + state Sep + 0.5 × state Aug     (older months count less)
  l3  k4 with the engagement weight × 6 instead of × 4
  l4  k4 with "used but suspended" = 3 instead of 2
Other indicators as in k4.
"""
from pathlib import Path

import numpy as np
import pandas as pd

exec(open(Path(__file__).with_name("t3_combo2.py")).read().split("def write(")[0])   # df, Z, RHO, z, others, m

lvl = lambda s, susp=2.0: np.where(s == "s1", susp, np.where(s.str.endswith("1"), 1.0, 0.0))
S3 = m.assign(l=lvl(m.state)).pivot_table(index="msisdn", columns="month", values="l")
get = lambda mo: S3[mo].reindex(df.msisdn).fillna(0).values
df["eng_l1"] = get("202610") + get("202609")
df["eng_l2"] = get("202610") + get("202609") + 0.5 * get("202608")
st = o.state.reindex(df.msisdn)
df["eng3_s3"] = np.where(st == "s1", 3.0, np.where(st.fillna("").str.endswith("1"), 1.0, 0.0))
df["eng_l4"] = df.eng3_s3 + df.f30_sep.fillna(0)
for c in ["eng_l1", "eng_l2", "eng_l4"]:
    Z[c] = z(c)
rest = lambda: sum(RHO[c] * Z[c] for c in others + ["in_share", "bonus"])
E = -0.504


def write(name, S):
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")


write("l1", 4 * E * Z["eng_l1"] + rest())
write("l2", 4 * E * Z["eng_l2"] + rest())
write("l3", 6 * E * Z["eng_sum"] + rest())
write("l4", 4 * E * Z["eng_l4"] + rest())
