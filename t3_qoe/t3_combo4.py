"""T3 · round 5 of combinations: engagement as a 5-level risk ladder of the October state (probes s9 s10 t8 t9).
    d0 deactivated unused · s0 suspended unused · a0 active unused · a1/d1 used · s1 suspended but used
  m1  ladder  d0 −0.5 · s0 −0.25 · a0 0 · used 1 · s1 2      (+ September use, as in k4)
  m2  ladder  d0 −1   · s0 −0.5  · a0 0 · used 1 · s1 2
  m3  m2 + state changed Sep → Oct (t10 −0.170) as an extra indicator
  m4  ladder  d0 −1   · s0 −1    · a0 −0.5 · used 1 · s1 2   + t10
Everything else as in k4 (weight × 4 on engagement, other indicators weighted by their probe score).
"""
from pathlib import Path

import numpy as np
import pandas as pd

exec(open(Path(__file__).with_name("t3_combo2.py")).read().split("def write(")[0])   # df, Z, RHO, z, others, m, o

st = o.state.reindex(df.msisdn).fillna("").values
sep = m[m.month == "202609"].set_index("msisdn").state.reindex(df.msisdn).fillna("").values
df["changed"] = (st != sep).astype(float)
Z["changed"] = z("changed")
RHO["changed"] = -0.170


def ladder(d0, s0, a0):
    lv = np.select([st == "s1", np.char.endswith(st.astype(str), "1"), st == "a0", st == "s0", st == "d0"],
                   [2.0, 1.0, a0, s0, d0], default=0.0)
    return lv + df.f30_sep.fillna(0).values


rest = lambda extra=(): sum(RHO[c] * Z[c] for c in others + ["in_share", "bonus", *extra])


def write(name, eng, extra=()):
    df["eng_m"] = eng
    S = 4 * -0.504 * z("eng_m") + rest(extra)
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")


write("m1", ladder(-0.5, -0.25, 0.0))
write("m2", ladder(-1.0, -0.5, 0.0))
write("m3", ladder(-1.0, -0.5, 0.0), extra=("changed",))
write("m4", ladder(-1.0, -1.0, -0.5), extra=("changed",))
