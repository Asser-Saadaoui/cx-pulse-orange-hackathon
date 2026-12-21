"""T3 · round 3 of combinations, on top of h2 (0.523).
Engagement becomes a 3-level risk grade from the October state:
    unused (f30 = 0) → 0 · used and active (a1) → 1 · used but suspended (s1) → 2   (s9 probe: −0.34)
  k1  h2 with the 3-level engagement (weight × 4 as in h2)
  k2  k1 + September use (flag_30 Sep, probe s7 −0.375)
  k3  k2 + incoming voice share (s2 −0.132) + bonus data (s4 −0.110)
  k4  k3 with engagement = 3-level grade + September use summed into one indicator (× 4)
"""
from pathlib import Path

import numpy as np
import pandas as pd

exec(open(Path(__file__).with_name("t3_combo.py")).read().split("sets = {")[0])   # df, Z, RHO, m, o, f30

st = o.state.reindex(df.msisdn).values
df["eng3"] = np.where(st == "s1", 2.0, np.where(np.char.endswith(st.astype(str), "1"), 1.0, 0.0))
df["f30_sep"] = f30["202609"].reindex(df.msisdn).values
inc = o.assign(vin=m[m.month == "202610"].set_index("msisdn").get("vin", np.nan))
extra = con.sql(f"""SELECT msisdn, {n('total_in')} AS vin, {n('usage_voix')} AS vout, {n('total_bonus')} AS bonus
                    FROM '{OUT}/bss_t3.parquet' WHERE month = '202610'""").df().set_index("msisdn")
df["in_share"] = (extra.vin / (extra.vin + extra.vout).replace(0, np.nan)).reindex(df.msisdn).values
df["bonus"] = extra.bonus.reindex(df.msisdn).values
df["eng_sum"] = df.eng3 + df.f30_sep.fillna(0)

g = df.groupby("product")
z = lambda c: ((df[c] - g[c].transform("mean")) / g[c].transform("std").replace(0, np.nan)).fillna(0)
for c in ["eng3", "f30_sep", "in_share", "bonus", "eng_sum"]:
    Z[c] = z(c)
RHO.update({"eng3": -0.504, "f30_sep": -0.375, "in_share": -0.132, "bonus": -0.110, "eng_sum": -0.504})
others = [c for c in ["reactivated", "rev_swing", "volatility", "recharge", "sos", "trend", "history", "qoe", "contacts"]]


def write(name, S):
    sd = S.groupby(df["product"]).transform("std").replace(0, 1)
    df["score"] = (50 + 15 * S / sd).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")


base = lambda cols: sum(RHO[c] * Z[c] for c in cols)
write("k1", 4 * RHO["eng3"] * Z["eng3"] + base(others))
write("k2", 4 * RHO["eng3"] * Z["eng3"] + base(others + ["f30_sep"]))
write("k3", 4 * RHO["eng3"] * Z["eng3"] + base(others + ["f30_sep", "in_share", "bonus"]))
write("k4", 4 * RHO["eng_sum"] * Z["eng_sum"] + base(others + ["in_share", "bonus"]))
print("eng3 share per product:", df.groupby("product").eng3.value_counts(normalize=True).round(3).to_dict())
