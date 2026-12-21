"""T3 · round 4 of one-signal probes: BSS columns not tested yet.
Score = 100 × percentile inside the product of the signal as written (sign read from the leaderboard).
  s1  flag_facturation, October
  s2  incoming share of voice, October: total_in / (usage_voix + total_in)
  s3  total_transfert (data received from others), October
  s4  total_bonus, October
  s5  voice usage trend: usage_voix Oct / mean Jul-Sep
  s6  data usage trend: total_usage_data Oct / mean Jul-Sep
  s7  flag_30 in September
  s8  months of 2026 with flag_30 = 1
  s9  October state = suspended but used (s1)
  s10 October state = active but unused (a0)
Prints aggregates only.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
n = lambda c: f"coalesce(TRY_CAST({c} AS DOUBLE), 0)"
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
m = con.sql(f"""
SELECT msisdn, month, lower(contract_status) || CAST({n('flag_30')} AS INT) AS state, {n('flag_30')} AS f30,
       {n('flag_facturation')} AS fact, {n('usage_voix')} AS vout, {n('total_in')} AS vin,
       {n('total_transfert')} AS transf, {n('total_bonus')} AS bonus, {n('total_usage_data')} AS data
FROM '{OUT}/bss_t3.parquet'""").df()
P = lambda c: m.pivot_table(index="msisdn", columns="month", values=c)
o = m[m.month == "202610"].set_index("msisdn")
vout, data, f30 = P("vout"), P("data"), P("f30")
trend = lambda w: (w["202610"] + 1) / (w[["202607", "202608", "202609"]].mean(axis=1) + 1)
S = pd.DataFrame({
    "s1": o.fact, "s2": o.vin / (o.vin + o.vout).replace(0, np.nan), "s3": o.transf, "s4": o.bonus,
    "s5": trend(vout), "s6": trend(data), "s7": f30["202609"], "s8": f30.sum(axis=1),
    "s9": (o.state == "s1").astype(float), "s10": (o.state == "a0").astype(float),
})
df = cust.merge(S.reset_index(names="msisdn"), on="msisdn", how="left")
print("share ≠ 0 (mobile / maxbox):")
print(df.groupby("product")[list(S)].agg(lambda x: (x.fillna(0) != 0).mean()).round(3).T.to_string())
for c in S:
    df["score"] = (100 * df[c].groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{c}.csv", index=False)
print("written:", list(S))
