"""T3 · round 3: is the "active in October" signal really INSTABILITY (dormant → back → gone)?
  r1 reactivated   flag_30 = 1 in Oct but 0 in Aug or Sep                     (more = at risk)
  r2 volatility    number of month-to-month changes of (status, flag_30) in 2026 (more = at risk)
  r3 contract      contrat_change summed over 2026                            (more = at risk)
  r4 rev_swing     |log(Oct revenue / mean Jul-Sep)|  (change either way)      (more = at risk)
Each = 100 × percentile inside the product, healthier = higher. Prints aggregates only.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
n = lambda c: f"coalesce(TRY_CAST({c} AS DOUBLE), 0)"

m = con.sql(f"""
SELECT msisdn, month, lower(contract_status) || CAST({n('flag_30')} AS INT) AS state,
       {n('flag_30')} AS f30, {n('contrat_change')} AS cc, {n('revenu_total')} AS rev
FROM '{OUT}/bss_t3.parquet' ORDER BY msisdn, month""").df()
m["changed"] = m.groupby("msisdn").state.shift().ne(m.state) & m.groupby("msisdn").state.shift().notna()
w = m.pivot_table(index="msisdn", columns="month", values="f30")
feat = pd.DataFrame({
    "reactivated": ((w["202610"] == 1) & ((w["202609"] == 0) | (w["202608"] == 0))).astype(int),
    "volatility": m.groupby("msisdn").changed.sum(),
    "contract": m.groupby("msisdn").cc.sum(),
})
rev = m.pivot_table(index="msisdn", columns="month", values="rev")
feat["rev_swing"] = np.abs(np.log((rev["202610"] + 1) / (rev[["202607", "202608", "202609"]].mean(axis=1) + 1)))
df = cust.merge(feat.reset_index(), on="msisdn", how="left")

print("share ≠ 0 per product:")
print(df.groupby("product")[["reactivated", "volatility", "contract", "rev_swing"]].agg(lambda x: (x.fillna(0) != 0).mean()).round(3))
print("Oct state per product:", m[m.month == "202610"].merge(cust).groupby("product").state.value_counts(normalize=True).round(3).to_dict())

for name, col in {"r1": "reactivated", "r2": "volatility", "r3": "contract", "r4": "rev_swing"}.items():
    df["score"] = (100 * (-df[col]).groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} {col} → submission_t3_{name}.csv")
