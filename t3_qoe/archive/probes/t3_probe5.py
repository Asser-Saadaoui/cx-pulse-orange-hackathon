"""T3 · round 5 of one-signal probes: context of the line and recent churn flags.
Group churn rate = share of the group's customer-months flagged churned (own product), Jan-Sep 2026,
smoothed toward the product's overall rate: (churned + 20 × overall) / (months + 20). A plain average, no model.
  t1  point of sale (entity_name) churn rate        t2  sales channel (entity_type_name) churn rate
  t3  home site (site) churn rate                   t4  governorate (localisation) churn rate
  t5  customer group (prgname) churn rate           t6  churn flag in October (own product)
  t7  churn flag in September                       t8  October state = deactivated unused (d0)
  t9  October state = suspended unused (s0)         t10 state changed between September and October
Score = 100 × percentile inside the product of the value as written. Prints aggregates only.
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
SELECT msisdn, month, product, entity_name, entity_type_name, site, localisation, prgname,
       lower(contract_status) || CAST({n('flag_30')} AS INT) AS state,
       CASE WHEN product = 'mobile' THEN {n('churn_mobile')} ELSE {n('churn_max')} END AS churned
FROM '{OUT}/bss_t3.parquet'""").df()
o = m[m.month == "202610"].set_index("msisdn")
hist = m[m.month <= "202609"]
overall = hist.groupby("product").churned.mean()


def group_rate(col):
    g = hist.groupby(["product", col]).churned.agg(["sum", "count"]).reset_index()
    g["rate"] = (g["sum"] + 20 * g["product"].map(overall)) / (g["count"] + 20)
    key = o[["product", col]].reset_index()
    r = key.merge(g[["product", col, "rate"]], on=["product", col], how="left").set_index("msisdn").rate
    print(f"  {col:17} groups {g.shape[0]:6,} · rate p10/p50/p90 {g.rate.quantile([.1, .5, .9]).round(3).tolist()}")
    return r


print("group churn rates (Jan-Sep):")
S = pd.DataFrame({
    "t1": group_rate("entity_name"), "t2": group_rate("entity_type_name"), "t3": group_rate("site"),
    "t4": group_rate("localisation"), "t5": group_rate("prgname"),
})
flag = m.pivot_table(index="msisdn", columns="month", values="churned")
st = m.pivot_table(index="msisdn", columns="month", values="state", aggfunc="first")
S["t6"], S["t7"] = flag["202610"], flag["202609"]
S["t8"] = (o.state == "d0").astype(float)
S["t9"] = (o.state == "s0").astype(float)
S["t10"] = (st["202610"] != st["202609"]).astype(float)
df = cust.merge(S.reset_index(names="msisdn"), on="msisdn", how="left")
print("share ≠ 0 / non-missing (mobile, maxbox):")
print(df.groupby("product")[list(S)].agg(lambda x: f"{(x.fillna(0) != 0).mean():.3f}/{x.notna().mean():.2f}").T.to_string())
for c in S:
    df["score"] = (100 * df[c].groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{c}.csv", index=False)
print("written:", list(S))
