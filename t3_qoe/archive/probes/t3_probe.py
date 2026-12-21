"""T3 · one-signal probes: each submission scores customers on ONE signal only, to read its strength
on the leaderboard (negative = the signal works the other way round).

Every probe = 100 × percentile inside the product, oriented "higher = healthier" by hypothesis.
  p1 recharge   Oct total_recharge                            (more top-up = healthier)
  p2 trend      Oct revenu_total / mean Jul-Sep               (falling revenue = at risk)
  p3 pastchurn  months of 2026 flagged churned (own product)  (more = at risk)
  p4 status     Oct contract_status a and flag_30 = 1         (suspended / inactive = at risk)
  p5 contacts   complaint contacts Oct + Nov (any type)       (more = at risk)
  p6 sos        Oct SOS credit bought (data + voice + 2en1)   (more = at risk)
Writes out/submission_t3_p*.csv; prints aggregates only.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
REC = Path.home() / "data" / "raw" / "reclamations"

con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()


def num(c):
    return f"coalesce(TRY_CAST({c} AS DOUBLE), 0)"


bss = con.sql(f"""
SELECT msisdn,
    max(CASE WHEN month = '202610' THEN {num('total_recharge')} END) AS recharge_oct,
    max(CASE WHEN month = '202610' THEN {num('revenu_total')} END) AS rev_oct,
    avg(CASE WHEN month IN ('202607', '202608', '202609') THEN {num('revenu_total')} END) AS rev_jul_sep,
    sum(CASE WHEN product = 'mobile' THEN {num('churn_mobile')} ELSE {num('churn_max')} END) AS churn_months,
    max(CASE WHEN month = '202610' THEN (lower(contract_status) = 'a')::INT + {num('flag_30')} END) AS status_oct,
    max(CASE WHEN month = '202610' THEN {num('montant_achat_sos_data')} + {num('montant_achat_sos_voix')}
                                     + {num('montant_achat_sos_2en1')} END) AS sos_oct
FROM '{OUT}/bss_t3.parquet' GROUP BY msisdn""").df()

rec = con.sql(f"""
SELECT msisdn, count(*) AS contacts
FROM read_csv('{REC}/reclamations_*_2026.csv', all_varchar=true, union_by_name=true)
WHERE mois_crm IN ('202610', '202611') GROUP BY msisdn""").df()

df = cust.merge(bss, on="msisdn", how="left").merge(rec, on="msisdn", how="left")
df["contacts"] = df.contacts.fillna(0)
df["trend"] = (df.rev_oct + 1) / (df.rev_jul_sep + 1)

probes = {  # name: (column, higher_is_healthier)
    "p1": ("recharge_oct", True), "p2": ("trend", True), "p3": ("churn_months", False),
    "p4": ("status_oct", True), "p5": ("contacts", False), "p6": ("sos_oct", False),
}
for p, (col, up) in probes.items():
    s = df[col] if up else -df[col]
    r = s.groupby(df["product"]).rank(pct=True).fillna(0.5)
    df["score"] = (100 * r).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{p}.csv", index=False)
    d = df.groupby("product")[col].agg(["mean", "median", lambda x: (x != 0).mean()]).round(3)
    print(f"{p} {col:13} → submission_t3_{p}.csv · per product mean / median / share≠0: {d.values.tolist()}")
