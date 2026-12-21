"""T3 · round 9: timing of activity, November vs December (churn = no billable activity / suspension in November).
  nov1  successful outgoing calls 12-30 Nov (count)
  nov2  share of successful outgoing calls that fall in December
  nov3  share of data volume (kB) in December (1-10 Dec) vs 22-30 Nov
  nov4  days with data > 100 kB in December (1-10 Dec)
  nov5  days with any successful outgoing call in November
Score = 100 × percentile inside the product of the value as written (50 if missing). Aggregates only.
"""
from pathlib import Path

import duckdb
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
RAW = Path.home() / "data" / "raw"
con = duckdb.connect()
con.sql(f"SET threads=7; SET memory_limit='40GB'; SET temp_directory='{Path.home()}/data/tmp'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
con.sql(f"CREATE TABLE c AS SELECT msisdn FROM '{OUT}/customers.parquet'")
vv = con.sql(f"""
WITH v AS (SELECT msisdn, TRY_CAST(start_time AS TIMESTAMP) AS t FROM read_csv('{RAW}/smartcare/smartcare_voix_cdr.csv', all_varchar=true)
           WHERE msisdn IN (SELECT msisdn FROM c) AND direction = 'MO' AND connection_status = 'success')
SELECT msisdn, count(*) FILTER (t < DATE '2026-12-01') AS nov1,
       avg(CASE WHEN t >= DATE '2026-12-01' THEN 1 ELSE 0 END) AS nov2,
       count(DISTINCT CAST(t AS DATE)) FILTER (t < DATE '2026-12-01') AS nov5
FROM v GROUP BY 1""").df().set_index("msisdn")
uu = con.sql(f"""
WITH u AS (SELECT msisdn, TRY_CAST(start_time AS TIMESTAMP) AS t,
                  coalesce(TRY_CAST(ul_traffic_kb AS DOUBLE), 0) + coalesce(TRY_CAST(dl_traffic_kb AS DOUBLE), 0) AS kb
           FROM read_csv('{RAW}/smartcare_userplane/*/*.csv.gz', all_varchar=true, union_by_name=true)
           WHERE msisdn IN (SELECT msisdn FROM c)),
     d AS (SELECT msisdn, CAST(t AS DATE) AS day, sum(kb) AS kb FROM u GROUP BY 1, 2)
SELECT msisdn, sum(kb) FILTER (day >= DATE '2026-12-01') / nullif(sum(kb), 0) AS nov3,
       count(*) FILTER (day >= DATE '2026-12-01' AND kb > 100) AS nov4
FROM d GROUP BY 1""").df().set_index("msisdn")
df = cust.join(pd.concat([vv, uu], axis=1), on="msisdn")
cols = ["nov1", "nov2", "nov3", "nov4", "nov5"]
print("per product: share with value / median / p10 / p90")
for c in cols:
    print(" ", c, df.groupby("product")[c].agg(lambda x: [round(x.notna().mean(), 3), round(x.median(), 3),
                                                         round(x.quantile(.1), 3), round(x.quantile(.9), 3)]).to_dict())
    df["score"] = (100 * df[c].groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{c}.csv", index=False)
print("zero successful outgoing calls in Nov among callers (mobile):",
      round((df[df["product"] == "mobile"].nov1 == 0).sum() / df[df["product"] == "mobile"].nov1.notna().sum(), 3))
print("written", cols)
