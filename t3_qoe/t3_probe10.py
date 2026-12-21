"""T3 · round 10: finer timing of outgoing calls (12 Nov - 9 Dec), mobile.
  tm1  days from the last successful outgoing call in November to 30 Nov (19 if none in November)
  tm2  longest gap (days) without a successful outgoing call over the whole window
  tm3  share of failed outgoing calls, November only
  tm4  share of failed outgoing calls, December only
Score = 100 × percentile inside the product of the value as written (50 if missing). Aggregates only.
"""
from pathlib import Path

import duckdb
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
RAW = Path.home() / "data" / "raw"
con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
con.sql(f"""CREATE TABLE v AS SELECT msisdn, TRY_CAST(start_time AS TIMESTAMP) AS t, connection_status = 'success' AS ok
            FROM read_csv('{RAW}/smartcare/smartcare_voix_cdr.csv', all_varchar=true)
            WHERE direction = 'MO' AND msisdn IN (SELECT msisdn FROM '{OUT}/customers.parquet')""")
s = con.sql("""
WITH d AS (SELECT DISTINCT msisdn, CAST(t AS DATE) AS day FROM v WHERE ok),
     g AS (SELECT msisdn, day, date_diff('day', lag(day) OVER (PARTITION BY msisdn ORDER BY day), day) AS gap FROM d),
     e AS (SELECT msisdn, min(day) AS first, max(day) AS last, max(gap) AS gmax,
                  max(day) FILTER (day <= DATE '2026-11-30') AS last_nov FROM g GROUP BY 1)
SELECT msisdn, coalesce(date_diff('day', last_nov, DATE '2026-11-30'), 19) AS tm1,
       greatest(coalesce(gmax, 0), date_diff('day', DATE '2026-11-12', first), date_diff('day', last, DATE '2026-12-09')) AS tm2
FROM e""").df().set_index("msisdn")
f = con.sql("""SELECT msisdn, avg(CASE WHEN ok THEN 0 ELSE 1 END) FILTER (t < DATE '2026-12-01') AS tm3,
                      avg(CASE WHEN ok THEN 0 ELSE 1 END) FILTER (t >= DATE '2026-12-01') AS tm4 FROM v GROUP BY 1""").df().set_index("msisdn")
df = cust.join(pd.concat([s, f], axis=1), on="msisdn")
cols = ["tm1", "tm2", "tm3", "tm4"]
print("mobile: share with value / median / p90")
for c in cols:
    x = df[df["product"] == "mobile"][c]
    print(" ", c, round(x.notna().mean(), 3), round(x.median(), 3), round(x.quantile(.9), 3))
    df["score"] = (100 * df[c].groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{c}.csv", index=False)
print("written", cols)
