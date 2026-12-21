"""T3 · round 8: November behaviour in SmartCare (a mobile churner is 'inactive' in BSS but still has QoE data).
  e1  share of calls RECEIVED (vs made)                  e2  share of calls made that did not connect
  e3  share of data sessions failing (HTTP 4xx/5xx)       e4  share of data sessions with < 1 KB traffic
  e5  days since the last outgoing call (end of data)    e6  days since the last data session with > 100 KB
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
con.sql(f"""CREATE TABLE v AS SELECT * FROM read_csv('{RAW}/smartcare/smartcare_voix_cdr.csv', all_varchar=true)
            WHERE msisdn IN (SELECT msisdn FROM c)""")
for col in ["direction", "connection_status", "cdr_status", "service_type"]:
    print(col, con.sql(f"SELECT {col}, count(*) FROM v GROUP BY 1 ORDER BY 2 DESC LIMIT 6").fetchall())
con.sql(f"""CREATE TABLE u AS SELECT msisdn, TRY_CAST(start_time AS TIMESTAMP) AS t, failure_cause, apn,
              coalesce(TRY_CAST(ul_traffic_kb AS DOUBLE), 0) + coalesce(TRY_CAST(dl_traffic_kb AS DOUBLE), 0) AS kb
            FROM read_csv('{RAW}/smartcare_userplane/*/*.csv.gz', all_varchar=true, union_by_name=true)
            WHERE msisdn IN (SELECT msisdn FROM c)""")
print("failure_cause", con.sql("SELECT failure_cause, count(*) FROM u GROUP BY 1 ORDER BY 2 DESC LIMIT 6").fetchall())
print("apn", con.sql("SELECT apn, count(*) FROM u GROUP BY 1 ORDER BY 2 DESC LIMIT 6").fetchall())
end_v = con.sql("SELECT max(TRY_CAST(start_time AS TIMESTAMP)) FROM v").fetchone()[0]
end_u = con.sql("SELECT max(t) FROM u").fetchone()[0]
print("data ends:", end_v, end_u)
mo = "upper(direction) IN ('MO', 'OUTGOING', 'O', 'ORIGINATING')"
ok = "upper(connection_status) IN ('SUCCESS', 'CONNECTED', 'OK', 'ANSWERED', '1', 'S')"
vv = con.sql(f"""SELECT msisdn, avg(CASE WHEN {mo} THEN 0 ELSE 1 END) AS e1,
                   avg(CASE WHEN {ok} THEN 0 ELSE 1 END) FILTER ({mo}) AS e2,
                   date_diff('hour', max(TRY_CAST(start_time AS TIMESTAMP)) FILTER ({mo}), TIMESTAMP '{end_v}') / 24.0 AS e5
                 FROM v GROUP BY 1""").df().set_index("msisdn")
uu = con.sql(f"""SELECT msisdn, avg(CASE WHEN regexp_matches(coalesce(failure_cause, ''), '^[45][0-9][0-9]') THEN 1 ELSE 0 END) AS e3,
                   avg(CASE WHEN kb < 1 THEN 1 ELSE 0 END) AS e4,
                   date_diff('hour', max(t) FILTER (kb > 100), TIMESTAMP '{end_u}') / 24.0 AS e6
                 FROM u GROUP BY 1""").df().set_index("msisdn")
df = cust.join(pd.concat([vv, uu], axis=1), on="msisdn")
print("per product: share with value / median / p90")
for c in ["e1", "e2", "e3", "e4", "e5", "e6"]:
    print(" ", c, df.groupby("product")[c].agg(lambda x: [round(x.notna().mean(), 3), round(x.median(), 3), round(x.quantile(.9), 3)]).to_dict())
    df["score"] = (100 * df[c].groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{c}.csv", index=False)
print("written e1-e6")
