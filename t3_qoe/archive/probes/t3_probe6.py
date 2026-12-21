"""T3 · round 6 of one-signal probes: location, device and roaming from SmartCare (Nov 12 - Dec 10).
  u1  roaming share: sessions with roaming ≠ 'Local' / all sessions (user plane)
  u2  distinct phone models seen (user plane + voice)
  u3  distinct cells used (user plane + voice, local only)
  u4  share of events on cells outside the BSS October home site
Score = 100 × percentile inside the product of the value as written. Prints aggregates only.
"""
from pathlib import Path

import duckdb
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
RAW = Path.home() / "data" / "raw"
con = duckdb.connect()
con.sql(f"SET threads=7; SET memory_limit='40GB'; SET temp_directory='{Path.home()}/data/tmp'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
con.sql(f"CREATE TABLE c AS SELECT * FROM '{OUT}/customers.parquet'")

up = f"read_csv('{RAW}/smartcare_userplane/*/*.csv.gz', all_varchar=true, union_by_name=true)"
u = con.sql(f"""
SELECT msisdn, count(*) AS n, count(*) FILTER (roaming <> 'Local') AS n_roam,
       count(DISTINCT device_model) AS dev_up
FROM {up} WHERE msisdn IN (SELECT msisdn FROM c) GROUP BY msisdn""").df()
print("user plane read:", len(u), "customers")
v = con.sql(f"""SELECT msisdn, count(DISTINCT device_model) AS dev_v
               FROM read_csv('{RAW}/smartcare/smartcare_voix_cdr.csv', all_varchar=true)
               WHERE msisdn IN (SELECT msisdn FROM c) GROUP BY msisdn""").df()
cells = con.sql(f"""
WITH e AS (SELECT msisdn, cell, n FROM read_parquet('{OUT}/up_*_mdrc.parquet')
           UNION ALL SELECT msisdn, cell, calls FROM '{OUT}/voice_mdtc.parquet'),
     inv AS (SELECT DISTINCT cell_name, site_code FROM read_csv('{RAW}/inventaire/inventaire_cellules.csv')),
     home AS (SELECT msisdn, site FROM '{OUT}/bss_t3.parquet' WHERE month = '202610')
SELECT e.msisdn, count(DISTINCT e.cell) AS n_cells,
       sum(e.n) FILTER (inv.site_code IS NOT NULL AND inv.site_code <> home.site) / sum(e.n) FILTER (inv.site_code IS NOT NULL) AS away
FROM e LEFT JOIN inv ON e.cell = inv.cell_name LEFT JOIN home ON e.msisdn = home.msisdn
GROUP BY e.msisdn""").df()

df = cust.merge(u, on="msisdn", how="left").merge(v, on="msisdn", how="left").merge(cells, on="msisdn", how="left")
df["u1"] = df.n_roam / df.n
df["u2"] = df[["dev_up", "dev_v"]].max(axis=1)
df["u3"] = df.n_cells
df["u4"] = df.away
print("per product: share with value / median / p90")
for c in ["u1", "u2", "u3", "u4"]:
    print(" ", c, df.groupby("product")[c].agg(lambda x: [round(x.notna().mean(), 3), round(x.median(), 3), round(x.quantile(.9), 3)]).to_dict())
    df["score"] = (100 * df[c].groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{c}.csv", index=False)
print("written u1-u4")
