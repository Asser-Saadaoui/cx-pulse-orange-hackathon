"""T3 · round 7 of one-signal probes: QoS and QoE angles never tested alone.
  x1  home-site QoS (t3_final: 4G KPI marks with the dictionary thresholds + incidents)      higher = better
  x2  incident minutes on the home site in the window                                       as written
  x3  share of data sessions on 2G/3G (voice is all 2G/3G CS, so left out)                                                     as written
  x4  messaging-delay mark (guide thresholds)                                                higher = better
  x5  voice: call success and no-drop marks, averaged                                        higher = better
  x6  QoE trend: QoE over the whole window − QoE up to 30 Nov (positive = got better)
Score = 100 × percentile inside the product of the value as written (50 if missing).
"""
from pathlib import Path

import duckdb
import pandas as pd

from t3_formula import compute

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()

fin = pd.read_parquet(OUT / "t3_final_detail.parquet", columns=["msisdn", "qos"]).set_index("msisdn")
v1 = pd.read_parquet(OUT / "t3_v1_detail.parquet").set_index("msisdn")
inc = con.sql(f"""
SELECT b.msisdn, coalesce(sum(i.minutes), 0) AS minutes
FROM (SELECT msisdn, site FROM '{OUT}/bss_t3.parquet' WHERE month = '202610') b
LEFT JOIN '{OUT}/site_incidents_window.parquet' i ON b.site = i.site_code GROUP BY 1""").df().set_index("msisdn")
print("technology values:", con.sql(f"""SELECT 'data' s, rat t, sum(n) FROM read_parquet('{OUT}/up_*_mdrc.parquet') GROUP BY ALL
                                        UNION ALL SELECT 'voice', tech, sum(calls) FROM '{OUT}/voice_mdtc.parquet' GROUP BY ALL
                                        ORDER BY 1, 3 DESC""").fetchall())
old = con.sql(f"""
SELECT msisdn, coalesce(sum(n) FILTER (rat IN ('GERAN', 'UTRAN')), 0) / sum(n) AS old
FROM read_parquet('{OUT}/up_*_mdrc.parquet') GROUP BY 1""").df().set_index("msisdn")
first = compute(con, cust, day_max=pd.Timestamp("2026-11-30").date()).set_index("msisdn").qoe

S = pd.DataFrame(index=cust.msisdn)
S["x1"] = fin.qos
S["x2"] = inc.minutes
S["x3"] = old.old
S["x4"] = v1.s_im
S["x5"] = v1[["m_v_success", "m_v_nodrop"]].mean(axis=1)
S["x6"] = v1.qoe - first
df = cust.merge(S.reset_index(names="msisdn"), on="msisdn", how="left")
print("per product: share with value / median")
for c in S:
    print(" ", c, df.groupby("product")[c].agg(lambda x: [round(x.notna().mean(), 3), round(x.median(), 3)]).to_dict())
    df["score"] = (100 * df[c].groupby(df["product"]).rank(pct=True).fillna(0.5)).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{c}.csv", index=False)
print("written x1-x6")
