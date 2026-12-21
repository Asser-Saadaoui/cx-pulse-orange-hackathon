"""T3 · presence probe: is the customer still seen on the network at the end of the window?

presence = share of the product's last K data days on which the customer was seen (data sessions or calls)
v20 = 100 × (0.9 × presence + 0.1 × v1/100)      → measures the presence signal (v1 only breaks ties)
v22 = 100 × (0.7 × presence + 0.3 × v1/100)      → presence + a real QoE part

    T3_K=7 python t3_presence.py
Writes out/submission_t3_v20.csv, out/submission_t3_v22.csv; prints aggregates only.
"""
import os

import duckdb
import pandas as pd

from t3_formula import OUT, compute

K = int(os.environ.get("T3_K", 7))

con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()

act = con.sql(f"""
    SELECT msisdn, day FROM read_parquet('{OUT}/up_*_mdrc.parquet') GROUP BY ALL
    UNION SELECT msisdn, day FROM '{OUT}/voice_mdtc.parquet' GROUP BY ALL""").df()
act = act.merge(cust, on="msisdn")

# the product's last K days that have data at all (Maxbox files skip some dates)
last_days = act.groupby("product").day.apply(lambda s: sorted(s.unique())[-K:])
print("last data days per product:", {p: [str(pd.Timestamp(d).date()) for d in v] for p, v in last_days.items()})
recent = pd.concat([act[(act["product"] == p) & act.day.isin(v)] for p, v in last_days.items()])
seen = recent.groupby("msisdn").day.nunique()

df = compute(con, cust)
df["presence"] = df.msisdn.map(seen).fillna(0) / K
end = act.groupby("product").day.max()
last_seen = act.groupby("msisdn").day.max()
df["days_since_seen"] = (df["product"].map(end) - df.msisdn.map(last_seen)).dt.days

print("\npresence per product (share of customers):")
print(pd.crosstab(df["product"], (df.presence * K).round().astype(int), normalize="index").round(3))
print("\ndays since last seen (quantiles):", df.groupby("product").days_since_seen.quantile([.1, .5, .9]).unstack().to_dict())

for v, a in (("v20", 0.9), ("v22", 0.7)):
    df["score"] = (100 * (a * df.presence + (1 - a) * df.v1 / 100)).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{v}.csv", index=False)
    print(f"{v}: score quantiles {df.score.quantile([0, .1, .5, .9, 1]).round(1).to_dict()} → submission_t3_{v}.csv")
