"""T3 · write a submission with the formula of t3_formula.py.

    T3_VERSION=v2 python t3_score.py          # v1 guide · v2 + bad days · v3 evidence-based
    T3_W=0.5,0.3,0.2 T3_BAD_Q=0.10            # v2 weights and bad-day threshold

Writes out/submission_t3_<version>.csv and out/t3_<version>_detail.parquet; prints aggregates only.
"""
import os

import duckdb

from t3_formula import BAD_Q, OUT, W, compute

VERSION = os.environ.get("T3_VERSION", "v3")

con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()

df = compute(con, cust)
df["score"] = df[VERSION].round(3)
assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()

df.to_parquet(OUT / f"t3_{VERSION}_detail.parquet", index=False)
df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{VERSION}.csv", index=False)

print(f"{VERSION} · weights level/repeat/worst = {W} · bad day = worst {BAD_Q:.0%} of customer-days")
print(f"customers {len(df):,} · evaluated {df.evaluated.mean():.1%} · with daily score {df.days_scored.notna().mean():.1%}")
print(df.groupby("product").score.describe(percentiles=[.05, .25, .5, .75, .95]).round(1))
print(f"wrote {OUT / f'submission_t3_{VERSION}.csv'}")
