"""T3 · eligibility from the churn rule (README + BSS: churn = transition in November):
    mobile can churn only if used in October (flag_30 = 1) · Maxbox only if active in October (status a)
  z1  not eligible → 100 · eligible → y8 score × 0.75     (gap between the groups)
  z2  not eligible → 100 · eligible → y8 score            (no extra gap)
  z3  not eligible → 85 + 15 × y8/100 (ranked among themselves too) · eligible → y8 × 0.75
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path.home() / "cx-pulse" / "t3" / "out"
con = duckdb.connect()
y8 = pd.read_csv(OUT / "submission_t3_y8.csv")
o = con.sql(f"""SELECT msisdn, lower(contract_status) AS cs, coalesce(TRY_CAST(flag_30 AS DOUBLE), 0) AS f30
                FROM '{OUT}/bss_t3.parquet' WHERE month = '202610'""").df().set_index("msisdn")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()
df = cust.merge(y8, on="msisdn")
cs, f30 = o.cs.reindex(df.msisdn).values, o.f30.reindex(df.msisdn).values
df["elig"] = np.where(df["product"] == "mobile", f30 == 1, cs == "a")
print("eligible share:", df.groupby("product").elig.mean().round(3).to_dict(),
      "· y8 mean by eligibility:", df.groupby(["product", "elig"]).score.mean().round(1).to_dict())
for name, a, b in (("z1", lambda s: 100 + 0 * s, 0.75), ("z2", lambda s: 100 + 0 * s, 1.0),
                   ("z3", lambda s: 85 + 0.15 * s, 0.75)):
    sc = np.where(df.elig, b * df.score, a(df.score)).round(3)
    out = pd.DataFrame({"msisdn": df.msisdn, "score": sc})
    assert len(out) == len(cust) == out.msisdn.nunique() and out.score.between(0, 100).all()
    out.to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")
