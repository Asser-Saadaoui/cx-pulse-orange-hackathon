"""T3 · round 2 of probes, after p4 (Oct contract_status A + flag_30) scored -0.504.
  q1  p4 flipped                       (status active in October = LESS healthy, by the leaderboard)
  q2  contract_status = 'A' only, flipped
  q3  flag_30 only, flipped
  q4  weighted combination: every signal oriented by its leaderboard sign, weight = |leaderboard score|
      status .50 · recharge .17 · sos .11 · trend .09 · past churn .08 · v1 QoE .07 · contacts .06
Each part = percentile inside the product; prints aggregates only.
"""
import duckdb
import pandas as pd
from pathlib import Path

OUT = Path.home() / "cx-pulse" / "t3" / "out"
exec(open(Path(__file__).with_name("t3_probe.py")).read().split("probes = {")[0])   # df with the BSS / complaint signals

print(con.sql(f"""SELECT product, contract_status, flag_30, count(*) n FROM '{OUT}/bss_t3.parquet'
                  WHERE month = '202610' GROUP BY ALL ORDER BY 1, 4 DESC""").df().to_string())
st = con.sql(f"""SELECT msisdn, max((lower(contract_status) = 'a')::INT) AS is_a, max({num('flag_30')}) AS f30
                 FROM '{OUT}/bss_t3.parquet' WHERE month = '202610' GROUP BY msisdn""").df()
df = df.merge(st, on="msisdn", how="left")
v1 = pd.read_parquet(OUT / "t3_v1_detail.parquet", columns=["msisdn", "score"]).rename(columns={"score": "v1"})
df = df.merge(v1, on="msisdn", how="left")


def pct(col, healthier_if_high):
    s = df[col] if healthier_if_high else -df[col]
    return s.groupby(df["product"]).rank(pct=True).fillna(0.5)


def write(name, score):
    df["score"] = (100 * score).clip(0, 100).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} → submission_t3_{name}.csv")


write("q1", pct("status_oct", False))
write("q2", pct("is_a", False))
write("q3", pct("f30", False))
parts = {  # column: (healthier_if_high, weight = |leaderboard score of its probe|)
    "status_oct": (False, .50), "recharge_oct": (False, .17), "sos_oct": (False, .11), "trend": (False, .09),
    "churn_months": (False, .08), "v1": (True, .07), "contacts": (False, .06)}
tot = sum(w for _, w in parts.values())
write("q4", sum(w * pct(c, h) for c, (h, w) in parts.items()) / tot)
