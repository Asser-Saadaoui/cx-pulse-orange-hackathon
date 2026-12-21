"""T3 · final scale of m1 (best: 0.5696): logistic instead of linear.
    S = m1 combined evidence (engagement ladder × 4 + weighted indicators), standardised within the product
    n1  score = 100 / (1 + exp(−1.0 × S))      n2  same with 2.0      n3  same with 0.5
Ranking inside a product is unchanged; only the spacing of the values changes.
"""
from pathlib import Path

import numpy as np

src = open(Path(__file__).with_name("t3_combo4.py")).read()
exec(src.split('write("m1"')[0])                                    # all of m1's set-up

df["eng_m"] = ladder(-0.5, -0.25, 0.0)
S = 4 * -0.504 * z("eng_m") + rest()
S = S / S.groupby(df["product"]).transform("std").replace(0, 1)
for name, k in (("n1", 1.0), ("n2", 2.0), ("n3", 0.5)):
    df["score"] = (100 / (1 + np.exp(-k * S))).round(3)
    assert len(df) == len(cust) == df.msisdn.nunique() and df.score.between(0, 100).all()
    df[["msisdn", "score"]].to_csv(OUT / f"submission_t3_{name}.csv", index=False)
    print(f"{name} (k={k}) → submission_t3_{name}.csv · quantiles {df.score.quantile([.05, .25, .5, .75, .95]).round(1).tolist()}")
