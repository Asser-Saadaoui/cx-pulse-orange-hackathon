"""Matched estimate of how much more customers churn next month when their site is degraded.

Used by the repair simulation (cahier.simulate, M9). The previous simulation took the slope of the T1 scores
against QoE: circular (the model may use QoE-like inputs, so the slope describes the model, not the customers)
and confounded (degraded sites sit where churn is high for other reasons: prepaid, short tenure, rural).

Here customers on degraded and on healthy sites are compared *within the same stratum*: product, offer,
tenure band, traffic quintile (exact matching on coarsened variables). The stratum differences are averaged
with the weights of the degraded customers (effect on the treated, ATT). Design: matched quasi-experiment as in
Krishnan & Sitaraman (IMC 2012, extended in IEEE/ACM ToN 2013). It removes the confounders we match on, not the
ones we do not observe (competition, income): it is still an association, shown with its 95 % interval.

On the EC2 workspace (real data stays there):
    python api/effects.py history.parquet > $CX_DATA_DIR/outputs/churn_effect.json
history.parquet: one row per customer × month (February → October), columns
    product, offer_name, life_time, traffic (monthly data volume), site_degraded (0/1, the customer's site that
    month), churn_next (0/1, churn flag of the following month), month (optional)
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

TENURE_BANDS = [0, 3, 12, 24, 60, np.inf]          # months: new, < 1 y, 1–2 y, 2–5 y, 5 y +
STRATA = ["product", "offer_name", "tenure_band", "traffic_band"]
Z95 = 1.96


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Tenure band and traffic quintile (within product, and month when given)."""
    d = df.copy()
    d["tenure_band"] = pd.cut(d["life_time"], TENURE_BANDS, labels=False, include_lowest=True)
    keys = ["product"] + (["month"] if "month" in d else [])
    pct = d.groupby(keys)["traffic"].rank(method="first", pct=True)
    d["traffic_band"] = np.minimum(4, (pct * 5).astype(int))
    return d


def matched_effect(df: pd.DataFrame, treat: str = "site_degraded", outcome: str = "churn_next",
                   strata: list[str] | None = None) -> dict:
    """Churn rate of degraded-site customers vs matched healthy-site customers, risk ratio with a 95 % interval.

    Strata with no healthy (or no degraded) customer are dropped; `coverage` says which share of the degraded
    customers was matched. Variance: binomial within strata, weights taken as fixed; delta method for the ratio.
    """
    strata = strata or STRATA
    d = df.assign(**{treat: df[treat].astype(int)})
    g = d.groupby(strata + [treat], observed=True)[outcome].agg(["sum", "size"]).unstack(treat).dropna()
    if g.empty or 1 not in g.columns.get_level_values(1) or 0 not in g.columns.get_level_values(1):
        return {"available": False}
    n1, n0 = g[("size", 1)], g[("size", 0)]
    p1, p0 = g[("sum", 1)] / n1, g[("sum", 0)] / n0
    w = n1 / n1.sum()
    r1, r0 = float((w * p1).sum()), float((w * p0).sum())
    v1 = float((w ** 2 * p1 * (1 - p1) / n1).sum())
    v0 = float((w ** 2 * p0 * (1 - p0) / n0).sum())
    diff, se_diff = r1 - r0, math.sqrt(v1 + v0)
    out = {"available": True, "rate_degraded": r1, "rate_healthy_matched": r0,
           "diff": diff, "diff_low": diff - Z95 * se_diff, "diff_high": diff + Z95 * se_diff}
    if r1 > 0 and r0 > 0:
        rr, se_log = r1 / r0, math.sqrt(v1 / r1 ** 2 + v0 / r0 ** 2)
        out.update(rr=rr, rr_low=rr * math.exp(-Z95 * se_log), rr_high=rr * math.exp(Z95 * se_log))
    treated, control = d[d[treat] == 1][outcome], d[d[treat] == 0][outcome]
    if len(treated) and len(control) and control.mean() > 0:
        out["naive_rr"] = float(treated.mean() / control.mean())   # what an unmatched comparison would say
    out.update(n_degraded=int(len(treated)), n_degraded_matched=int(n1.sum()),
               coverage=float(n1.sum() / max(len(treated), 1)), n_strata=int(len(g)))
    return out


def summarize(history: pd.DataFrame) -> dict:
    """One matched estimate per product, in the format of churn_effect.json."""
    d = add_bands(history)
    out = {"method": "Churn du mois suivant, clients de sites dégradés contre clients de sites sains du même produit, "
                     "de la même offre, de la même tranche d'ancienneté et du même quintile de trafic (appariement "
                     "exact, pondéré par les clients dégradés). Association, pas preuve causale.",
           "strata": STRATA, "by_product": {}}
    if "month" in d:
        out["period"] = f"{d['month'].min()} → {d['month'].max()}"
    for prod, g in d.groupby("product"):
        r = matched_effect(g)
        out["by_product"][str(prod)] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python api/effects.py history.parquet > churn_effect.json")
    print(json.dumps(summarize(pd.read_parquet(sys.argv[1])), ensure_ascii=False, indent=2))
