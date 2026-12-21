"""SYNTHETIC extra tables for the cahier des charges views (scores, periods, complaints, activation,
weekly network history and forecasts, CX KPI forecasts, data quality). Called by mock_outputs.py.

Real versions come from the EDA / model code with the same columns (see README "Data contract").
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

KPI_BY_RCA = {  # degraded 4G KPIs typical of each root cause (names from the radio KPI dictionary)
    "congestion": [("dl_prb_load_pct", "Charge PRB DL", "%", 88, "mauvais"), ("dl_user_thr_mbps", "Débit DL utilisateur", "Mbps", 3.8, "dégradé")],
    "interférence": [("ul_interference_dbm", "Interférence UL", "dBm", -96, "mauvais"), ("avg_cqi", "CQI moyen", "", 6.1, "dégradé")],
    "couverture": [("avg_cqi", "CQI moyen", "", 5.4, "mauvais"), ("drop_rate_pct", "Taux de coupure", "%", 1.9, "dégradé")],
    "transmission": [("erab_sr_pct", "Succès E-RAB", "%", 97.1, "dégradé"), ("dl_radio_delay_ms", "Délai radio DL", "ms", 38, "dégradé")],
    "alimentation": [("rrc_sr_pct", "Succès RRC", "%", 96.2, "mauvais"), ("site_down_flag", "Heures site hors service", "h", 14, "mauvais")],
    "matériel radio": [("rrc_sr_pct", "Succès RRC", "%", 97.4, "dégradé"), ("drop_rate_pct", "Taux de coupure", "%", 1.6, "dégradé")],
}

EVENTS = [  # calendar of exceptional periods (dates approximate; the real calendar is an input of M7)
    {"id": "ramadan", "name": "Ramadan", "start": "2026-02-18", "end": "2026-03-19", "kind": "religieux"},
    {"id": "aid", "name": "Aïd el-Fitr", "start": "2026-03-20", "end": "2026-03-22", "kind": "religieux"},
    {"id": "cdm", "name": "Coupe du monde de football", "start": "2026-06-11", "end": "2026-07-19", "kind": "sport"},
    {"id": "ete", "name": "Saison estivale (côtes)", "start": "2026-07-01", "end": "2026-08-31", "kind": "saison"},
    {"id": "rentree", "name": "Rentrée scolaire", "start": "2026-09-15", "end": "2026-09-21", "kind": "calendrier"},
    {"id": "fetes", "name": "Fêtes de fin d'année", "start": "2026-12-24", "end": "2027-01-01", "kind": "calendrier"},
]
COASTAL = {"TN-21", "TN-51", "TN-52", "TN-53", "TN-61", "TN-82", "TN-23"}


def _in_event(d: date, ev) -> bool:
    return date.fromisoformat(ev["start"]) - timedelta(days=6) <= d <= date.fromisoformat(ev["end"])


def extend_sites(ss: pd.DataFrame, rng) -> pd.DataFrame:
    ss = ss.copy()
    inc_pen = np.clip(ss["incident_minutes_30d"] / 1500, 0, 0.3)
    ss["score_qos"] = np.clip(100 * (1 - 0.9 * ss["degradation_rate"]) - 100 * inc_pen + rng.normal(0, 3, len(ss)), 5, 100).round(1)
    ss["degradation_rate_prev"] = np.clip(ss["degradation_rate"] - rng.normal(0.03, 0.05, len(ss)) * (ss["badness"] > 0.3), 0, 1).round(3)
    ss["degradation_day"] = np.clip(ss["degradation_rate"] + rng.normal(0.02, 0.08, len(ss)), 0, 1).round(3)
    ss["degradation_week"] = np.clip(ss["degradation_rate"] + rng.normal(0, 0.04, len(ss)), 0, 1).round(3)
    ss["degradation_month"] = ss["degradation_rate"]
    ss["recurrence_weeks"] = np.where(ss["degradation_rate"] >= 0.3, rng.integers(1, 12, len(ss)), 0)
    ss["degraded_kpis"] = [json.dumps([{"kpi": k, "label": lab, "unit": u, "value": v, "status": st}
                                       for k, lab, u, v, st in KPI_BY_RCA.get(r, [])] if d >= 0.2 else [], ensure_ascii=False)
                           for r, d in zip(ss["top_rca"], ss["degradation_rate"])]
    return ss


def extend_customers(cust: pd.DataFrame, comps: pd.DataFrame, sites: pd.DataFrame, rng) -> pd.DataFrame:
    c = cust.copy()
    n = len(c)
    site_qos = sites.set_index("site")["score_qos"]
    c["score_qos"] = c["site"].map(site_qos).fillna(70).round(1)
    drop = np.clip(-c.get("recharge_trend_3m", pd.Series(0, index=c.index)).fillna(0), 0, 1)
    sos = c.get("sos_dependent", pd.Series(False, index=c.index)).fillna(False).astype(bool)
    c["score_behaviour"] = np.clip(100 * (0.45 * c["value_pct"] + 0.35 * (1 - drop) + 0.2 * (~sos)) + rng.normal(0, 6, n), 0, 100).round(1)
    c["score_global"] = (0.4 * c["score_behaviour"] + 0.2 * c["score_qos"] + 0.4 * c["qoe_score"]).round(1)
    # QoE per usage, from the same components
    piv = comps.pivot_table(index="msisdn", columns="component", values="subscore")
    usage = {
        "qoe_voice": ["voice_setup_success", "voice_drop"],
        "qoe_web": ["web_rtt", "page_fail", "dl_throughput"],
        "qoe_video": ["stall_ratio", "dl_throughput"],
    }
    for col, parts in usage.items():
        have = [p for p in parts if p in piv.columns]
        c[col] = c["msisdn"].map(piv[have].mean(axis=1, skipna=False) if have else pd.Series(dtype=float)).round(1)
    # previous period (October) for trends: bad zones got worse in November
    worse = (c["qoe_score"] < 55).astype(float)
    c["period"] = "2026-11"
    c["qoe_score_prev"] = np.clip(c["qoe_score"] + rng.normal(2.5, 4, n) * worse + rng.normal(0, 2, n), 0, 100).round(1)
    c["score_global_prev"] = np.clip(c["score_global"] + rng.normal(1.5, 3, n) * worse + rng.normal(0, 1.5, n), 0, 100).round(1)
    c["churn_score_prev"] = np.clip(c["churn_score"] * (1 - 0.15 * worse) + rng.normal(0, 0.004, n), 0.0005, 1).round(4)
    # observed complaints since January, by family (M5)
    low = np.clip((60 - c["qoe_score"]) / 60, 0, 1)
    c["n_complaints_tech"] = rng.poisson(0.15 + 1.4 * low)
    c["n_complaints_com"] = rng.poisson(0.18, n)
    c["n_complaints_res"] = rng.poisson(0.03 + 0.1 * low)
    tot = c[["n_complaints_tech", "n_complaints_com", "n_complaints_res"]].sum(axis=1)
    c["multi_complainant"] = (tot >= 3) & (rng.random(n) < 0.55)       # ≥ 3 calls same type same month
    c["unresolved"] = (tot >= 2) & (rng.random(n) < 0.35 + 0.3 * low)   # same typology 2+ consecutive months
    # activation (objective 1): customers active ≤ 3 months
    new = c["life_time"] <= 3
    c["activation_month"] = np.where(new, ["2026-%02d" % (11 - int(x) + 1) for x in c["life_time"]], None)
    c["first_month_data_pct"] = np.where(new, rng.uniform(0, 1, n).round(3), np.nan)   # usage rank in its 1st month
    c["first_complaint_days"] = np.where(new & (tot > 0), rng.integers(2, 80, n), np.nan)
    c["abnormal_start"] = new & ((c["first_month_data_pct"] < 0.15) | (c["first_complaint_days"] < 20) | (c["qoe_score"] < 45))
    return c


MOCK_TRUE_RR = 1.3   # simulated: a degraded site multiplies next-month churn by 1.3, all else equal


def churn_history(cust: pd.DataFrame, sites: pd.DataFrame, rng) -> pd.DataFrame:
    """Customer × month history (Feb → Oct) for the matched estimate (api/effects.py).
    Built with confounding on purpose: prepaid and recent customers sit more often on degraded sites and churn more
    anyway, so the naive comparison overstates the effect; matching on offer and tenure recovers MOCK_TRUE_RR."""
    months = [f"2026-{m:02d}" for m in range(2, 11)]
    n = len(cust)
    site_deg = cust["site"].map(sites.set_index("site")["degradation_rate"]).fillna(0.2).to_numpy()
    prepaid = (cust["type_offre"] == "PREPAYE").to_numpy()
    young = (cust["life_time"] < 12).to_numpy()
    frames = []
    for i, m in enumerate(months):
        degraded = rng.random(n) < np.clip(site_deg + 0.15 * prepaid + 0.1 * young + rng.normal(0, 0.1, n), 0.02, 0.95)
        p = np.exp(-3.6 + 0.9 * prepaid + 0.7 * young) * np.where(degraded, MOCK_TRUE_RR, 1.0)
        frames.append(pd.DataFrame({
            "month": m, "product": cust["product"].to_numpy(), "offer_name": cust["offer_name"].to_numpy(),
            "life_time": np.maximum(1, cust["life_time"].to_numpy() - (len(months) - i)),
            "traffic": cust["data_use_pct"].to_numpy() + rng.normal(0, 0.05, n),
            "site_degraded": degraded.astype(int), "churn_next": (rng.random(n) < p).astype(int)}))
    return pd.concat(frames, ignore_index=True)


def site_weekly(sites: pd.DataFrame, rng) -> pd.DataFrame:
    """Weekly history (Feb → Nov 2026) and 6 weeks of forecast with an interval (M7)."""
    start = date(2026, 2, 16)
    weeks = [start + timedelta(weeks=i) for i in range(41)]            # last observed week: 23/11
    horizon = [weeks[-1] + timedelta(weeks=i) for i in range(1, 7)]   # forecast to early January
    rows = []
    for s in sites.itertuples():
        base = s.degradation_rate
        users0 = 40 + 400 * rng.random()
        for i, w in enumerate(weeks + horizon):
            ev = [e["id"] for e in EVENTS if _in_event(w, e)]
            effect = 0.0
            if "ramadan" in ev:
                effect += 0.06      # evening peaks
            if "cdm" in ev:
                effect += 0.05      # match streaming
            if "ete" in ev and s.gov_id in COASTAL:
                effect += 0.08      # tourists
            if "fetes" in ev:
                effect += 0.04
            trend = 0.002 * i * (base > 0.3)
            mean = float(np.clip(base * 0.85 + trend + effect, 0, 1))
            users = users0 * (1 + 0.4 * effect / 0.08 if effect else 1) * (1 + rng.normal(0, 0.05))
            if i < len(weeks):
                rows.append((s.site, s.gov_id, w.isoformat(), "observé", round(float(np.clip(mean + rng.normal(0, 0.03), 0, 1)), 3),
                             None, None, round(users), ",".join(ev) or None))
            else:
                h = i - len(weeks) + 1
                rows.append((s.site, s.gov_id, w.isoformat(), "prévu", round(mean, 3),
                             round(max(0.0, mean - 0.03 - 0.01 * h), 3), round(min(1.0, mean + 0.03 + 0.01 * h), 3), round(users), ",".join(ev) or None))
    return pd.DataFrame(rows, columns=["site", "gov_id", "week", "kind", "degradation_rate", "lower", "upper", "avg_users", "events"])


def cx_kpi_forecast(cust: pd.DataFrame, rng) -> pd.DataFrame:
    """Monthly complaint, repeat and churn rates per gouvernorat × product: observed Jun–Nov, predicted Dec (M8)."""
    months = ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
    rows = []
    for (gid, prod), g in cust.groupby(["gov_id", "product"]):
        base = {"complaint_rate": 1000 * g[["n_complaints_tech", "n_complaints_com", "n_complaints_res"]].sum(axis=1).mean() / 11,
                "repeat_rate": 100 * g["multi_complainant"].mean(),
                "churn_rate": 100 * g["churn_score"].mean()}
        for metric, b in base.items():
            for i, m in enumerate(months):
                pred = b * (0.9 + 0.03 * i)
                obs = None if m == "2026-12" else pred * (1 + rng.normal(0, 0.12))
                width = 0.12 * pred if m != "2026-12" else 0.22 * pred
                rows.append((gid, prod, metric, m, round(pred, 3), None if obs is None else round(obs, 3),
                             round(max(0, pred - width), 3), round(pred + width, 3)))
    return pd.DataFrame(rows, columns=["gov_id", "product", "metric", "month", "predicted", "observed", "lower", "upper"])


def quality_report(n_customers: int, n_sites: int) -> dict:
    """M1: volumes, missing values, duplicates and join rates per source (values of the simulated run)."""
    return {
        "mock": True,
        "sources": [
            {"source": "BSS mobile + Maxbox", "rows": 1_687_698, "missing_pct": 3.1, "duplicates": 0, "join_rate_pct": 99.2, "note": "flag_facturation vide pour 89 % du mobile"},
            {"source": "Réclamations", "rows": 125_837, "missing_pct": 12.4, "duplicates": 37, "join_rate_pct": 97.8, "note": "typologie vide pour le test T2 et novembre"},
            {"source": "SmartCare voix", "rows": 10_200_000, "missing_pct": 0.8, "duplicates": 0, "join_rate_pct": 95.6, "note": "client → cellule → site"},
            {"source": "SmartCare user plane", "rows": 229_200_000, "missing_pct": 2.0, "duplicates": 0, "join_rate_pct": 96.4, "note": "cellule vide pour 2–5 % des sessions"},
            {"source": "KPI radio daily", "rows": 16_900_000, "missing_pct": 1.7, "duplicates": 212, "join_rate_pct": 98.9, "note": "cellule → site via inventaire"},
            {"source": "KPI radio hourly", "rows": 98_400_000, "missing_pct": 0.9, "duplicates": 0, "join_rate_pct": 99.1, "note": "étiquettes de dégradation"},
            {"source": "Incidents", "rows": 27_439, "missing_pct": 4.2, "duplicates": 0, "join_rate_pct": 100.0, "note": "incident × site"},
            {"source": "Inventaire sites", "rows": n_sites, "missing_pct": 0.0, "duplicates": 0, "join_rate_pct": 100.0, "note": "site → délégation par coordonnées"},
        ],
        "customers_scored": n_customers,
        "chain": "client → site → cellules → délégation → gouvernorat",
    }
