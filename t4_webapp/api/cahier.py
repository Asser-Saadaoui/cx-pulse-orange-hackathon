"""Views asked by the cahier des charges, on top of store.Store:
degraded zones + curative plan + simulation (output 3, M9), degradation forecasts with events (output 4, M7),
predicted vs observed CX KPIs (output 6, M8), complaints (M5), activation (objective 1), data quality (M1),
and the user's own actions (Livrable 2, "Actions").

Every function degrades gracefully: a missing table returns {"available": False} instead of failing.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from store import DEGRADED, GLOBAL_THRESHOLD, SITE_RULE, Store

REGIONS = {              # official regions (Map Tunisia regions.csv)
    "Grand Tunis": ["TN-11", "TN-12", "TN-13", "TN-14"], "Nord-Est": ["TN-21", "TN-22", "TN-23"],
    "Nord-Ouest": ["TN-31", "TN-32", "TN-33", "TN-34"], "Centre-Est": ["TN-51", "TN-52", "TN-53", "TN-61"],
    "Centre-Ouest": ["TN-41", "TN-42", "TN-43"], "Sud-Est": ["TN-81", "TN-82", "TN-83"], "Sud-Ouest": ["TN-71", "TN-72", "TN-73"],
}
REGION_OF = {g: r for r, gs in REGIONS.items() for g in gs}
ACTION_BY_RCA = {
    "congestion": "Ajout de capacité / nouvelle porteuse", "couverture": "Optimisation tilt / nouveau site",
    "interférence": "Audit fréquences / interférences", "transmission": "Fiabiliser le lien de transmission",
    "alimentation": "Batteries / groupe électrogène", "matériel radio": "Remplacement matériel radio",
}


def _read(store: Store, name: str):
    p = Path(store.path) / name
    if not p.exists():
        return None
    return pd.read_parquet(p) if p.suffix == ".parquet" else json.loads(p.read_text())


def _clean(df: pd.DataFrame):
    return df.replace({np.nan: None}).to_dict("records")


# ---------------------------------------------------------------- churn ↔ degraded site (for simulations)
def churn_effect(store: Store):
    """Matched historical association between a degraded site and next-month churn (api/effects.py writes it).
    None when the file is missing: the simulation then shows no churn figure rather than a made-up one."""
    e = _read(store, "churn_effect.json")
    return e if e and e.get("by_product") else None


# ---------------------------------------------------------------- output 3 + M9
def degraded_zones(store: Store, granularity="month", gov=None):
    s = store.sites if not gov else store.sites[store.sites["gov_id"] == gov]
    col = {"day": "degradation_day", "week": "degradation_week"}.get(granularity, "degradation_rate")
    if col not in s:
        col = "degradation_rate"
    deg = s[s[col] >= DEGRADED].copy()
    c = store.customers
    impacted = c[c["site"].isin(deg["site"])]
    imp = impacted.groupby("site").agg(n_impacted=("msisdn", "size"),
                                      n_low=("score_global", lambda x: int((x < GLOBAL_THRESHOLD).sum())) if "score_global" in c else ("msisdn", "size"))
    deg = deg.join(imp, on="site")
    deg["recurrence_weeks"] = deg["recurrence_weeks"].fillna(0) if "recurrence_weeks" in deg else 0
    # plan order = the site priority of the Actions page (store.SITE_RULE): one "fix first" ranking in the whole app
    deg["plan_score"] = deg["priority"]
    deg["action"] = deg["top_rca"].map(ACTION_BY_RCA).fillna("Audit radio")
    deg["region"] = deg["gov_id"].map(REGION_OF)
    deg = deg.sort_values("plan_score", ascending=False)
    plan = deg.head(50).reindex(columns=["site", "gov_name", "deleg_name", "region", col, "recurrence_weeks", "n_impacted",
                                         "n_low", "value_at_stake", "score_qos", "top_rca", "action", "plan_score"]
                                ).rename(columns={col: "degradation"})
    # monthly summary per region
    allsites = store.sites.assign(region=store.sites["gov_id"].map(REGION_OF))
    summary = []
    for r, g in allsites.groupby("region"):
        d = g[g[col] >= DEGRADED]
        cust = c[c["gov_id"].isin(REGIONS[r])]
        summary.append({"region": r, "n_sites": int(len(g)), "n_degraded": int(len(d)),
                        "share_degraded": round(len(d) / max(len(g), 1), 3),
                        "impacted_customers": int(cust["site"].isin(d["site"]).sum()),
                        "mean_degradation": round(float(g[col].mean()), 3),
                        "top_rca": d["top_rca"].mode().iat[0] if len(d) else None,
                        "trend": round(float(g[col].mean() - g["degradation_rate_prev"].mean()), 3) if "degradation_rate_prev" in g else None})
    summary.sort(key=lambda x: -x["share_degraded"])
    # the degradation flag can fire on many busy hours: say when the threshold stops separating sites
    share = float((allsites[col] >= DEGRADED).mean()) if len(allsites) else 0.0
    note = (f"{round(100 * share)} % des sites dépassent le seuil de {round(100 * DEGRADED)} % : le seuil sépare mal les sites, "
            "l'ordre du plan vient de la priorité (valeur en jeu × gravité × récurrence)." if share > 0.5 else None)
    return {"granularity": granularity, "threshold": DEGRADED, "share_sites_degraded": round(share, 3),
            "threshold_note": note, "rule": SITE_RULE,
            "n_degraded": int(len(deg)), "n_impacted": int(deg["n_impacted"].fillna(0).sum()),
            "plan": _clean(plan), "regions": summary}


def simulate(store: Store, sites: list[str]):
    """M9: what if these sites were fixed? QoE recovers the points its network components lose. Churn: customers of
    the degraded sites among them lose the extra risk measured in the history (matched comparison, api/effects.py).
    An estimate with its interval, not a promise; no churn figure at all when the history estimate is missing."""
    comps = store.components
    c = store.customers[store.customers["site"].isin(sites)]
    if c.empty:
        return {"sites": sites, "n_customers": 0}
    net = comps[comps["msisdn"].isin(c["msisdn"]) & comps["component"].isin(["site_degradation", "site_incidents"])]
    gain = net.groupby("msisdn")["loss"].sum()           # points that a healthy site would give back
    q_after = (c.set_index("msisdn")["qoe_score"] + gain.reindex(c["msisdn"]).fillna(0).values).clip(upper=100)
    p = c["churn_score"]
    degraded = c["site"].map(store.sites.set_index("site")["degradation_rate"]).fillna(0) >= DEGRADED
    out = {"sites": sites, "n_customers": int(len(c)), "n_on_degraded_sites": int(degraded.sum()),
           "qoe_before": round(float(c["qoe_score"].mean()), 1), "qoe_after": round(float(q_after.mean()), 1),
           "at_risk_before": int(c["at_risk"].sum()), "churners_before": round(float(p.sum()), 1)}
    eff = churn_effect(store)
    if not eff:
        return out | {"at_risk_after": None, "churners_after": None, "churners_avoided": None,
                      "method": "La QoE récupère les points perdus sur « dégradation du site » et « incidents du site ». "
                                "Effet sur le churn non estimé : l'historique apparié (churn_effect.json) n'est pas fourni."}

    def after(key):
        rr = c["product"].map({k: v.get(key) for k, v in eff["by_product"].items()}).astype(float)
        factor = np.where(degraded & (rr > 1), 1 / rr, 1.0)      # no claim when the history shows no extra risk
        return p * factor

    p_after = after("rr")
    avoided = lambda x: round(float(p.sum() - x.sum()), 1)   # noqa: E731
    f2 = lambda x: f"{x:.2f}".replace(".", ",")   # noqa: E731
    effects = " ; ".join(f"{k} × {f2(v['rr'])} (IC 95 % {f2(v['rr_low'])}–{f2(v['rr_high'])})"
                         for k, v in eff["by_product"].items() if v.get("rr"))
    return out | {
        "at_risk_after": int((p_after >= store.high_churn).sum()),
        "churners_after": round(float(p_after.sum()), 1), "churners_avoided": avoided(p_after),
        "churners_avoided_low": avoided(after("rr_low")), "churners_avoided_high": avoided(after("rr_high")),
        "effect": eff["by_product"], "mock": bool(eff.get("mock")),
        "method": ("La QoE récupère les points perdus sur « dégradation du site » et « incidents du site ». Churn : dans "
                   f"l'historique{(' (' + eff['period'] + ')') if eff.get('period') else ''}, un client d'un site dégradé "
                   f"part plus qu'un client comparable (même produit, offre, ancienneté, trafic) d'un site sain : {effects}. "
                   "Les clients des sites dégradés réparés perdent ce surplus. Association, pas preuve causale."),
    }


# ---------------------------------------------------------------- T1 calibration (supports "p", not only its rank)
def calibration(store: Store):
    """Predicted vs observed churn for customers whose October is known (train set, out-of-fold scores).
    Without labels, compares the mean score with the base rate: a big gap means the scores are not probabilities."""
    c = store.customers
    base = (store.metrics.get("T1_churn") or {}).get("baseline")
    mean_p = float(c["churn_score"].mean()) if len(c) else None
    out = {"base_rate": base, "mean_score": None if mean_p is None else round(mean_p, 4), "warning": None}
    if base and mean_p and not 0.5 <= mean_p / base <= 2:
        out["warning"] = (f"Score moyen {100 * mean_p:.1f} % contre un taux de churn de {100 * base:.1f} % : les scores ne "
                          "sont pas des probabilités (sous-échantillonnage ?). Les calibrer avant d'additionner des p.")
    lab = c[c["churn_observed"].notna()][["churn_score", "churn_observed", "at_risk"]] if "churn_observed" in c else c.iloc[:0]
    if len(lab) < 100:
        return out | {"available": False}
    y, p = lab["churn_observed"].astype(float), lab["churn_score"]
    dec = pd.qcut(p.rank(method="first"), 10, labels=False)
    table = (lab.assign(d=dec).groupby("d").agg(n=("churn_score", "size"), predicted=("churn_score", "mean"),
                                                 observed=("churn_observed", "mean")).reset_index())
    top = lab["at_risk"]
    tp = float((y[top] == 1).sum())
    return out | {
        "available": True, "n": int(len(lab)), "observed_rate": round(float(y.mean()), 4),
        "predicted_rate": round(float(p.mean()), 4), "brier": round(float(((p - y) ** 2).mean()), 5),
        "at_risk": {"share": round(float(top.mean()), 4), "precision": round(tp / max(int(top.sum()), 1), 4),
                    "recall": round(tp / max(float(y.sum()), 1), 4),
                    "lift": round((tp / max(int(top.sum()), 1)) / max(float(y.mean()), 1e-9), 2)},
        "deciles": _clean(table.assign(d=table["d"] + 1).round(4)),
    }


# ---------------------------------------------------------------- output 4 + M7
def forecast(store: Store, gov=None, site=None):
    w = _read(store, "site_weekly.parquet")
    ev = _read(store, "events.json") or {"events": []}
    if w is None:
        return {"available": False}
    if site:
        w = w[w["site"] == site]
    elif gov:
        w = w[w["gov_id"] == gov]
    agg = w.groupby(["week", "kind"]).agg(degradation=("degradation_rate", "mean"), lower=("lower", "mean"),
                                           upper=("upper", "mean"), users=("avg_users", "sum")).reset_index()
    series = _clean(agg.sort_values("week").round(3))
    # before / during / after each event (mean degradation, observed weeks only)
    obs = w[w["kind"] == "observé"].copy()
    obs["week_d"] = pd.to_datetime(obs["week"])
    impacts = []
    for e in ev.get("events", []):
        s, t = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
        during = obs[(obs["week_d"] >= s - pd.Timedelta(days=6)) & (obs["week_d"] <= t)]
        before = obs[(obs["week_d"] < s - pd.Timedelta(days=6)) & (obs["week_d"] >= s - pd.Timedelta(days=34))]
        after = obs[(obs["week_d"] > t) & (obs["week_d"] <= t + pd.Timedelta(days=28))]
        if during.empty and before.empty:
            impacts.append({**e, "in_history": False})
            continue
        m = lambda x: round(float(x["degradation_rate"].mean()), 3) if len(x) else None  # noqa: E731
        impacts.append({**e, "in_history": True, "before": m(before), "during": m(during), "after": m(after)})
    nxt = [p for p in series if p["kind"] == "prévu"]
    return {"available": True, "scope": site or (store.gov_names.get(gov) if gov else "Tunisie"), "series": series,
            "events": impacts, "next_peak": max(nxt, key=lambda p: p["degradation"]) if nxt else None,
            "method": "Prévision par site : niveau récent + tendance + effet moyen des événements passés ; intervalle à ±(3 % + 1 % par semaine)."}


# ---------------------------------------------------------------- output 6 + M8
METRIC_LABEL = {"complaint_rate": "Réclamations pour 1 000 clients", "repeat_rate": "Taux de réitération (%)",
                "churn_rate": "Taux de churn (%)"}


def cx_kpis(store: Store, gov=None, product=None):
    k = _read(store, "cx_kpi_forecast.parquet")
    if k is None:
        return {"available": False}
    if gov:
        k = k[k["gov_id"] == gov]
    if product and product != "all":
        k = k[k["product"] == product]
    out = []
    for metric, g in k.groupby("metric"):
        m = g.groupby("month")[["predicted", "observed", "lower", "upper"]].mean().reset_index().sort_values("month")
        last_obs = m.dropna(subset=["observed"]).tail(1)
        gap = None
        if len(last_obs):
            r = last_obs.iloc[0]
            gap = round(float((r["observed"] - r["predicted"]) / r["predicted"] * 100), 1) if r["predicted"] else None
        out.append({"metric": metric, "label": METRIC_LABEL.get(metric, metric), "series": _clean(m.round(3)),
                    "gap_pct_last_month": gap})
    # per gouvernorat, next month predicted vs last observed (ranking)
    nxt = k.groupby(["gov_id", "metric", "month"])[["predicted", "observed"]].mean().reset_index()
    return {"available": True, "metrics": out,
            "note": "Prévisions avec intervalle ; l'écart prévu / observé est affiché ; aucune prévision n'est certaine.",
            "by_gov": _clean(nxt[nxt["month"] == nxt["month"].max()].assign(gov_name=lambda d: d["gov_id"].map(store.gov_names)))}


# ---------------------------------------------------------------- M5
def complaints(store: Store, gov=None, product=None):
    c = store.cust(product=product, gov=gov)
    cols = {"technique": "n_complaints_tech", "commerciale": "n_complaints_com", "résiliation": "n_complaints_res"}
    if not all(v in c for v in cols.values()):
        return {"available": False}
    n = max(len(c), 1)
    fam = [{"family": k, "volume": int(c[v].sum()), "per_1000": round(1000 * c[v].sum() / n, 1),
            "customers": int((c[v] > 0).sum())} for k, v in cols.items()]
    by_gov = (store.cust(product=product).assign(tot=lambda d: d[list(cols.values())].sum(axis=1))
              .groupby("gov_id").agg(n=("msisdn", "size"), tot=("tot", "sum"),
                                     multi=("multi_complainant", "sum"), unresolved=("unresolved", "sum")).reset_index())
    by_gov["per_1000"] = (1000 * by_gov["tot"] / by_gov["n"]).round(1)
    by_gov["gov_name"] = by_gov["gov_id"].map(store.gov_names)
    rows = c[c["multi_complainant"] | c["unresolved"]].sort_values("priority", ascending=False).head(100)
    return {"available": True, "n_customers": int(len(c)), "families": fam,
            "multi_complainants": int(c["multi_complainant"].sum()), "unresolved": int(c["unresolved"].sum()),
            "definitions": {"multi": "3 appels ou plus pour le même type de réclamation dans le même mois",
                            "unresolved": "rappelle pour la même typologie deux mois d'affilée ou plus"},
            "by_gov": _clean(by_gov.sort_values("per_1000", ascending=False)),
            "customers": store._customer_rows(rows) if len(rows) else []}


# ---------------------------------------------------------------- objective 1
def activation(store: Store, gov=None, product=None):
    c = store.cust(product=product, gov=gov)
    if "abnormal_start" not in c:
        return {"available": False}
    new = c[c["life_time"] <= 3]
    by_month = (new.groupby("activation_month").agg(n=("msisdn", "size"), abnormal=("abnormal_start", "sum"),
                                                     qoe=("qoe_score", "mean"), churn=("churn_score", "mean"))
                .reset_index().sort_values("activation_month"))
    by_month["abnormal_share"] = (by_month["abnormal"] / by_month["n"]).round(3)
    rows = new[new["abnormal_start"]].sort_values("priority", ascending=False).head(100)
    reasons = {
        "usage très faible le 1er mois": int((new["first_month_data_pct"] < 0.15).sum()),
        "réclamation dans les 20 premiers jours": int((new["first_complaint_days"] < 20).sum()),
        "QoE < 45": int((new["qoe_score"] < 45).sum()),
    }
    return {"available": True, "n_new": int(len(new)), "n_abnormal": int(new["abnormal_start"].sum()),
            "rule": "Démarrage anormal = usage data du 1er mois dans les 15 % les plus faibles, ou réclamation avant 20 jours, ou QoE < 45",
            "by_month": _clean(by_month.round(3)), "reasons": reasons,
            "customers": store._customer_rows(rows) if len(rows) else []}


def quality(store: Store):
    q = _read(store, "quality_report.json")
    return q if q else {"available": False}


def events(store: Store):
    return _read(store, "events.json") or {"events": []}


# ---------------------------------------------------------------- user actions (Livrable 2)
def _state_file(store: Store, name: str) -> Path:
    d = Path(store.path).parent / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _load(store, name):
    f = _state_file(store, name)
    return json.loads(f.read_text()) if f.exists() else []


def _save(store, name, rows):
    _state_file(store, name).write_text(json.dumps(rows, ensure_ascii=False, indent=2))


def list_actions(store: Store):
    return _load(store, "actions.json")


def create_action(store: Store, body: dict):
    rows = _load(store, "actions.json")
    a = {"id": uuid.uuid4().hex[:8], "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "status": "à faire", **{k: body.get(k) for k in ("kind", "target", "target_label", "title", "owner", "note", "due")}}
    rows.insert(0, a)
    _save(store, "actions.json", rows)
    return a


def update_action(store: Store, action_id: str, status: str):
    rows = _load(store, "actions.json")
    for r in rows:
        if r["id"] == action_id:
            r["status"] = status
    _save(store, "actions.json", rows)
    return next((r for r in rows if r["id"] == action_id), None)


    return {"ok": True}
