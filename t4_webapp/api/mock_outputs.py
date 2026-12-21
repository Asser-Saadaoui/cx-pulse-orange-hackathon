"""Write SYNTHETIC output tables with the agreed contract schemas.

Nothing here comes from the competition data: sites are random points inside the public
Map Tunisia délégations, customers and scores are random. Use it to build and demo the app
until the real tables from the EDA / model work land in $CX_DATA_DIR/outputs/.

    python api/mock_outputs.py [--customers 30000] [--sites 900] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "geo"))
from assign_sites import in_feature, load_polygons  # noqa: E402
import effects  # noqa: E402
import mock_extra  # noqa: E402
from store import AT_RISK_TOP, assign_segments  # noqa: E402

TYPOLOGIES = {  # codes quoted in the organisers' T2 page
    "RET632": "Echec de connexion",
    "RET634": "Lenteur",
    "REC541": "Perte de solde",
    "RES761": "Autre motif",
}
RCA = ["congestion", "interférence", "couverture", "transmission", "alimentation", "matériel radio"]
SEGMENTS = ["New", "Fragile", "Stable", "Fidèle haute valeur", "En décrochage"]
OFFERS_MOBILE = [("Prépayé Essentiel", "PREPAYE"), ("Prépayé Data+", "PREPAYE"),
                 ("Hybride 20", "HYBRIDE"), ("Hybride 35", "HYBRIDE"), ("Postpayé Pro", "POSTPAYE")]
OFFERS_MAXBOX = [("Maxbox 5G 100M", "POSTPAYE"), ("Maxbox 5G 300M", "POSTPAYE")]
PRG = ["Grand public", "Pro", "Convention", "Entreprise"]

# QoE formula used by the mock (the real one comes from the T3 work)
QOE_COMPONENTS = [
    # name, label, weight, applies_to, unit, good, bad, why
    ("voice_setup_success", "Appels établis", 0.15, "mobile", "%", 99.0, 95.0,
     "Un appel qui n'aboutit pas est l'échec le plus visible pour un client mobile."),
    ("voice_drop", "Coupures d'appel", 0.10, "mobile", "%", 0.5, 3.0,
     "Les coupures en cours d'appel sont fortement associées aux réclamations techniques."),
    ("web_rtt", "Latence (RTT)", 0.20, "all", "ms", 60.0, 250.0,
     "Le temps aller-retour (dl_rtt_us) mesure la réactivité ressentie sur le web et les applis."),
    ("dl_throughput", "Débit descendant", 0.15, "all", "Mbps", 20.0, 2.0,
     "Le débit conditionne téléchargements et vidéo ; comparé à la médiane de la technologie."),
    ("stall_ratio", "Coupures streaming", 0.15, "all", "%", 0.5, 5.0,
     "Le temps passé en buffering est la première cause d'abandon d'une vidéo."),
    ("page_fail", "Échecs de pages web", 0.10, "all", "%", 1.0, 8.0,
     "Pages qui ne s'ouvrent pas : échec franc, très perceptible."),
    ("site_degradation", "Dégradation du site (heures chargées)", 0.10, "all", "%", 10.0, 60.0,
     "Part des heures chargées où le site principal du client est dégradé (KPI radio horaires)."),
    ("site_incidents", "Incidents du site (30 j)", 0.05, "all", "min", 0.0, 600.0,
     "Minutes d'incident sur le site principal : panne vécue directement par le client."),
]


def subscore(value, good, bad):
    """100 at `good` or better, 0 at `bad` or worse, linear in between (works both directions)."""
    t = (np.asarray(value, dtype=float) - bad) / (good - bad)
    return np.clip(t, 0, 1) * 100


def random_points_in(feat, n, rng):
    x0, y0, x1, y1 = feat["bbox"]
    pts = []
    tries = 0
    while len(pts) < n and tries < n * 200:
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        tries += 1
        if in_feature(x, y, feat):
            pts.append((round(y, 2), round(x, 2)))  # rounded ~1 km like the real inventory
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=30000)
    ap.add_argument("--sites", type=int, default=900)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(os.environ.get("CX_DATA_DIR", ROOT / "data")) / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    govs = load_polygons(str(ROOT / "geo/tunisia-governorates-medium.geojson"), "id", "name_fr")
    dels = load_polygons(str(ROOT / "geo/tunisia-delegations-medium.geojson"), "id", "name_fr")
    gov_name = {g["id"]: g["name"] for g in govs}
    dcsv = pd.read_csv(ROOT / "geo/delegations.csv")
    pop = dict(zip(dcsv["id"], dcsv["population_2024"].fillna(1000)))

    # ---- sites: spread by population, at least 1 per délégation
    weights = np.array([pop.get(d["id"], 1000) for d in dels], dtype=float)
    per_del = np.maximum(1, np.round(weights / weights.sum() * a.sites)).astype(int)
    # a few "bad" areas so the map has a story
    bad_gov = {"TN-42": 0.35, "TN-71": 0.25, "TN-43": 0.2, "TN-32": 0.15}
    rows = []
    counter = {}
    for d, n in zip(dels, per_del):
        gid = d["gov"]
        for lat, lon in random_points_in(d, n, rng):
            counter[gid] = counter.get(gid, 0) + 1
            code = f"Z{gid[-2:]}_{counter[gid]:04d}"
            techs = ["2G", "3G", "4G"] + (["5G"] if rng.random() < 0.35 else [])
            rows.append(dict(site=code, latitude=lat, longitude=lon, gouvernorat=gov_name[gid].upper(),
                             ville=d["name"], gov_id=gid, gov_name=gov_name[gid], deleg_id=d["id"],
                             deleg_name=d["name"], technologies=",".join(techs),
                             n_cells=int(rng.integers(3, 25)), computed_at=now))
    sites = pd.DataFrame(rows)
    sites["badness"] = sites["gov_id"].map(bad_gov).fillna(0) + rng.beta(1.5, 6, len(sites))
    sites.drop(columns="badness").to_parquet(out / "geo_sites.parquet", index=False)

    # ---- customers
    n = a.customers
    site_idx = rng.integers(0, len(sites), n)
    s = sites.iloc[site_idx].reset_index(drop=True)
    is_maxbox = rng.random(n) < 0.5
    offers = [OFFERS_MAXBOX[i % 2] if m else OFFERS_MOBILE[i % 5]
              for i, m in zip(rng.integers(0, 10, n), is_maxbox)]
    cust = pd.DataFrame({
        "msisdn": [f"MSI_{x}" for x in rng.choice(np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")), (n, 12)).view(f"<U12").ravel()],
        "product": np.where(is_maxbox, "maxbox", "mobile"),
        "offer_name": [o[0] for o in offers],
        "type_offre": [o[1] for o in offers],
        "prgname": rng.choice(PRG, n, p=[0.8, 0.1, 0.05, 0.05]),
        "life_time": rng.integers(1, 120, n),
        "site": s["site"], "gouvernorat": s["gov_name"], "gov_id": s["gov_id"],
        "deleg_id": s["deleg_id"], "deleg_name": s["deleg_name"],
        "value_pct": rng.uniform(0, 1, n).round(3),
    })
    cust = cust.drop_duplicates("msisdn").reset_index(drop=True)
    n = len(cust)
    # Maxbox revenue is 0 in the BSS: its value rank comes from the offer tier, then tenure (mobile: from revenue)
    mx = cust["product"] == "maxbox"
    tier = cust["offer_name"].map({o: i for i, (o, _) in enumerate(OFFERS_MAXBOX)})
    cust.loc[mx, "value_pct"] = (tier[mx] * 1000 + cust.loc[mx, "life_time"]).rank(pct=True).round(3)
    badness = sites.set_index("site").loc[cust["site"], "badness"].to_numpy()

    # raw QoE parameters, worse where the site is "bad"
    raw = {
        "voice_setup_success": 99.5 - rng.gamma(1.2, 1.0 + 4 * badness),
        "voice_drop": rng.gamma(1.1, 0.4 + 2.5 * badness),
        "web_rtt": 50 + rng.gamma(2.0, 20 + 90 * badness),
        "dl_throughput": np.maximum(0.3, rng.normal(22 - 25 * badness, 6)),
        "stall_ratio": rng.gamma(1.0, 0.4 + 4 * badness),
        "page_fail": rng.gamma(1.1, 0.8 + 5 * badness),
        "site_degradation": np.clip(100 * (0.08 + 0.7 * badness + rng.normal(0, 0.05, n)), 0, 100),
        "site_incidents": rng.gamma(0.6, 30 + 700 * badness),
    }
    comp_rows = []
    total = np.zeros(n)
    wsum = np.zeros(n)
    for name, label, w, applies, unit, good, bad, _ in QOE_COMPONENTS:
        mask = np.ones(n, bool) if applies == "all" else (cust["product"] == applies).to_numpy()
        sc = subscore(raw[name], good, bad)
        total += np.where(mask, sc * w, 0)
        wsum += np.where(mask, w, 0)
        comp_rows.append(pd.DataFrame({"msisdn": cust["msisdn"][mask], "component": name, "label": label,
                                       "raw_value": np.round(raw[name][mask], 2), "unit": unit,
                                       "subscore": np.round(sc[mask], 1), "weight": w}))
    cust["qoe_score"] = np.round(total / wsum, 1)
    comps = pd.concat(comp_rows, ignore_index=True)
    wtot = comps.groupby("msisdn")["weight"].transform("sum")
    comps["weight"] = (comps["weight"] / wtot).round(4)  # renormalised (Maxbox has no voice)
    comps["contribution"] = (comps["subscore"] * comps["weight"]).round(2)
    # gap vs a perfect score, for "what pulls the score down"
    comps["loss"] = ((100 - comps["subscore"]) * comps["weight"]).round(2)
    comps["computed_at"] = now
    comps.to_parquet(out / "qoe_components.parquet", index=False)

    # churn: base 2.6 %, higher with low QoE, short tenure, past churn
    past_churn = rng.random(n) < 0.05
    sos_dep = rng.random(n) < 0.12
    recharge_drop = rng.random(n) < 0.15
    logit = (-4.2 + 0.045 * (70 - cust["qoe_score"]) + 1.6 * past_churn + 0.7 * recharge_drop
             + 0.4 * sos_dep - 0.01 * cust["life_time"] + rng.normal(0, 0.6, n))
    cust["churn_score"] = np.round(1 / (1 + np.exp(-logit)), 4)
    cust["churn_pct_rank"] = cust["churn_score"].rank(pct=True).round(4)

    def reasons(i):
        r = []
        if past_churn[i]:
            r.append({"feature": "Churn déjà observé (mois passés)", "value": "oui", "effect": 0.31})
        if recharge_drop[i]:
            r.append({"feature": "Baisse des recharges sur 3 mois", "value": "-42 %", "effect": 0.14})
        q = cust.at[i, "qoe_score"]
        r.append({"feature": "Score QoE", "value": f"{q:.0f}/100", "effect": round(0.004 * (70 - q), 3)})
        if sos_dep[i]:
            r.append({"feature": "Dépendance au crédit SOS", "value": "oui", "effect": 0.06})
        lt = cust.at[i, "life_time"]
        r.append({"feature": "Ancienneté", "value": f"{lt} mois", "effect": round(-0.0008 * lt + 0.02, 3)})
        return json.dumps(sorted(r, key=lambda x: -abs(x["effect"]))[:4], ensure_ascii=False)

    cust["churn_top_reasons"] = [reasons(i) for i in range(n)]

    # next contact typology (T2-like), depends on QoE and product
    codes = list(TYPOLOGIES)
    base = np.array([0.32, 0.26, 0.24, 0.18])
    tops, full = [], []
    for q, prod in zip(cust["qoe_score"], cust["product"]):
        p = base.copy()
        p[0] += 0.004 * max(0, 70 - q)
        p[1] += 0.005 * max(0, 70 - q) + (0.08 if prod == "maxbox" else 0)
        p = rng.dirichlet(p * 30)
        order = np.argsort(-p)[:3]
        tops.append([(codes[k], round(float(p[k]), 3)) for k in order])
        full.append(p)
    full = np.array(full)
    for f in ["RET", "REC", "RES"]:   # T2 family probabilities: sum over the codes of the family
        cust[f"p_{f.lower()}"] = full[:, [i for i, k in enumerate(codes) if k.startswith(f)]].sum(axis=1).round(3)
    cust["next_typology"] = [t[0][0] for t in tops]
    cust["next_typology_label"] = cust["next_typology"].map(TYPOLOGIES)
    cust["next_typology_proba"] = [t[0][1] for t in tops]
    cust["next_typology_top3"] = [json.dumps([{"code": c, "label": TYPOLOGIES[c], "proba": p} for c, p in t],
                                             ensure_ascii=False) for t in tops]
    cust["n_contacts_90d"] = rng.poisson(0.3 + 0.03 * np.maximum(0, 70 - cust["qoe_score"]))
    cust["last_typology"] = np.where(cust["n_contacts_90d"] > 0, rng.choice(codes, n), None)
    cust["n_incidents_site_30d"] = rng.poisson(0.5 + 6 * badness)

    # sales columns (separate generator, so the numbers above stay the same for a given seed)
    r2 = np.random.default_rng(a.seed + 1000)
    pdv_types = ["BOUTIQUE", "FRANCHISE", "INDIRECT", "LAB2.0"]
    letters = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"))
    pdvs = {gid: [f"PDV_{''.join(r2.choice(letters, 8))}" for _ in range(4)] for gid in sorted(gov_name)}
    pdv_type = {p: r2.choice(pdv_types, p=[0.3, 0.3, 0.35, 0.05]) for ps in pdvs.values() for p in ps}
    all_pdv = [p for ps in pdvs.values() for p in ps]
    local = r2.random(n) < 0.85    # most SIMs are sold in the customer's own gouvernorat
    cust["entity_name"] = [r2.choice(pdvs[g]) if loc else r2.choice(all_pdv) for g, loc in zip(cust["gov_id"], local)]
    cust["entity_type_name"] = cust["entity_name"].map(pdv_type)
    cust["data_use_pct"] = r2.uniform(0, 1, n).round(3)
    mobile = (cust["product"] == "mobile").to_numpy()
    cust["sos_dependent"] = [bool(x) if m else None for x, m in zip(sos_dep[:n], mobile)]
    trend = np.where(recharge_drop[:n], -r2.uniform(0.3, 0.6, n), r2.normal(0, 0.1, n))
    cust["recharge_trend_3m"] = np.where(mobile, np.round(trend, 2), np.nan)

    # formula inputs (separate generator again)
    r4 = np.random.default_rng(a.seed + 3000)
    drop = np.where(recharge_drop[:n], -r4.uniform(0.3, 0.6, n), r4.normal(0, 0.1, n))
    cust["usage_trend_3m"] = np.round(drop, 2)                      # data volume change over 3 months
    contacted = cust["n_contacts_90d"].to_numpy() > 0
    cust["last_contact_days"] = np.where(contacted, r4.integers(1, 91, n), np.nan)
    typed = r4.random(n) < 0.7     # typology known for train customers before November; T2 probability otherwise
    k = cust["n_contacts_90d"].to_numpy()
    cust["contacts_tech_90d"] = np.where(typed, r4.binomial(k, cust["p_ret"].to_numpy()),
                                         np.round(k * cust["p_ret"].to_numpy(), 3))
    train = r4.random(n) < 0.6     # October known for train customers (out-of-fold scores in the real table)
    cust["churn_observed"] = np.where(train, (r4.random(n) < cust["churn_score"].to_numpy()).astype(float), np.nan)
    cust["computed_at"] = now

    # ---- site scores
    high = cust["churn_score"].quantile(1 - AT_RISK_TOP)
    g = cust.groupby("site")
    ss = pd.DataFrame({
        "n_customers": g.size(),
        "mean_qoe": g["qoe_score"].mean().round(1),
        "share_qoe_low": g["qoe_score"].apply(lambda x: (x < 50).mean()).round(3),
        "mean_churn_score": g["churn_score"].mean().round(4),
        "n_high_churn": g["churn_score"].apply(lambda x: int((x >= high).sum())),
    }).reset_index()
    ss = sites.drop(columns=["computed_at"]).merge(ss, on="site", how="left")
    ss["n_customers"] = ss["n_customers"].fillna(0).astype(int)
    ss["n_high_churn"] = ss["n_high_churn"].fillna(0).astype(int)
    fam = cust.assign(f=cust["next_typology"].str[:3]).pivot_table(index="site", columns="f", values="msisdn",
                                                                   aggfunc="count", fill_value=0)
    for f in ["RET", "REC", "RES"]:
        ss[f"contacts_{f.lower()}"] = ss["site"].map(fam[f] if f in fam else {}).fillna(0).astype(int)
    ss["top_typology"] = ss["site"].map(cust.groupby("site")["next_typology"].agg(lambda x: x.mode().iat[0]))
    ss["incidents_30d"] = rng.poisson(0.3 + 5 * ss["badness"])
    ss["incident_minutes_30d"] = (ss["incidents_30d"] * rng.gamma(2, 60, len(ss))).round(0)
    ss["degradation_rate"] = np.clip(0.06 + 0.75 * ss["badness"] + rng.normal(0, 0.04, len(ss)), 0, 1).round(3)
    ss["top_rca"] = rng.choice(RCA, len(ss), p=[0.4, 0.15, 0.15, 0.12, 0.1, 0.08])
    ss["site_down_hours"] = rng.poisson(1 + 20 * ss["badness"])
    ss["computed_at"] = now

    # ---- cahier des charges extras (separate generator: the numbers above stay the same for a given seed)
    r3 = np.random.default_rng(a.seed + 2000)
    ss = mock_extra.extend_sites(ss, r3)
    cust = mock_extra.extend_customers(cust, comps, ss, r3)
    cust["segment"] = assign_segments(cust)       # the app's rule (store.py), from observed states only
    cust.to_parquet(out / "customers.parquet", index=False)
    r5 = np.random.default_rng(a.seed + 4000)
    eff = effects.summarize(mock_extra.churn_history(cust, ss, r5))
    (out / "churn_effect.json").write_text(json.dumps({"mock": True, **eff}, ensure_ascii=False, indent=2))
    mock_extra.site_weekly(ss, r3).to_parquet(out / "site_weekly.parquet", index=False)
    mock_extra.cx_kpi_forecast(cust, r3).to_parquet(out / "cx_kpi_forecast.parquet", index=False)
    (out / "events.json").write_text(json.dumps({"mock": True, "events": mock_extra.EVENTS}, ensure_ascii=False, indent=2))
    (out / "quality_report.json").write_text(json.dumps(mock_extra.quality_report(len(cust), len(ss)), ensure_ascii=False, indent=2))
    ss.drop(columns="badness").to_parquet(out / "site_scores.parquet", index=False)

    # ---- metrics + formula
    (out / "model_metrics.json").write_text(json.dumps({
        "mock": True,
        "T1_churn": {"metric": "PR-AUC", "validation": 0.214, "public_lb": None, "baseline": 0.026,
                     "test_period": "octobre 2026", "model": "gradient boosting (mock)",
                     # share of month-m churners active again in m+1 (BSS history); mobile ≈ ½ per the organisers
                     "return_rate": {"mobile": 0.5, "maxbox": 0.2}},
        "T2_typology": {"metric": "F1 pondéré", "validation": 0.287, "public_lb": None, "baseline": 0.1216,
                        "model": "gradient boosting (mock)"},
        "T3_qoe": {"metric": "corrélation avec le churn de novembre", "pearson": 0.18, "spearman": 0.21,
                   "public_lb": None},
    }, ensure_ascii=False, indent=2))
    (out / "qoe_formula.json").write_text(json.dumps({
        "mock": True,
        "description": "QoE = somme pondérée de sous-scores 0–100 ; un sous-score vaut 100 au seuil « bon », 0 au seuil « mauvais », linéaire entre les deux. Poids renormalisés quand une composante ne s'applique pas (Maxbox : pas de voix).",
        "components": [dict(name=c[0], label=c[1], weight=c[2], applies_to=c[3], unit=c[4], good=c[5], bad=c[6], why=c[7])
                       for c in QOE_COMPONENTS],
    }, ensure_ascii=False, indent=2))
    print(f"mock outputs in {out}: {len(sites)} sites, {n} customers, {len(comps)} QoE component rows")


if __name__ == "__main__":
    main()
