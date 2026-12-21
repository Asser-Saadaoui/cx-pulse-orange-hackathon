"""Load the output tables once and answer the questions the web app and the agent ask.

All numbers shown in the app come from here, so the agent and the UI always agree.
Tables are read from $CX_DATA_DIR/outputs (default: <repo>/data/outputs).
"""
from __future__ import annotations

import copy
import json
import os
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Formulas: the reasons and the papers behind each one are in the Obsidian note "CX Pulse - Formulas".
AT_RISK_TOP = 0.05   # "à risque" = the 5 % highest churn probabilities (≈ 2 × the 2.6 % base rate; the profit-optimal
                     # share to target sits near the base rate: 4 % on average over 11 telco sets, Verbeke 2012)
LOW_QOE = 65         # cahier des charges action threshold: below 65 = "fortement dégradée" or "critique"
CRITICAL_QOE = 50    # cahier grid: below 50 = "critique"
DEGRADED = 0.30      # a site is degraded when ≥ 30 % of its busy hours are degraded (check the spread on real data)
RECENT_CONTACT_DAYS = 60
FAMILIES = ("RET", "REC", "RES")

LAYERS = {
    "churn": ("Part de clients à risque de churn (top 5 % national)", "%"),
    "qoe": ("Score QoE moyen", "/100"),
    "typology": ("Contacts techniques pour 1 000 clients (90 j)", ""),
    "incidents": ("Incidents par site (30 j)", ""),
    "degradation": ("Heures chargées dégradées", "%"),
    "global": ("Part de clients sous 65 (score global)", "%"),
    "qos": ("Score réseau des sites (QoS)", "/100"),
    "complaints": ("Réclamations pour 1 000 clients", ""),
    "tech": ("Part de sites avec la 5G", "%"),
}
GLOBAL_WEIGHTS = {"score_behaviour": 0.4, "score_qos": 0.2, "qoe_score": 0.4}   # cahier des charges, output 1
GLOBAL_THRESHOLD = 65
USAGE_COLS = {"voix": "qoe_voice", "data": "qoe_web", "video": "qoe_video"}
SOURCE_BY_TABLE = {"customers": "BSS, réclamations, scores T1/T2/T3", "site_scores": "KPI radio, incidents, inventaire",
                   "qoe_components": "SmartCare voix et user plane"}

PRIORITY_RULE = ("Priorité = probabilité de churn nette × rang de valeur × (1 + G), où G = 1 si QoE < 50, 0,5 si QoE "
                 "50–65, 0 sinon ou sans mesure ; nette = × (1 − taux de retour du produit)")
VALUE_RULE = ("Valeur en jeu = probabilité de churn nette × rang de valeur dans son produit (0–1). Montants masqués "
              "par un facteur secret et revenu Maxbox à 0 : seuls les rangs sont montrés.")
SITE_RULE = ("Priorité site = valeur en jeu des clients du site avec QoE < 65 × (1 − QoS/100) × "
             "(1 + semaines de récurrence / 4)")
SEGMENT_RULE = ("Segments, dans cet ordre : New (≤ 3 mois) · Irrité (contact il y a ≤ 60 j, multi-réclamant ou "
                "réclamation non résolue) · Fragile (QoE < 65) · En décrochage (recharges, ou data pour Maxbox, "
                "−30 % ou plus sur 3 mois) · Fidèle haute valeur (top 25 % de valeur de son produit et ≥ 24 mois) · "
                "Stable. Aucun segment n'utilise le score de churn : le risque par segment est un résultat.")
TYPOLOGY_RULE = ("Contacts techniques pour 1 000 clients (90 j) : typologie observée quand elle est connue, sinon "
                 "probabilité T2 des codes RET ; les motifs d'une zone = somme des probabilités T2 (s'ils appellent)")

# Columns the sales features use. Older tables may not have them: they are added empty, and the rules
# that need them are skipped ("donnée non disponible").
OPTIONAL_CUSTOMER_COLS = {
    "type_offre": None,          # PREPAYE / HYBRIDE / POSTPAYE (BSS)
    "entity_name": None,         # point of sale that sold the SIM, token PDV_… (BSS)
    "entity_type_name": None,    # BOUTIQUE / FRANCHISE / INDIRECT / LAB2.0… (BSS)
    "data_use_pct": np.nan,      # percentile 0–1 of monthly data volume within the product
    "sos_dependent": None,       # SOS credit bought in at least 2 of the last 3 months (mobile)
    "recharge_trend_3m": np.nan,  # top-up change over 3 months, e.g. -0.42 = -42 % (mobile)
    # formula inputs (each has a fallback, so older tables still load)
    "usage_trend_3m": np.nan,     # monthly data volume change over 3 months (Maxbox décrochage; mobile uses top-ups)
    "last_contact_days": np.nan,  # days since the last contact (lot_teams); empty = no contact
    "p_ret": np.nan,              # T2: sum of the probabilities of the RET codes (same for REC, RES)
    "p_rec": np.nan,
    "p_res": np.nan,
    "contacts_tech_90d": np.nan,  # technical contacts in 90 days: observed family, else T2 probability if untyped
    "churn_observed": np.nan,     # October label of train customers (their churn_score must be out-of-fold)
}

# Sales rules (suggest_offer). Shown to the user with each advice, so the jury can read them.
SALES_RULES = {
    "A1": f"Motif technique probable (RET) et QoE < {LOW_QOE} : ne rien vendre ; reconnaître le problème, geste "
          "commercial, signaler le site à l'équipe réseau.",
    "A2": "Motif résiliation probable (RES) : appel de rétention par l'équipe fidélisation avant toute offre.",
    "A3": "Motif commercial probable (REC : solde, facture) : régler la demande, geste commercial, puis offre.",
    "A4": f"QoE < {LOW_QOE} sans motif technique : rassurer sur le réseau avant de proposer une offre.",
    "A0": "Pas de signal bloquant : vente possible.",
    "O1": "Prépayé avec valeur ≥ top 40 % ou dépendant du crédit SOS : proposer l'hybride le plus courant.",
    "O2": "Usage data ≥ top 20 % et valeur < médiane : proposer l'offre au-dessus dans la même gamme.",
    "O3": "Maxbox avec usage data ≥ top 20 % : proposer le débit au-dessus.",
    "O4": "Segment « Fidèle haute valeur » sans autre offre : programme fidélité, offre au-dessus.",
    "O5": "Segment « New » (≤ 3 mois) : accompagnement des 90 premiers jours, bonus data d'accueil.",
    "O6": "Recharges en baisse d'au moins 30 % sur 3 mois : bonus sur la prochaine recharge.",
}

ACTIONS_BY_FAMILY = {
    "RET": "Appel proactif + vérification technique du site",
    "REC": "Appel proactif + geste commercial (bonus data / solde)",
    "RES": "Appel de rétention par l'équipe fidélisation",
}
CAMPAIGN_BY_SEGMENT = {
    "New": "Accompagnement des 90 premiers jours (SMS d'accueil, bonus data)",
    "Irrité": "Rappel de service : régler la réclamation, geste commercial ; rien à vendre avant la résolution",
    "Fragile": "Réparer leurs sites en priorité + message proactif (ils n'appellent pas)",
    "En décrochage": "Appel de rétention + bonus sur la prochaine recharge (pas de cause réseau connue)",
    "Fidèle haute valeur": "Programme fidélité, upgrade d'offre",
    "Stable": "Pas d'action ciblée ; surveiller",
}


def qoe_gravity(q) -> np.ndarray:
    """G in the call-first rule, on the cahier grid: 1 below 50, 0.5 for 50–65, 0 from 65 or when QoE is unknown."""
    q = pd.to_numeric(pd.Series(q), errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        return np.select([q < CRITICAL_QOE, q < LOW_QOE], [1.0, 0.5], 0.0)


def assign_segments(c: pd.DataFrame) -> pd.Series | None:
    """Segments from observed states only (never from churn_score), first match wins:
    explicit voice (complaint) before a known network cause before a behaviour without known cause."""
    if not {"life_time", "qoe_score", "value_pct", "product"} <= set(c.columns):
        return None

    def col(name, default=np.nan):
        return c[name] if name in c else pd.Series(default, index=c.index)

    flag = lambda name: col(name, False).astype("boolean").fillna(False).astype(bool)  # noqa: E731
    new = col("life_time") <= 3
    last = col("last_contact_days")
    recent = (last <= RECENT_CONTACT_DAYS) if last.notna().any() else (col("n_contacts_90d", 0).fillna(0) > 0)
    irritated = recent | flag("multi_complainant") | flag("unresolved")
    fragile = c["qoe_score"] < LOW_QOE
    usage = col("usage_trend_3m")
    trend = np.where(c["product"] == "mobile", col("recharge_trend_3m").fillna(usage), usage)
    declining = pd.Series(trend, index=c.index) <= -0.30
    loyal = (c["value_pct"] >= 0.75) & (c["life_time"] >= 24)
    return pd.Series(np.select([new, irritated, fragile, declining, loyal],
                               ["New", "Irrité", "Fragile", "En décrochage", "Fidèle haute valeur"], "Stable"),
                     index=c.index)


def data_dir() -> Path:
    return Path(os.environ.get("CX_DATA_DIR", ROOT / "data")) / "outputs"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(s.replace("-", " ").replace("_", " ").split())


class DataNotLoaded(Exception):
    """The model outputs (T1, T2, T3) are not in the data folder yet: the app says so instead of failing."""


class Store:
    def __init__(self, path: Path | None = None):
        p = path or data_dir()
        self.path = p
        missing = [f for f in ("customers.parquet", "site_scores.parquet", "qoe_components.parquet") if not (p / f).exists()]
        if missing:
            raise DataNotLoaded(f"{p}: missing {', '.join(missing)}")
        self.customers = pd.read_parquet(p / "customers.parquet")
        self.sites = pd.read_parquet(p / "site_scores.parquet")
        self.components = pd.read_parquet(p / "qoe_components.parquet")
        self.metrics = json.loads((p / "model_metrics.json").read_text()) if (p / "model_metrics.json").exists() else {}
        self.formula = json.loads((p / "qoe_formula.json").read_text()) if (p / "qoe_formula.json").exists() else {}
        self.mock = bool(self.metrics.get("mock") or self.formula.get("mock"))
        c = self.customers
        for col, default in OPTIONAL_CUSTOMER_COLS.items():
            if col not in c.columns:
                c[col] = default
        c["family"] = c["next_typology"].str[:3]
        c["action"] = c["family"].map(ACTIONS_BY_FAMILY).fillna("Appel proactif")
        # T1: "at risk" = top 5 % of the probabilities; net = minus the churners who come back by themselves
        self.high_churn = float(c["churn_score"].quantile(1 - AT_RISK_TOP)) if len(c) else 1.0
        c["at_risk"] = c["churn_score"] >= self.high_churn
        c["churn_rank"] = c["churn_score"].rank(pct=True)
        self.return_rate = {k: float(v) for k, v in ((self.metrics.get("T1_churn") or {}).get("return_rate") or {}).items()}
        c["return_rate"] = c["product"].map(self.return_rate).fillna(0.0).clip(0, 1)
        c["churn_net"] = (c["churn_score"] * (1 - c["return_rate"])).round(4)
        # value: rank within the product (Maxbox revenue is 0 in the BSS, amounts are masked); unknown = median
        c["value_pct"] = c.groupby("product")["value_pct"].rank(pct=True).fillna(0.5).round(3)
        c["value_at_risk"] = (c["churn_net"] * c["value_pct"]).round(4)
        # call first: expected value lost × (1 + G), G = how much a fixable bad experience adds to the odds of saving them
        c["qoe_gravity"] = qoe_gravity(c["qoe_score"])
        c["priority"] = (c["value_at_risk"] * (1 + c["qoe_gravity"])).round(4)
        # T2: family probabilities and expected technical contacts
        self.typo_long = self._typology_long(c)
        t = self.typo_long
        fam = (t.assign(f=t["code"].str[:3]).pivot_table(index="row", columns="f", values="proba", aggfunc="sum")
               if len(t) else pd.DataFrame())
        for f in FAMILIES:
            col = f"p_{f.lower()}"
            c[col] = c[col].fillna(fam[f].reindex(c.index) if f in fam.columns else np.nan)
        c["contacts_tech_90d"] = c["contacts_tech_90d"].fillna(c["n_contacts_90d"] * c["p_ret"])
        seg = assign_segments(c)
        if seg is not None:
            c["segment"] = seg
        s = self.sites
        site_risk = c.groupby("site")["at_risk"].sum()
        s["n_high_churn"] = s["site"].map(site_risk).fillna(0).astype(int)
        # fix first: value at stake among the badly served customers × network severity × chronicity
        stake = c[c["qoe_score"] < LOW_QOE].groupby("site")["value_at_risk"].sum()
        s["value_at_stake"] = s["site"].map(stake).fillna(0).round(3)
        sev = s["degradation_rate"]
        if "score_qos" in s:
            sev = (1 - s["score_qos"] / 100).fillna(sev)
        s["severity"] = sev.clip(0, 1).round(3)
        rec = s["recurrence_weeks"].fillna(0) if "recurrence_weeks" in s else 0
        s["priority"] = (s["value_at_stake"] * s["severity"] * (1 + rec / 4)).round(4)
        if len(t):   # main reason per site = largest sum of T2 probabilities
            by_site = t.assign(site=c["site"].reindex(t["row"]).to_numpy()).groupby(["site", "code"])["proba"].sum()
            s["top_typology"] = s["site"].map(by_site.groupby(level=0).idxmax().map(lambda x: x[1]))
        self.gov_names = dict(zip(s["gov_id"], s["gov_name"]))
        self.del_names = dict(zip(s["deleg_id"], s["deleg_name"]))
        self.updated = str(c["computed_at"].iloc[0]) if "computed_at" in c and len(c) else None

    @staticmethod
    def _typology_long(c: pd.DataFrame) -> pd.DataFrame:
        """One row per customer × predicted code (T2 top 3), probabilities rescaled to sum to 1 over the top 3."""
        cols = ["row", "code", "label", "proba"]
        if "next_typology_top3" not in c:
            return pd.DataFrame(columns=cols)
        rows = [(i, t["code"], t["label"], float(t["proba"]))
                for i, js in zip(c.index, c["next_typology_top3"]) if isinstance(js, str) and js
                for t in json.loads(js)]
        t = pd.DataFrame(rows, columns=cols)
        if len(t):
            t["proba"] = t["proba"] / t.groupby("row")["proba"].transform("sum")
        return t

    def typologies(self, c: pd.DataFrame, k: int = 4) -> list[dict]:
        """Expected mix of contact reasons if these customers call: sum of T2 probabilities, not a count of argmaxes."""
        t = self.typo_long[self.typo_long["row"].isin(c.index)]
        if t.empty:
            return []
        share = t.groupby(["code", "label"])["proba"].sum() / t["row"].nunique()
        return [{"code": code, "label": label, "share": round(float(v), 3)}
                for (code, label), v in share.sort_values(ascending=False).head(k).items()]

    def rules(self) -> dict:
        """Every rule the app applies, with today's thresholds: shown on the Méthode page and used by the agent."""
        return {
            "at_risk": f"À risque = les {round(100 * AT_RISK_TOP)} % de probabilités de churn les plus hautes "
                       f"(aujourd'hui p ≥ {self.high_churn:.3f})".replace(".", ",") + ".",
            "net": ("Probabilité nette = probabilité × (1 − taux de retour du produit) : part des churners redevenus actifs le "
                    "mois suivant (historique BSS). " + (", ".join(f"{k} {round(100 * v)} %" for k, v in self.return_rate.items())
                                                       or "Taux non fourni : risque brut.")),
            "value": VALUE_RULE, "priority": PRIORITY_RULE, "site": SITE_RULE, "segments": SEGMENT_RULE,
            "typology": TYPOLOGY_RULE,
            "qoe": f"Expérience dégradée si QoE < {LOW_QOE} (seuil d'action du cahier des charges) ; critique si < {CRITICAL_QOE}.",
            "thresholds": {"at_risk_top": AT_RISK_TOP, "high_churn": round(self.high_churn, 4), "low_qoe": LOW_QOE,
                           "critical_qoe": CRITICAL_QOE, "degraded": DEGRADED, "return_rate": self.return_rate},
        }

    # ---------- filters
    def cust(self, product=None, segment=None, gov=None, deleg=None, site=None, pdv=None, offer=None) -> pd.DataFrame:
        c = self.customers
        m = np.ones(len(c), bool)
        if offer and offer != "all":
            m &= (c["offer_name"] == offer).to_numpy()
        if pdv:
            m &= (c["entity_name"] == pdv).to_numpy()
        if product and product != "all":
            m &= (c["product"] == product).to_numpy()
        if segment and segment != "all":
            m &= (c["segment"] == segment).to_numpy()
        if gov:
            m &= (c["gov_id"] == gov).to_numpy()
        if deleg:
            m &= (c["deleg_id"] == deleg).to_numpy()
        if site:
            m &= (c["site"] == site).to_numpy()
        return c[m]

    # ---------- aggregates
    @staticmethod
    def qcol(usage=None) -> str:
        """QoE column for a usage filter (voix / data / video); the overall score otherwise."""
        return USAGE_COLS.get(usage or "", "qoe_score")

    # ------------------------------------------------------------------ period (network only)
    PERIOD_COLS = {"day": "degradation_day", "week": "degradation_week"}

    def at(self, period: str | None) -> "Store":
        """The same store with network figures for the last day or week instead of the month.

        Only the share of degraded busy hours has a day and a week (site KPIs are hourly); customer scores
        (churn, QoE, contacts) are monthly outputs of T1/T2/T3 and do not change with the period.
        A site without a value for that period keeps its monthly value.
        """
        col = self.PERIOD_COLS.get(period or "month")
        if not col or col not in self.sites:
            return self
        cache = self.__dict__.setdefault("_period_views", {})
        if period not in cache:
            view = copy.copy(self)
            view.__dict__.pop("_period_views", None)
            view.sites = self.sites.assign(degradation_rate=self.sites[col].fillna(self.sites["degradation_rate"]))
            view.period = period
            cache[period] = view
        return cache[period]

    def _agg(self, c: pd.DataFrame, usage=None) -> dict:
        n = len(c)
        if n == 0:
            return {"n_customers": 0, "share_high_churn": None, "mean_qoe": None, "share_low_qoe": None,
                    "share_ret": None, "n_high_churn": 0, "share_global_low": None, "mean_global": None,
                    "complaints_per_1000": None, "expected_churners": 0, "value_at_risk": 0, "tech_per_1000": None}
        q = self.qcol(usage)
        qv = c[q] if q in c else c["qoe_score"]

        def mean(col, d=1):
            return round(float(c[col].mean()), d) if col in c and c[col].notna().any() else None

        def share(mask):
            return round(float(mask.mean()), 4)

        tech = c["contacts_tech_90d"].dropna()
        contacts = c.loc[tech.index, "n_contacts_90d"].sum()
        out = {
            "n_customers": int(n),
            "n_high_churn": int(c["at_risk"].sum()),
            "share_high_churn": share(c["at_risk"]),
            "expected_churners": round(float(c["churn_score"].sum()), 1),     # Σ p: departures expected in October
            "value_at_risk": round(float(c["value_at_risk"].sum()), 1),
            "mean_qoe": round(float(qv.mean()), 1) if qv.notna().any() else None,
            "share_low_qoe": round(float((qv < LOW_QOE).sum() / qv.notna().sum()), 4) if qv.notna().any() else None,
            # technical contacts: per 1 000 customers, and as a share of all contacts (contact-weighted, not argmax)
            "tech_per_1000": round(float(1000 * tech.sum() / len(tech)), 1) if len(tech) else None,
            "share_ret": round(float(tech.sum() / contacts), 4) if len(tech) and contacts > 0 else None,
            "mean_churn": round(float(c["churn_score"].mean()), 4),
            "mean_global": mean("score_global"),
            "share_global_low": share(c["score_global"] < GLOBAL_THRESHOLD) if "score_global" in c else None,
            "mean_qos": mean("score_qos"),
            "mean_behaviour": mean("score_behaviour"),
        }
        comp = [k for k in ("n_complaints_tech", "n_complaints_com", "n_complaints_res") if k in c]
        out["complaints_per_1000"] = round(float(1000 * c[comp].sum(axis=1).mean()), 1) if comp else None
        # previous period, for "tendance vs période précédente"
        out["prev"] = {
            "mean_qoe": mean("qoe_score_prev") if q == "qoe_score" else None,
            "share_high_churn": share(c["churn_score_prev"] >= self.high_churn) if "churn_score_prev" in c else None,
            "share_global_low": share(c["score_global_prev"] < GLOBAL_THRESHOLD) if "score_global_prev" in c else None,
        }
        return out

    def kpis(self, product=None, segment=None, gov=None, deleg=None, offer=None, usage=None):
        c = self.cust(product, segment, gov, deleg, offer=offer)
        s = self.sites
        if gov:
            s = s[s["gov_id"] == gov]
        if deleg:
            s = s[s["deleg_id"] == deleg]
        out = self._agg(c, usage)
        out.update({
            "n_contacts_90d": int(c["n_contacts_90d"].sum()) if len(c) else 0,
            "n_sites": int(len(s)),
            "n_sites_degraded": int((s["degradation_rate"] >= DEGRADED).sum()),
            "incidents_30d": int(s["incidents_30d"].sum()),
        })
        return out

    def zones(self, level: str, layer: str, product=None, segment=None, gov=None, offer=None, usage=None):
        """One value per gouvernorat (level=gov) or per délégation of a gouvernorat (level=deleg)."""
        key = "gov_id" if level == "gov" else "deleg_id"
        c = self.cust(product, segment, gov if level == "deleg" else None, offer=offer)
        s = self.sites if level == "gov" else self.sites[self.sites["gov_id"] == gov]
        rows = []
        for zid, grp in c.groupby(key):
            a = self._agg(grp, usage)
            ss = s[s[key] == zid]
            a.update({
                "site_qos": round(float(ss["score_qos"].mean()), 1) if "score_qos" in ss and len(ss) else None,
                "share_5g": round(float(ss["technologies"].str.contains("5G").mean()), 3) if len(ss) else None,
                "id": zid,
                "name": (self.gov_names if level == "gov" else self.del_names).get(zid, zid),
                "n_sites": int(len(ss)),
                "incidents_per_site": round(float(ss["incidents_30d"].mean()), 2) if len(ss) else None,
                "degradation": round(float(ss["degradation_rate"].mean()), 3) if len(ss) else None,
            })
            a["value"] = self._layer_value(a, layer)
            rows.append(a)
        return {"layer": layer, "label": LAYERS[layer][0], "unit": LAYERS[layer][1], "zones": rows}

    @staticmethod
    def _layer_value(a: dict, layer: str):
        return {
            "churn": a.get("share_high_churn"),
            "qoe": a.get("mean_qoe"),
            "typology": a.get("tech_per_1000"),
            "incidents": a.get("incidents_per_site"),
            "degradation": a.get("degradation"),
            "global": a.get("share_global_low"),
            "qos": a.get("site_qos"),
            "complaints": a.get("complaints_per_1000"),
            "tech": a.get("share_5g"),
        }[layer]

    def site_list(self, gov=None, deleg=None, layer="churn", product=None, segment=None, offer=None, usage=None):
        s = self.sites
        if gov:
            s = s[s["gov_id"] == gov]
        if deleg:
            s = s[s["deleg_id"] == deleg]
        c = self.cust(product, segment, gov, deleg, offer=offer)
        q = self.qcol(usage) if self.qcol(usage) in c else "qoe_score"
        comp = [k for k in ("n_complaints_tech", "n_complaints_com", "n_complaints_res") if k in c]
        g = c.assign(_comp=c[comp].sum(axis=1) if comp else np.nan).groupby("site")
        agg = pd.DataFrame({
            "n": g.size(),
            "share_high_churn": g["at_risk"].mean(),
            "mean_qoe": g[q].mean(),
            "tech_per_1000": 1000 * g["contacts_tech_90d"].mean(),
            "share_global_low": g["score_global"].apply(lambda x: (x < GLOBAL_THRESHOLD).mean()) if "score_global" in c else np.nan,
            "complaints_per_1000": g["_comp"].mean() * 1000,
        })
        s = s.drop(columns=[c for c in agg.columns if c in s.columns]).join(agg, on="site")
        val = {"churn": s["share_high_churn"], "qoe": s["mean_qoe"], "typology": s["tech_per_1000"],
               "incidents": s["incidents_30d"], "degradation": s["degradation_rate"],
               "global": s["share_global_low"], "qos": s["score_qos"] if "score_qos" in s else np.nan,
               "complaints": s["complaints_per_1000"],
               "tech": s["technologies"].str.contains("5G").astype(float)}[layer]
        out = s[["site", "latitude", "longitude", "gov_id", "deleg_id", "deleg_name", "technologies",
                 "n_customers", "incidents_30d", "degradation_rate", "priority"]].copy()
        out["value"] = val.round(4)
        return out.replace({np.nan: None}).to_dict("records")

    def site_detail(self, site: str):
        s = self.sites[self.sites["site"] == site]
        if s.empty:
            return None
        r = s.iloc[0].replace({np.nan: None}).to_dict()
        c = self.cust(site=site)
        r["stats"] = self._agg(c)
        r["top_typologies"] = self.typologies(c)
        r["at_risk"] = self._customer_rows(c.sort_values("priority", ascending=False).head(10))
        r["rank_in_gov"] = int((self.sites[self.sites["gov_id"] == r["gov_id"]]["priority"] > r["priority"]).sum() + 1)
        r["n_sites_in_gov"] = int((self.sites["gov_id"] == r["gov_id"]).sum())
        r["degraded_kpis"] = json.loads(r["degraded_kpis"]) if isinstance(r.get("degraded_kpis"), str) else []
        r["period"] = c["period"].iat[0] if "period" in c and len(c) else None
        r["sources"] = [SOURCE_BY_TABLE["site_scores"], SOURCE_BY_TABLE["customers"]]
        r.pop("computed_at", None)
        return r

    def zone_detail(self, level: str, zid: str, product=None, segment=None, offer=None, usage=None):
        if level == "gov":
            c, s = self.cust(product, segment, gov=zid, offer=offer), self.sites[self.sites["gov_id"] == zid]
            name = self.gov_names.get(zid, zid)
        else:
            c, s = self.cust(product, segment, deleg=zid, offer=offer), self.sites[self.sites["deleg_id"] == zid]
            name = self.del_names.get(zid, zid)
        if c.empty and s.empty:
            return None
        nat = self._agg(self.cust(product, segment, offer=offer), usage)
        kpis = {}
        if "degraded_kpis" in s:
            for js in s["degraded_kpis"].dropna():
                for k in json.loads(js):
                    kpis[k["label"]] = kpis.get(k["label"], 0) + 1
        return {
            "id": zid, "level": level, "name": name, "stats": self._agg(c, usage), "national": nat,
            "degraded_kpis": [{"label": k, "n_sites": v} for k, v in sorted(kpis.items(), key=lambda x: -x[1])[:4]],
            "recurrence_weeks": int(s["recurrence_weeks"].max()) if "recurrence_weeks" in s and len(s) else None,
            "n_sites_recurrent": int((s["recurrence_weeks"] >= 3).sum()) if "recurrence_weeks" in s else None,
            "period": c["period"].iat[0] if "period" in c and len(c) else None,
            "sources": [SOURCE_BY_TABLE["customers"], SOURCE_BY_TABLE["site_scores"]],
            "n_sites": int(len(s)), "incidents_30d": int(s["incidents_30d"].sum()),
            "degradation": round(float(s["degradation_rate"].mean()), 3) if len(s) else None,
            "top_rca": s["top_rca"].mode().iat[0] if len(s) else None,
            "top_typologies": self.typologies(c),
            "worst_sites": s.sort_values("priority", ascending=False).head(5)[
                ["site", "deleg_name", "n_high_churn", "value_at_stake", "degradation_rate", "incidents_30d", "top_rca",
                 "priority"]
            ].to_dict("records"),
            "at_risk": self._customer_rows(c.sort_values("priority", ascending=False).head(10)),
        }

    @staticmethod
    def _customer_rows(c: pd.DataFrame):
        cols = ["msisdn", "product", "offer_name", "type_offre", "segment", "gouvernorat", "site", "entity_name",
                "churn_score", "qoe_score", "value_pct", "value_at_risk", "next_typology", "next_typology_label",
                "priority", "action"]
        return c[cols].replace({np.nan: None}).to_dict("records")

    def customers_page(self, product=None, segment=None, gov=None, deleg=None, site=None,
                       sort="priority", page=1, size=25, offer=None):
        c = self.cust(product, segment, gov, deleg, site, offer=offer)
        if sort not in c.columns:
            sort = "priority"
        asc = sort in ("qoe_score",)
        c = c.sort_values(sort, ascending=asc)
        size = max(1, min(size, 50))
        start = (max(page, 1) - 1) * size
        return {"total": int(len(c)), "page": page, "size": size,
                "rows": self._customer_rows(c.iloc[start:start + size])}

    def customer(self, msisdn: str):
        c = self.customers[self.customers["msisdn"] == msisdn]
        if c.empty:
            return None
        r = c.iloc[0].replace({np.nan: None}).to_dict()
        r["churn_top_reasons"] = json.loads(r["churn_top_reasons"]) if r.get("churn_top_reasons") else []
        r["next_typology_top3"] = json.loads(r["next_typology_top3"]) if r.get("next_typology_top3") else []
        comps = self.components[self.components["msisdn"] == msisdn].sort_values("loss", ascending=False)
        r["qoe_components"] = comps.drop(columns=["msisdn", "computed_at"], errors="ignore").replace({np.nan: None}).to_dict("records")
        site = self.sites[self.sites["site"] == r["site"]]
        r["site_info"] = site.iloc[0][["site", "latitude", "longitude", "deleg_name", "gov_name", "technologies",
                                       "degradation_rate", "incidents_30d", "incident_minutes_30d", "top_rca"]].replace({np.nan: None}).to_dict() if len(site) else None
        r["grade"] = grade(r.get("qoe_score"))
        r["churn_rank_top_pct"] = round(100 * (1 - float(r["churn_rank"])), 1)
        r.pop("computed_at", None)
        return r

    def action_customers(self, gov=None, product=None, segment=None, n=200, pdv=None, sort="priority"):
        """Who to call first. sort=priority (the Actions page rule) or value_at_risk (sales: value first)."""
        if sort not in ("priority", "value_at_risk"):
            sort = "priority"
        c = self.cust(product, segment, gov, pdv=pdv).sort_values(sort, ascending=False).head(n)
        rows = self._customer_rows(c)
        for i, r in enumerate(rows, 1):
            r["rank"] = i
        return {"rule": PRIORITY_RULE if sort == "priority" else VALUE_RULE, "sort": sort,
                "high_churn_threshold": round(self.high_churn, 4), "rows": rows,
                "expected_churners": round(float(c["churn_score"].sum()), 1)}

    def pdv_summary(self, pdv: str):
        """One point of sale (PDV_…): its customers, how many are at risk, why they will call."""
        c = self.cust(pdv=pdv)
        if c.empty:
            return None
        return {
            "pdv": pdv,
            "type": c["entity_type_name"].mode().iat[0] if c["entity_type_name"].notna().any() else None,
            "main_gouvernorat": c["gouvernorat"].mode().iat[0],
            "stats": self._agg(c),
            "value_at_risk_total": round(float(c["value_at_risk"].sum()), 2),
            "share_mobile": round(float((c["product"] == "mobile").mean()), 3),
            # expected mix if they call (mean T2 family probability), not the share of argmaxes
            "families": {f: round(float(c[f"p_{f.lower()}"].mean()), 3) for f in FAMILIES
                         if c[f"p_{f.lower()}"].notna().any()},
            "national": self._agg(self.customers),
        }

    # ---------- sales advice (rules in SALES_RULES)
    def _common_offer(self, product, type_offre):
        o = self.customers.loc[(self.customers["product"] == product) & (self.customers["type_offre"] == type_offre),
                               "offer_name"]
        return o.mode().iat[0] if len(o) else None

    def _next_offer(self, product, type_offre, current):
        """The offer just above `current` in the same product and type, ranked by its customers' median value."""
        c = self.customers
        g = c[(c["product"] == product) & (c["type_offre"] == type_offre)].groupby("offer_name")["value_pct"].median()
        if current not in g.index:
            return None
        above = g[g > g[current]].sort_values()
        return above.index[0] if len(above) else None

    def sales_advice(self, msisdn: str):
        c = self.customer(msisdn)
        if not c:
            return None

        def num(x):
            return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)

        fam = (c.get("next_typology") or "")[:3]
        q = num(c.get("qoe_score"))
        value = num(c.get("value_pct"))
        data_use = num(c.get("data_use_pct"))
        trend = num(c.get("recharge_trend_3m"))
        prod, typ, offer = c.get("product"), c.get("type_offre"), c.get("offer_name")
        sos = c.get("sos_dependent")
        sos = sos is not None and not pd.isna(sos) and bool(sos)
        site = c.get("site_info") or {}
        bad_net = q is not None and q < LOW_QOE
        missing = [k for k, v in {"type_offre": typ, "data_use_pct": data_use, "entity_name": c.get("entity_name")}.items()
                   if v is None]

        if fam == "RET" and bad_net:
            approach = "A1"
        elif fam == "RES":
            approach = "A2"
        elif fam == "REC":
            approach = "A3"
        elif bad_net:
            approach = "A4"
        else:
            approach = "A0"

        offers = []
        if approach != "A1":
            if prod == "mobile" and typ == "PREPAYE" and ((value or 0) >= 0.6 or sos):
                offers.append({"rule": "O1", "offer": self._common_offer("mobile", "HYBRIDE"),
                               "why": f"prépayé, valeur top {round(100 * (1 - (value or 0)))} %"
                                      + (", dépend du crédit SOS" if sos else "")})
            if prod == "mobile" and data_use is not None and data_use >= 0.8 and value is not None and value < 0.5:
                nxt = self._next_offer(prod, typ, offer)
                if nxt:
                    offers.append({"rule": "O2", "offer": nxt,
                                   "why": f"usage data top {round(100 * (1 - data_use))} %, valeur top {round(100 * (1 - value))} %"})
            if prod == "maxbox" and data_use is not None and data_use >= 0.8:
                nxt = self._next_offer(prod, typ, offer)
                if nxt:
                    offers.append({"rule": "O3", "offer": nxt, "why": f"usage data top {round(100 * (1 - data_use))} %"})
            if c.get("segment") == "Fidèle haute valeur" and not offers:   # one offer at a time
                offers.append({"rule": "O4", "offer": self._next_offer(prod, typ, offer) or "programme fidélité",
                               "why": "client fidèle à forte valeur"})
            if c.get("segment") == "New":
                offers.append({"rule": "O5", "offer": "bonus data d'accueil", "why": f"client depuis {c.get('life_time')} mois"})
        if trend is not None and trend <= -0.3:
            offers.append({"rule": "O6", "offer": "bonus sur la prochaine recharge",
                           "why": f"recharges {round(100 * trend)} % sur 3 mois"})

        points = [f"Motif probable du prochain contact : {c.get('next_typology')} · {c.get('next_typology_label')} "
                  f"({round(100 * (num(c.get('next_typology_proba')) or 0))} %)."]
        if bad_net and site:
            points.append(f"Son site {site.get('site')} est dégradé {round(100 * (site.get('degradation_rate') or 0))} % "
                          f"des heures chargées (cause : {site.get('top_rca')}) : dire que l'équipe réseau est informée, "
                          "sans promettre de date.")
        if trend is not None and trend <= -0.3:
            points.append(f"Ses recharges ont baissé de {round(-100 * trend)} % sur 3 mois.")
        if (c.get("life_time") or 0) >= 24:
            points.append(f"Client depuis {c.get('life_time')} mois : le remercier de sa fidélité.")

        return {
            "msisdn": c["msisdn"], "product": prod, "offer_name": offer, "type_offre": typ,
            "segment": c.get("segment"), "entity_name": c.get("entity_name"),
            "churn_score": c.get("churn_score"), "churn_rank_top_pct": c.get("churn_rank_top_pct"),
            "value_rank_top_pct": None if value is None else round(100 * (1 - value), 1),
            "next_typology": c.get("next_typology"), "next_typology_label": c.get("next_typology_label"),
            "qoe_score": q, "grade": c.get("grade"),
            "approach": {"rule": approach, "text": SALES_RULES[approach]},
            "offers": offers,
            "talking_points": points,
            "do_not": ["Ne jamais citer au client son score de churn, sa QoE ou une donnée interne.",
                       "Ne pas annoncer de montant en dinars (montants masqués) ni d'offre hors catalogue."],
            "rules": {k: SALES_RULES[k] for k in [approach] + [o["rule"] for o in offers]},
            "missing_data": missing,
        }

    def action_sites(self, gov=None, n=100):
        s = self.sites if not gov else self.sites[self.sites["gov_id"] == gov]
        s = s.sort_values("priority", ascending=False).head(n)
        cols = ["site", "gov_name", "deleg_name", "n_customers", "n_high_churn", "value_at_stake", "score_qos",
                "severity", "recurrence_weeks", "degradation_rate", "incidents_30d", "incident_minutes_30d", "top_rca",
                "top_typology", "priority"]
        rows = s.reindex(columns=cols).replace({np.nan: None}).to_dict("records")
        for i, r in enumerate(rows, 1):
            r["rank"] = i
            r["action"] = {"congestion": "Ajout de capacité / nouvelle porteuse",
                           "couverture": "Optimisation tilt / nouveau site",
                           "interférence": "Audit fréquences / interférences",
                           "transmission": "Fiabiliser le lien de transmission",
                           "alimentation": "Batteries / groupe électrogène",
                           "matériel radio": "Remplacement matériel radio"}.get(r["top_rca"], "Audit radio")
        return {"rule": SITE_RULE, "rows": rows}

    def action_segments(self, product=None, gov=None):
        c = self.cust(product, None, gov)
        out = []
        for seg, g in c.groupby("segment"):
            a = self._agg(g)
            typ = self.typologies(g, 1)
            out.append({"segment": seg, **a,
                        "top_typology": typ[0]["code"] if typ else None,
                        "mean_value_pct": round(float(g["value_pct"].mean()), 3),
                        "campaign": CAMPAIGN_BY_SEGMENT.get(seg, "—")})
        out.sort(key=lambda r: -r["value_at_risk"])
        return {"rule": "Segments triés par valeur en jeu (Σ probabilité nette × rang de valeur) ; churners attendus = Σ "
                        "probabilités de churn. " + SEGMENT_RULE, "rows": out}

    def search(self, q: str, limit=8):
        q0 = q.strip()
        nq = norm(q0)
        res = []
        if not nq:
            return res
        for gid, name in self.gov_names.items():
            if nq in norm(name):
                res.append({"type": "gouvernorat", "id": gid, "label": name})
        for did, name in self.del_names.items():
            if nq in norm(name):
                gid = self.sites.loc[self.sites["deleg_id"] == did, "gov_id"].iat[0]
                res.append({"type": "delegation", "id": did, "gov": gid, "label": f"{name} ({self.gov_names[gid]})"})
        up = q0.upper()
        for s in self.sites.loc[self.sites["site"].str.upper().str.startswith(up), ["site", "gov_id", "deleg_id"]].head(limit).itertuples():
            res.append({"type": "site", "id": s.site, "gov": s.gov_id, "deleg": s.deleg_id, "label": s.site})
        if up.startswith("MSI"):
            for m in self.customers.loc[self.customers["msisdn"].str.startswith(up), "msisdn"].head(limit):
                res.append({"type": "client", "id": m, "label": m})
        return res[:limit]

    def find_govs(self, text: str) -> list[str]:
        """All gouvernorats named in a text, in reading order."""
        t = norm(text)
        hits = []
        for gid, name in self.gov_names.items():
            n = norm(name).replace("le ", "").replace("la ", "")
            i = t.find(n) if n else -1
            if i >= 0:
                hits.append((i, gid))
        return [g for _, g in sorted(hits)]

    def find_gov(self, text: str):
        t = norm(text)
        best = None
        for gid, name in self.gov_names.items():
            n = norm(name).replace("le ", "").replace("la ", "")
            if n and n in t:
                if best is None or len(n) > len(best[1]):
                    best = (gid, n)
        return best[0] if best else None


def grade(q):
    if q is None or (isinstance(q, float) and np.isnan(q)):
        return "Non évalué"
    return ("Très bonne" if q >= 90 else "Satisfaisante" if q >= 80 else "Dégradée" if q >= 65
            else "Fortement dégradée" if q >= 50 else "Critique")


@lru_cache(maxsize=1)
def get_store() -> Store:
    # lru_cache keeps only a successful load: while data is missing, every request looks again, so the outputs are
    # picked up as soon as they are copied, without restarting the API
    return Store()
