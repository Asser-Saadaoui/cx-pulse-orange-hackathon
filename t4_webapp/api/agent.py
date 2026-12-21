"""CX agent for Orange's sales teams: answers in French with numbers computed by store.py, suggests offers
(rules in store.SALES_RULES) and proposes UI actions.

The T4 agent must use Amazon Bedrock (organisers, 13/12/2026), so Bedrock is the default.

Mode (env CX_AGENT_MODE):
  bedrock  Amazon Bedrock Nova Lite (converse + tools), on EC2 via the instance role (default).
           A Bedrock error is shown to the user as an error: no silent fallback.
  offline  deterministic intent matching over the same tools (no LLM): laptop dev and tests only
  auto     bedrock, falling back to offline on any error (the reply is marked "offline")

Every answer returns: text, sources (tables used), actions (UI actions the user must confirm).
"""
from __future__ import annotations

import json
import logging
import os
import re

from store import AT_RISK_TOP, LOW_QOE, Store, norm

log = logging.getLogger("cx.agent")


def friendly_error(e: Exception) -> str:
    """What a sales advisor reads when the model cannot answer: no codes, one next step."""
    if type(e).__name__ == "DataNotLoaded":
        return ("Données pas encore chargées : les résultats des modèles (churn, motifs de contact, QoE) ne sont pas "
                "encore installés sur le serveur. Je pourrai répondre dès qu'ils le seront.")
    msg = f"{type(e).__name__} {e}".lower()
    if any(w in msg for w in ["throttl", "too many", "rate"]):
        return ("L'assistant reçoit beaucoup de demandes en ce moment. Patientez quelques secondes, "
                "puis posez à nouveau votre question.")
    if any(w in msg for w in ["timeout", "timed out", "connect", "endpoint"]):
        return ("L'assistant ne répond pas pour l'instant. Réessayez dans un instant ; en attendant, "
                "les pages Carte et Actions donnent les mêmes chiffres.")
    if any(w in msg for w in ["credential", "token", "expired", "accessdenied", "access denied", "unauthorized"]):
        return ("L'assistant n'est pas disponible pour le moment (accès à renouveler). Prévenez l'équipe technique ; "
                "les pages Carte et Actions restent utilisables.")
    return ("Je n'ai pas pu préparer de réponse cette fois. Reformulez votre question ou réessayez dans un instant ; "
            "les pages Carte et Actions donnent les mêmes chiffres.")


MODEL_ID = os.environ.get("CX_BEDROCK_MODEL", "amazon.nova-lite-v1:0")
REGION = os.environ.get("AWS_REGION", "eu-north-1")

SYSTEM = (
    "Tu es l'Agent CX de l'application CX Pulse (Orange Tunisie, hackathon). Tu aides les équipes commerciales "
    "(boutiques, franchises, vente terrain) à garder leurs clients et à leur proposer la bonne offre. Réponds en français, "
    "sous forme de 3 ou 4 puces courtes (une idée et au plus deux chiffres par puce), sans tableau ni titre ; "
    "l'interface affiche ta réponse dans un panneau étroit. N'utilise QUE les chiffres renvoyés par les outils ; si une "
    "donnée manque, dis-le. Ne cite pas de nom de table : l'interface affiche les sources à part. N'essaie jamais d'identifier une personne : "
    "les clients sont des jetons MSI_…, les points de vente des jetons PDV_… Une association n'est pas une causalité. "
    "Avant de proposer une offre, appelle suggest_offer et suis sa règle d'approche : si le motif probable est technique "
    "et la QoE mauvaise, on ne vend rien, on règle d'abord le problème. Ne cite jamais de montant en dinars "
    "(les montants sont masqués, seuls les rangs comptent). Tu ne rédiges ni SMS ni script d'appel. Pour ouvrir une page ou filtrer la carte, appelle "
    "propose_ui_action : l'application l'exécute aussitôt (ouvrir une fiche, zoomer, comparer) ; seule la création d'une action attend la confirmation de l'utilisateur. "
)


def system_prompt(store: Store) -> str:
    """SYSTEM plus today's thresholds (the "at risk" cut-off is a percentile, so it moves with the scores)."""
    return (SYSTEM + f"Seuils : client à risque = les {round(100 * AT_RISK_TOP)} % de probabilités de churn les plus hautes "
            f"(p ≥ {store.high_churn:.3f}) ; expérience dégradée si QoE < {LOW_QOE}. Priorité d'appel = probabilité nette "
            "× rang de valeur × (1 + G), G = 1 si QoE < 50, 0,5 si 50–65, 0 sinon.")

TOOLS = [
    ("national_kpis", "Chiffres clés nationaux ou d'un gouvernorat (clients, part à risque, QoE moyenne, sites dégradés).",
     {"gouvernorat": {"type": "string", "description": "nom du gouvernorat, optionnel"},
      "product": {"type": "string", "enum": ["all", "mobile", "maxbox"]}}),
    ("zone_summary", "Résumé d'un gouvernorat comparé au national : pourquoi il est rouge, pires sites, motifs de contact.",
     {"gouvernorat": {"type": "string"}}),
    ("site_summary", "Détail d'un site (code Zxx_####) : clients à risque, dégradation, incidents, cause (RCA).",
     {"site": {"type": "string"}}),
    ("customer_view", "Vue d'un client (jeton MSI_…) : offre, rang de valeur, point de vente, risque de churn et raisons, "
                      "prochain motif de contact, QoE et ce qui la tire vers le bas.",
     {"msisdn": {"type": "string"}}),
    ("suggest_offer", "Conseil commercial pour un client (jeton MSI_…) : approche (vendre, fidéliser ou réparer d'abord), "
                      "offres à proposer avec la règle et le chiffre derrière, points à dire, ce qu'il ne faut pas dire.",
     {"msisdn": {"type": "string"}}),
    ("top_customers", "Clients à appeler en premier, optionnellement dans un gouvernorat ou pour un point de vente (PDV_…). "
                      "tri=priorite (règle de la page Actions) ou valeur_en_jeu (probabilité nette × rang de valeur).",
     {"gouvernorat": {"type": "string"}, "point_de_vente": {"type": "string", "description": "jeton PDV_…"},
      "tri": {"type": "string", "enum": ["priorite", "valeur_en_jeu"]}, "n": {"type": "integer"}}),
    ("point_of_sale_summary", "Résumé d'un point de vente (PDV_…) : type, clients, part à risque, valeur en jeu, motifs.",
     {"point_de_vente": {"type": "string"}}),
    ("top_sites", "Sites à réparer en premier (règle de priorité), optionnellement dans un gouvernorat.",
     {"gouvernorat": {"type": "string"}, "n": {"type": "integer"}}),
    ("segments", "Segments à cibler (définis sans le score de churn) : taille, risque, valeur en jeu, QoE, campagne.", {}),
    ("qoe_formula", "La formule du score QoE : composantes, poids et justification.", {}),
    ("compare_zones", "Comparer deux gouvernorats côte à côte (risque, score global, QoE, QoS, réclamations, réseau).",
     {"gouvernorat_a": {"type": "string"}, "gouvernorat_b": {"type": "string"}}),
    ("simulate_repair", "Simuler la réparation des premiers sites du plan curatif (optionnellement dans un gouvernorat) : "
                        "QoE avant/après, clients à risque, départs évités (estimation).",
     {"gouvernorat": {"type": "string"}, "n": {"type": "integer"}}),
    ("propose_ui_action", "Agir dans l'application : la navigation est exécutée directement, la création d'une action attend la confirmation. open_compare : id = 'TN-xx,TN-yy'. "
                          "create_action : id = code site ou gouvernorat, label = intitulé de l'action à créer. "
                          "open_page : id = 'reseau' ou 'suivi'.",
     {"type": {"type": "string", "enum": ["open_customer", "open_site", "open_zone", "open_actions", "set_layer",
                                          "open_compare", "create_action", "open_page"]},
      "id": {"type": "string", "description": "jeton client, code site, gouvernorat, onglet (customers|sites|segments) ou couche (churn|qoe|typology|incidents|degradation)"},
      "label": {"type": "string", "description": "phrase courte affichée sur le bouton"}}),
]

def fr(x, digits=1):
    """French formatting: 1 288 · 14,4."""
    if x is None:
        return "n.é."
    s = f"{x:,.{digits}f}"
    return s.replace(",", "\u202f").replace(".", ",")


def pct(x):
    return "n.é." if x is None else f"{fr(100 * x)} %"


def _where(args: dict) -> str:
    g = args.get("gouvernorat") or args.get("point_de_vente")
    return f" de {g}" if g else ""


# What the agent is doing, in words a sales advisor understands (shown live, then kept under the answer).
STEP_LABELS = {
    "national_kpis": lambda a: f"Chiffres clés{_where(a) or ' nationaux'}",
    "zone_summary": lambda a: f"Résumé{_where(a)} comparé au national",
    "site_summary": lambda a: f"Fiche du site {a.get('site', '')}".strip(),
    "customer_view": lambda a: f"Fiche client {a.get('msisdn', '')}".strip(),
    "suggest_offer": lambda a: f"Règles d'offre pour {a.get('msisdn', 'le client')}",
    "top_customers": lambda a: f"Liste d'appels{_where(a)}",
    "point_of_sale_summary": lambda a: f"Point de vente {a.get('point_de_vente', '')}".strip(),
    "top_sites": lambda a: f"Sites à réparer{_where(a)}",
    "segments": lambda a: "Segments et campagnes",
    "qoe_formula": lambda a: "Formule du score QoE",
    "compare_zones": lambda a: f"Comparaison {a.get('a', '')} / {a.get('b', '')}".strip(" /"),
    "simulate_repair": lambda a: f"Simulation de réparation{_where(a)}",
}


def strip_thinking(text: str) -> str:
    """Nova writes <thinking>…</thinking> notes; an unclosed tag hides everything after it (still streaming)."""
    out = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.S)
    i = out.find("<thinking>")
    out = out if i < 0 else out[:i]
    return out.lstrip()


class Agent:
    def __init__(self, store: Store, emit=None):
        self.s = store
        self.emit = emit or (lambda event: None)   # live events for /agent/stream: steps and text pieces
        self.steps: list[str] = []

    def run_tool(self, name: str, args: dict, actions: list, sources: set):
        if name in STEP_LABELS:
            try:
                label = STEP_LABELS[name](args or {})
            except Exception:  # noqa: BLE001
                label = name
            self.steps.append(label)
            self.emit({"type": "step", "label": label})
        return self._run_tool(name, args, actions, sources)

    # ------------------------------------------------------------------ tools
    def _gov(self, name):
        if not name:
            return None
        if re.fullmatch(r"TN-\d\d", name):
            return name
        return self.s.find_gov(name)

    def _run_tool(self, name: str, args: dict, actions: list, sources: set):
        s = self.s
        if name == "national_kpis":
            gov = self._gov(args.get("gouvernorat"))
            sources.update(["customers", "site_scores"])
            k = s.kpis(product=args.get("product"), gov=gov)
            k["zone"] = s.gov_names.get(gov, "Tunisie") if gov else "Tunisie"
            return k
        if name == "zone_summary":
            gov = self._gov(args.get("gouvernorat"))
            if not gov:
                return {"error": "gouvernorat introuvable"}
            sources.update(["customers", "site_scores"])
            z = s.zone_detail("gov", gov)
            z.pop("at_risk", None)
            return z
        if name == "site_summary":
            d = s.site_detail(str(args.get("site", "")).upper())
            if not d:
                return {"error": "site introuvable"}
            sources.update(["site_scores", "customers"])
            d["at_risk"] = d["at_risk"][:3]
            return d
        if name == "customer_view":
            c = s.customer(str(args.get("msisdn", "")).strip())
            if not c:
                return {"error": "client introuvable"}
            sources.update(["customers", "qoe_components"])
            v = c.get("value_pct")
            return {k: c.get(k) for k in ["msisdn", "product", "offer_name", "type_offre", "segment", "life_time",
                                          "gouvernorat", "site", "entity_name", "entity_type_name", "churn_score",
                                          "churn_rank_top_pct", "churn_top_reasons", "next_typology",
                                          "next_typology_label", "next_typology_proba", "qoe_score", "grade", "action"]} | {
                "value_rank_top_pct": None if v is None else round(100 * (1 - float(v)), 1),
                "qoe_main_losses": [{"label": x["label"], "value": x["raw_value"], "unit": x["unit"],
                                     "points_perdus": x["loss"]} for x in c["qoe_components"][:3]]}
        if name == "top_customers":
            gov = self._gov(args.get("gouvernorat"))
            pdv = (args.get("point_de_vente") or "").strip().upper() or None
            sort = "value_at_risk" if args.get("tri") == "valeur_en_jeu" else "priority"
            sources.add("customers")
            r = s.action_customers(gov=gov, n=int(args.get("n") or 5), pdv=pdv, sort=sort)
            if pdv and not r["rows"]:
                return {"error": f"aucun client pour le point de vente {pdv}"}
            return {"rule": r["rule"], "point_de_vente": pdv,
                    "rows": [{k: x[k] for k in ["rank", "msisdn", "gouvernorat", "offer_name", "churn_score", "qoe_score",
                                                "value_pct", "value_at_risk", "next_typology", "action"]}
                             for x in r["rows"]]}
        if name == "point_of_sale_summary":
            d = s.pdv_summary(str(args.get("point_de_vente", "")).strip().upper())
            if not d:
                return {"error": "point de vente introuvable"}
            sources.add("customers")
            return d
        if name == "suggest_offer":
            d = s.sales_advice(str(args.get("msisdn", "")).strip())
            if not d:
                return {"error": "client introuvable"}
            sources.update(["customers", "site_scores"])
            return d
        if name == "top_sites":
            gov = self._gov(args.get("gouvernorat"))
            sources.add("site_scores")
            r = s.action_sites(gov=gov, n=int(args.get("n") or 5))
            return {"rule": r["rule"], "rows": r["rows"]}
        if name == "segments":
            sources.add("customers")
            return s.action_segments()
        if name == "qoe_formula":
            sources.add("qoe_formula")
            return s.formula
        if name == "compare_zones":
            a, b = self._gov(args.get("gouvernorat_a")), self._gov(args.get("gouvernorat_b"))
            if not a or not b:
                return {"error": "deux gouvernorats sont nécessaires"}
            sources.update(["customers", "site_scores"])
            za, zb = s.zone_detail("gov", a), s.zone_detail("gov", b)
            keep = ["share_high_churn", "share_global_low", "mean_global", "mean_qoe", "mean_qos", "complaints_per_1000"]
            return {"a": {"id": a, "name": za["name"], **{k: za["stats"].get(k) for k in keep}, "degradation": za["degradation"]},
                    "b": {"id": b, "name": zb["name"], **{k: zb["stats"].get(k) for k in keep}, "degradation": zb["degradation"]}}
        if name == "simulate_repair":
            import cahier
            gov = self._gov(args.get("gouvernorat"))
            plan = cahier.degraded_zones(s, "month", gov)["plan"][: int(args.get("n") or 5)]
            sources.add("site_scores")
            out = cahier.simulate(s, [p["site"] for p in plan])
            out["sites_detail"] = [{"site": p["site"], "action": p["action"]} for p in plan]
            return out
        if name == "propose_ui_action":
            a = {"type": args.get("type"), "id": args.get("id"), "label": args.get("label") or "Ouvrir"}
            if a["type"] == "open_zone":
                a["id"] = self._gov(a["id"]) or a["id"]
            actions.append(a)
            return {"ok": True, "note": "proposé à l'utilisateur, en attente de confirmation"}
        return {"error": f"outil inconnu {name}"}

    def _segment(self, text):
        t = norm(text or "")
        segs = sorted(self.s.customers["segment"].dropna().unique(), key=len, reverse=True)
        return next((x for x in segs if norm(x) in t), None)

    # ------------------------------------------------------------------ entry
    def chat(self, messages: list[dict]) -> dict:
        self.steps = []
        out = self._chat(messages)
        out["steps"] = list(self.steps)
        return out

    def _chat(self, messages: list[dict]) -> dict:
        mode = os.environ.get("CX_AGENT_MODE", "bedrock")
        if mode in ("bedrock", "auto"):
            try:
                return self._bedrock(messages)
            except Exception as e:  # noqa: BLE001
                # technical detail for the team, in the server log; a plain sentence for the sales advisor
                log.warning("Bedrock call failed (%s, %s): %r", MODEL_ID, REGION, e)
                if mode == "bedrock":
                    return {"text": friendly_error(e), "sources": [], "actions": [], "mode": "bedrock (erreur)"}
                out = self._offline(messages)
                out["mode"] = "offline (Bedrock indisponible)"
                return out
        return self._offline(messages)

    # ------------------------------------------------------------------ bedrock
    def _bedrock(self, messages):
        import boto3

        client = boto3.client("bedrock-runtime", region_name=REGION)
        tool_config = {"tools": [{"toolSpec": {"name": n, "description": d, "inputSchema": {"json": {
            "type": "object", "properties": p}}}} for n, d, p in TOOLS]}
        conv = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages if m.get("content")]
        actions, sources = [], set()
        for _ in range(6):
            msg = self._turn(client, conv, tool_config)
            conv.append(msg)
            uses = [c["toolUse"] for c in msg["content"] if "toolUse" in c]
            if not uses:
                text = strip_thinking("".join(c.get("text", "") for c in msg["content"])).strip()
                return {"text": text, "sources": sorted(sources), "actions": actions, "mode": "bedrock"}
            self.emit({"type": "reset"})   # text written before a tool call was the model thinking aloud
            results = []
            for u in uses:
                out = self.run_tool(u["name"], u.get("input") or {}, actions, sources)
                results.append({"toolResult": {"toolUseId": u["toolUseId"],
                                               "content": [{"text": json.dumps(out, ensure_ascii=False, default=str)[:6000]}]}})
            conv.append({"role": "user", "content": results})
        return {"text": "Je n'ai pas pu conclure (trop d'étapes).", "sources": sorted(sources), "actions": actions,
                "mode": "bedrock"}

    def _turn(self, client, conv, tool_config) -> dict:
        """One model turn, streamed: text pieces go out as they arrive; returns the full assistant message."""
        kw = dict(modelId=MODEL_ID, system=[{"text": system_prompt(self.s)}], messages=conv, toolConfig=tool_config,
                  inferenceConfig={"maxTokens": 700, "temperature": 0.2})
        if not hasattr(client, "converse_stream") or getattr(self, "_no_stream", False):
            return client.converse(**kw)["output"]["message"]
        try:
            stream = client.converse_stream(**kw)["stream"]
        except Exception as e:  # noqa: BLE001
            # a role may allow Converse but not ConverseStream (InvokeModelWithResponseStream): answer without streaming
            if "AccessDenied" not in repr(e):
                raise
            log.warning("ConverseStream refused (%s); falling back to Converse", e)
            self._no_stream = True
            return client.converse(**kw)["output"]["message"]
        blocks: dict[int, dict] = {}
        sent = ""
        for ev in stream:
            if "contentBlockStart" in ev:
                st = ev["contentBlockStart"]
                tu = st.get("start", {}).get("toolUse")
                if tu:
                    blocks[st["contentBlockIndex"]] = {"toolUse": {"toolUseId": tu["toolUseId"], "name": tu["name"], "input": ""}}
            elif "contentBlockDelta" in ev:
                d = ev["contentBlockDelta"]
                b = blocks.setdefault(d["contentBlockIndex"], {"text": ""})
                if "text" in d["delta"]:
                    b["text"] = b.get("text", "") + d["delta"]["text"]
                    full = strip_thinking("".join(x.get("text", "") for _, x in sorted(blocks.items())))
                    if full.startswith(sent) and len(full) > len(sent):
                        self.emit({"type": "text", "delta": full[len(sent):]})
                        sent = full
                elif "toolUse" in d["delta"]:
                    b["toolUse"]["input"] += d["delta"]["toolUse"].get("input", "")
        content = []
        for _, b in sorted(blocks.items()):
            if "toolUse" in b:
                raw = b["toolUse"]["input"]
                try:
                    b["toolUse"]["input"] = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    b["toolUse"]["input"] = {}
                content.append(b)
            elif b.get("text"):
                content.append({"text": b["text"]})
        return {"role": "assistant", "content": content}

    # ------------------------------------------------------------------ offline
    def _offline(self, messages):
        q = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        t = q.lower()
        actions, sources = [], set()
        gov = self.s.find_gov(q)
        gname = self.s.gov_names.get(gov) if gov else None
        tool = lambda n, a=None: self.run_tool(n, a or {}, actions, sources)  # noqa: E731

        m = re.search(r"MSI_[A-Z0-9]+", q.upper())
        site = re.search(r"Z\d\d_\d{4}", q.upper())
        pdv = re.search(r"PDV_[A-Z0-9]+", q.upper())
        seg = self._segment(q)
        wants_offer = any(w in t for w in ["offre", "proposer", "vendre", "upsell", "conseil"])
        by_value = any(w in t for w in ["valeur", "revenu", "chiffre d'affaires", "rentable"])
        if m and wants_offer:
            a = tool("suggest_offer", {"msisdn": m.group(0)})
            if "error" in a:
                text = f"Je ne trouve pas le client {m.group(0)}."
            else:
                offers = "\n".join(f"- {o['offer']} : {o['why']} (règle {o['rule']})" for o in a["offers"]) or "- aucune offre"
                points = "\n".join(f"- {p}" for p in a["talking_points"])
                miss = f"\n\nDonnées non disponibles : {', '.join(a['missing_data'])}." if a["missing_data"] else ""
                text = (f"**{a['msisdn']}** ({a['offer_name']}, valeur top {fr(a['value_rank_top_pct'])} %, churn "
                        f"{pct(a['churn_score'])}) : approche **{a['approach']['rule']}**, {a['approach']['text']}\n\n"
                        f"Offres :\n{offers}\n\nÀ dire :\n{points}\n\n_{a['do_not'][0]}_{miss}")
                tool("propose_ui_action", {"type": "open_customer", "id": a["msisdn"], "label": f"Ouvrir la fiche {a['msisdn']}"})
        elif m:
            c = tool("customer_view", {"msisdn": m.group(0)})
            if "error" in c:
                text = f"Je ne trouve pas le client {m.group(0)}."
            else:
                reasons = ", ".join(f"{r['feature']} ({r['value']})" for r in c["churn_top_reasons"][:3])
                losses = ", ".join(f"{x['label']} {fr(x['value'])} {x['unit']} (−{fr(x['points_perdus'], 0)} pts)" for x in c["qoe_main_losses"])
                text = (f"**{c['msisdn']}** ({c['product']}, {c['offer_name']}, segment {c['segment']}) : risque de churn "
                        f"**{pct(c['churn_score'])}** (top {fr(c['churn_rank_top_pct'])} %). Principales raisons : {reasons}.\n\n"
                        f"Prochain motif de contact probable : **{c['next_typology']} · {c['next_typology_label']}** "
                        f"({fr(100 * c['next_typology_proba'], 0)} %). QoE **{fr(c['qoe_score'], 0)}/100** ({c['grade']}), "
                        f"tirée vers le bas par : {losses}.\n\nAction proposée : {c['action']}.")
                tool("propose_ui_action", {"type": "open_customer", "id": c["msisdn"], "label": f"Ouvrir la fiche {c['msisdn']}"})
        elif pdv:
            d = tool("point_of_sale_summary", {"point_de_vente": pdv.group(0)})
            if "error" in d:
                text = f"Je ne trouve pas le point de vente {pdv.group(0)}."
            else:
                r = tool("top_customers", {"point_de_vente": d["pdv"], "n": 5,
                                           "tri": "valeur_en_jeu" if by_value else "priorite"})
                st, nat = d["stats"], d["national"]
                lines = [f"{x['rank']}. **{x['msisdn']}** ({x['offer_name']}) : churn {pct(x['churn_score'])}, "
                         f"valeur top {fr(100 * (1 - x['value_pct']))} %, motif probable {x['next_typology']} → {x['action']}"
                         for x in r["rows"]]
                text = (f"Point de vente **{d['pdv']}** ({d['type'] or 'type n.é.'}, {d['main_gouvernorat']}) : "
                        f"{fr(st['n_customers'], 0)} clients, {pct(st['share_high_churn'])} à risque (national "
                        f"{pct(nat['share_high_churn'])}), QoE moyenne {fr(st['mean_qoe'])}/100.\n\nÀ appeler en premier :\n\n"
                        + "\n".join(lines) + f"\n\n_Règle : {r['rule']}_")
                if r["rows"]:
                    tool("propose_ui_action", {"type": "open_customer", "id": r["rows"][0]["msisdn"],
                                               "label": f"Ouvrir la fiche {r['rows'][0]['msisdn']}"})
        elif "compar" in t and len(self.s.find_govs(q)) >= 2:
            a, b = self.s.find_govs(q)[:2]
            r = tool("compare_zones", {"gouvernorat_a": a, "gouvernorat_b": b})
            A, B = r["a"], r["b"]
            text = (f"**{A['name']}** et **{B['name']}**\n\n"
                    f"- À risque de churn : {pct(A['share_high_churn'])} contre {pct(B['share_high_churn'])}.\n"
                    f"- Sous 65 (score global) : {pct(A['share_global_low'])} contre {pct(B['share_global_low'])}.\n"
                    f"- QoE moyenne : {fr(A['mean_qoe'])} contre {fr(B['mean_qoe'])}.\n"
                    f"- Heures chargées dégradées : {pct(A['degradation'])} contre {pct(B['degradation'])}.")
            tool("propose_ui_action", {"type": "open_compare", "id": f"{a},{b}", "label": f"Comparer {A['name']} et {B['name']} côte à côte"})
        elif "simul" in t:
            r = tool("simulate_repair", {"gouvernorat": gov, "n": 5})
            churn = (f"- Environ {fr(r['churners_avoided'])} départ(s) évité(s) (IC 95 % {fr(r['churners_avoided_low'])}–"
                     f"{fr(r['churners_avoided_high'])}), d'après l'historique apparié. Une estimation, pas une certitude."
                     if r.get("churners_avoided") is not None else
                     "- Effet sur le churn non estimé : l'historique apparié n'est pas fourni.")
            text = (f"Si les {len(r.get('sites', []))} premiers sites du plan{' à ' + gname if gname else ''} sont réparés :\n\n"
                    f"- QoE de leurs {r.get('n_customers', 0)} clients : {fr(r.get('qoe_before'))} → {fr(r.get('qoe_after'))}.\n"
                    + (f"- Clients à risque : {r.get('at_risk_before')} → {r.get('at_risk_after')}.\n"
                       if r.get("at_risk_after") is not None else "") + churn)
            tool("propose_ui_action", {"type": "open_page", "id": "reseau", "label": "Ouvrir le plan curatif"})
        elif site and any(w in t for w in ["créer une action", "creer une action", "crée une action", "cree une action", "action sur"]):
            d = tool("site_summary", {"site": site.group(0)})
            if "error" in d:
                text = f"Je ne trouve pas le site {site.group(0)}."
            else:
                title = f"{d['site']} : intervention réseau ({d['top_rca']})"
                text = (f"Je propose de créer l'action « {title} ». Le site a {pct(d['degradation_rate'])} d'heures chargées dégradées "
                        f"et {d['stats']['n_high_churn']} clients à risque. Confirmez pour l'ajouter à Actions › Actions créées.")
                tool("propose_ui_action", {"type": "create_action", "id": d["site"], "label": title})
        elif site:
            d = tool("site_summary", {"site": site.group(0)})
            if "error" in d:
                text = f"Je ne trouve pas le site {site.group(0)}."
            else:
                st = d["stats"]
                text = (f"Site **{d['site']}** ({d['deleg_name']}, {d['gov_name']}) : {st['n_customers']} clients rattachés, "
                        f"{st['n_high_churn']} à risque ({pct(st['share_high_churn'])}), QoE moyenne {fr(st['mean_qoe'])}/100. "
                        f"Heures chargées dégradées : {pct(d['degradation_rate'])}, incidents 30 j : {d['incidents_30d']} "
                        f"({fr(d['incident_minutes_30d'], 0)} min), cause principale : {d['top_rca']}. "
                        f"Rang {d['rank_in_gov']}/{d['n_sites_in_gov']} des sites à traiter dans le gouvernorat.")
                tool("propose_ui_action", {"type": "open_site", "id": d["site"], "label": f"Ouvrir le site {d['site']}"})
        elif any(w in t for w in ["réparer", "reparer", "fixer", "corriger"]) or ("site" in t and "priorit" in t):
            r = tool("top_sites", {"gouvernorat": gov, "n": 3})
            lines = [f"{x['rank']}. **{x['site']}** ({x['deleg_name']}) : {x['n_high_churn']} clients à risque, "
                     f"{pct(x['degradation_rate'])} d'heures dégradées, {x['incidents_30d']} incidents, cause {x['top_rca']} → {x['action']}"
                     for x in r["rows"]]
            text = f"Sites à réparer en premier{' à ' + gname if gname else ''} :\n\n" + "\n".join(lines) + f"\n\n_Règle : {r['rule']}_"
            if r["rows"]:
                tool("propose_ui_action", {"type": "open_site", "id": r["rows"][0]["site"],
                                           "label": f"Ouvrir le site {r['rows'][0]['site']}"})
        elif any(w in t for w in ["appeler", "contacter", "qui traiter", "clients prior", "en premier"]):
            r = tool("top_customers", {"gouvernorat": gov, "n": 5, "tri": "valeur_en_jeu" if by_value else "priorite"})
            lines = [f"{x['rank']}. **{x['msisdn']}** ({x['gouvernorat']}) : churn {pct(x['churn_score'])}, QoE {fr(x['qoe_score'], 0)}, "
                     f"valeur top {fr(100 * (1 - x['value_pct']))} %, motif probable {x['next_typology']} → {x['action']}"
                     for x in r["rows"]]
            text = f"Clients à appeler en premier{' à ' + gname if gname else ''} :\n\n" + "\n".join(lines) + f"\n\n_Règle : {r['rule']}_"
            tool("propose_ui_action", {"type": "open_actions", "id": "customers", "label": "Ouvrir la liste d'appels"})
        elif "segment" in t or "cibler" in t:
            r = tool("segments")
            lines = [f"- **{x['segment']}** : {x['n_customers']} clients, {pct(x['share_high_churn'])} à risque, QoE {fr(x['mean_qoe'])}, "
                     f"≈{fr(x['expected_churners'], 0)} churners attendus → {x['campaign']}" for x in r["rows"][:4]]
            text = "Segments à cibler (par valeur en jeu) :\n\n" + "\n".join(lines)
            tool("propose_ui_action", {"type": "open_actions", "id": "segments", "label": "Ouvrir l'onglet segments"})
        elif "formule" in t or ("qoe" in t and ("calcul" in t or "comment" in t)):
            f = tool("qoe_formula")
            lines = [f"- {c['label']} : poids {fr(100 * c['weight'], 0)} % (bon : {fr(c['good'])} {c['unit']}, mauvais : {fr(c['bad'])} {c['unit']})"
                     for c in f.get("components", [])]
            text = (f.get("description", "") + "\n\n" + "\n".join(lines))
        elif gov:
            z = tool("zone_summary", {"gouvernorat": gov})
            st, nat = z["stats"], z["national"]
            worst = ", ".join(f"{w['site']} ({w['deleg_name']})" for w in z["worst_sites"][:3])
            typ = ", ".join(f"{x['code']} {x['label']} {fr(100 * x['share'], 0)} %" for x in z["top_typologies"][:2])
            text = (f"**{z['name']}**\n\n"
                    f"- **{pct(st['share_high_churn'])}** des clients à risque de churn (national {pct(nat['share_high_churn'])}).\n"
                    f"- QoE moyenne **{fr(st['mean_qoe'])}/100** (national {fr(nat['mean_qoe'])}).\n"
                    f"- Réseau : {pct(z['degradation'])} des heures chargées dégradées, cause dominante **{z['top_rca']}**.\n"
                    f"- S'ils appellent, motif le plus probable : {typ.split(', ')[0] if typ else 'n.é.'}. À réparer d'abord : {worst.split(', ')[0] if worst else 'n.é.'}.")
            tool("propose_ui_action", {"type": "open_zone", "id": gov, "label": f"Zoomer la carte sur {z['name']}"})
        else:
            k = tool("national_kpis")
            text = (f"Sur {fr(k['n_customers'], 0)} clients, environ {fr(k['expected_churners'], 0)} départs sont attendus en octobre ; "
                    f"les {fr(k['n_high_churn'], 0)} plus à risque (top {round(100 * AT_RISK_TOP)} %) sont dans la liste d'appels. "
                    f"QoE moyenne {fr(k['mean_qoe'])}/100 ; {k['n_sites_degraded']} sites sur {k['n_sites']} ont plus de 30 % d'heures chargées dégradées.\n\n"
                    "Essayez : « Qui appeler en premier ? », « Quelle offre proposer à MSI_… ? », "
                    "« Quels segments cibler ? », un point de vente PDV_…, « Pourquoi Kasserine est rouge ? » "
                    "ou un code site Zxx_####.")
        return {"text": text, "sources": sorted(sources), "actions": actions, "mode": "offline"}
