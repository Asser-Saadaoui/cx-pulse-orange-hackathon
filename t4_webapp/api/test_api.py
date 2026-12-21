"""API smoke tests on the mock outputs: python -m pytest api -q (run api/mock_outputs.py first)."""
import os

os.environ.setdefault("CX_AGENT_MODE", "offline")

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

c = TestClient(app)


def test_health_and_meta():
    h = c.get("/health").json()
    assert h["ok"] and h["customers"] > 0 and h["sites"] > 0
    m = c.get("/meta").json()
    assert len(m["layers"]) == 9 and len(m["gouvernorats"]) == 24


def test_zones_all_layers():
    for layer in ["churn", "qoe", "typology", "incidents", "degradation"]:
        z = c.get("/zones", params={"layer": layer}).json()
        assert len(z["zones"]) == 24
        assert all(x["value"] is None or x["value"] >= 0 for x in z["zones"])
    d = c.get("/zones", params={"level": "deleg", "gov": "TN-42"}).json()
    assert d["zones"] and all(x["id"].startswith("delegation-") for x in d["zones"])
    assert c.get("/zones", params={"level": "deleg"}).status_code == 400


def test_site_customer_flow():
    sites = c.get("/sites", params={"gov": "TN-42"}).json()
    assert sites and all(s["gov_id"] == "TN-42" for s in sites)
    d = c.get(f"/site/{sites[0]['site']}").json()
    assert "stats" in d and "at_risk" in d
    page = c.get("/customers", params={"gov": "TN-42", "size": 50}).json()
    assert page["total"] > 0 and len(page["rows"]) <= 50
    m = page["rows"][0]["msisdn"]
    cu = c.get(f"/customer/{m}").json()
    assert cu["msisdn"] == m and cu["qoe_components"] and cu["next_typology_top3"]
    w = sum(x["weight"] for x in cu["qoe_components"])
    assert abs(w - 1) < 0.01
    assert c.get("/customer/MSI_NOPE").status_code == 404


def test_actions_and_search():
    a = c.get("/actions/customers", params={"n": 20}).json()
    pr = [r["priority"] for r in a["rows"]]
    assert pr == sorted(pr, reverse=True) and "Priorité" in a["rule"]
    s = c.get("/actions/sites").json()
    assert s["rows"][0]["rank"] == 1
    assert c.get("/actions/segments").json()["rows"]
    res = c.get("/search", params={"q": "kass"}).json()
    assert any(r["type"] == "gouvernorat" and r["id"] == "TN-42" for r in res)
    assert c.get("/export/download").status_code == 403


def test_agent_offline():
    for q, expect in [("Pourquoi Kasserine est rouge ?", "open_zone"),
                      ("Quels sites réparer en premier à Gafsa ?", "open_site"),
                      ("Qui appeler en premier ?", "open_actions"),
                      ("Quels segments cibler ?", "open_actions")]:
        r = c.post("/agent/chat", json={"messages": [{"role": "user", "content": q}]}).json()
        assert r["text"] and r["sources"], q
        assert r["actions"][0]["type"] == expect, q
    r = c.post("/agent/chat", json={"messages": [{"role": "user", "content": "bonjour"}]}).json()
    assert "Kasserine" in r["text"]


def test_agent_bedrock_errors_are_not_hidden(monkeypatch, caplog):
    """T4 requires Bedrock: in bedrock mode a failure must show as an error, never as an offline answer.
    The advisor reads a plain sentence; the technical detail goes to the server log."""
    import agent

    def boom(self, messages):
        raise RuntimeError("AccessDenied")

    monkeypatch.setattr(agent.Agent, "_bedrock", boom)
    q = {"messages": [{"role": "user", "content": "Qui appeler en premier ?"}]}
    monkeypatch.setenv("CX_AGENT_MODE", "bedrock")
    with caplog.at_level("WARNING", logger="cx.agent"):
        r = c.post("/agent/chat", json=q).json()
    assert r["mode"] == "bedrock (erreur)" and not r["actions"]
    assert "AccessDenied" not in r["text"] and "pas disponible" in r["text"]   # no code shown to sales staff
    assert "AccessDenied" in caplog.text                                         # but kept for the team
    monkeypatch.delenv("CX_AGENT_MODE")
    assert c.post("/agent/chat", json=q).json()["mode"] == "bedrock (erreur)"   # default is bedrock
    monkeypatch.setenv("CX_AGENT_MODE", "auto")
    assert c.post("/agent/chat", json=q).json()["mode"] == "offline (Bedrock indisponible)"


# ---------------------------------------------------------------- sales (commercial teams)
import re  # noqa: E402
import shutil  # noqa: E402

import pandas as pd  # noqa: E402

from agent import Agent  # noqa: E402
from store import LOW_QOE, OPTIONAL_CUSTOMER_COLS, Store, get_store  # noqa: E402


def ask(q):
    return c.post("/agent/chat", json={"messages": [{"role": "user", "content": q}]}).json()


def test_sales_advice_rules():
    s = get_store()
    cu = s.customers
    # technical reason + bad QoE (< 65, the cahier action threshold): fix first, never sell (A1)
    for lo, hi in [(0, 50), (50, LOW_QOE)]:
        m = cu[(cu["family"] == "RET") & cu["qoe_score"].between(lo, hi, inclusive="left")]["msisdn"].iat[0]
        a = s.sales_advice(m)
        assert a["approach"]["rule"] == "A1"
        assert not [o for o in a["offers"] if o["rule"] in ("O1", "O2", "O3", "O4", "O5")]
    # high-value prepaid, no blocking signal: hybrid offer from the catalogue (O1)
    m = cu[(cu["family"] != "RET") & (cu["type_offre"] == "PREPAYE") & (cu["value_pct"] >= 0.6)
           & (cu["qoe_score"] >= LOW_QOE)]["msisdn"].iat[0]
    a = s.sales_advice(m)
    o1 = [o for o in a["offers"] if o["rule"] == "O1"]
    hybrids = set(cu.loc[cu["type_offre"] == "HYBRIDE", "offer_name"])
    assert o1 and o1[0]["offer"] in hybrids
    assert set(a["rules"]) == {a["approach"]["rule"], *[o["rule"] for o in a["offers"]]}
    assert s.sales_advice("MSI_NOPE") is None


def test_value_at_risk_and_point_of_sale():
    s = get_store()
    r = s.action_customers(n=50, sort="value_at_risk")
    v = [x["value_at_risk"] for x in r["rows"]]
    assert v == sorted(v, reverse=True) and "Valeur en jeu" in r["rule"]
    pdv = s.customers["entity_name"].iat[0]
    rows = s.action_customers(pdv=pdv, n=500)["rows"]
    assert rows and all(x["entity_name"] == pdv for x in rows)
    d = s.pdv_summary(pdv)
    assert d["stats"]["n_customers"] == len(s.cust(pdv=pdv)) and s.pdv_summary("PDV_NOPE") is None


def test_agent_sales_offline():
    s = get_store()
    cu = s.customers
    m = cu[(cu["family"] == "RET") & (cu["qoe_score"] < 50)]["msisdn"].iat[0]
    r = ask(f"Quelle offre proposer à {m} ?")
    assert "A1" in r["text"] and "site_scores" in r["sources"] and r["actions"][0]["type"] == "open_customer"
    pdv = cu["entity_name"].iat[0]
    r = ask(f"Qui appeler en premier pour {pdv} par valeur ?")
    assert pdv in r["text"] and "Valeur en jeu" in r["text"]
    assert "Je ne trouve pas" in ask("Quelle offre proposer à MSI_NOPE ?")["text"]


def test_tables_without_sales_columns(tmp_path):
    """Older customers.parquet (no PDV, offer type, usage, formula inputs): the app, the advice and the formulas
    still work, each through its fallback."""
    src = get_store().path
    for f in src.iterdir():
        shutil.copy(f, tmp_path / f.name)
    cu = pd.read_parquet(tmp_path / "customers.parquet")
    cu.drop(columns=[k for k in OPTIONAL_CUSTOMER_COLS if k in cu.columns]).to_parquet(tmp_path / "customers.parquet")
    s = Store(tmp_path)
    m = s.customers["msisdn"].iat[0]
    a = s.sales_advice(m)
    assert {"type_offre", "data_use_pct", "entity_name"} <= set(a["missing_data"])
    assert s.action_customers(n=5, sort="value_at_risk")["rows"]
    assert s.customers["segment"].notna().all() and s.kpis()["tech_per_1000"] is not None   # T2 top 3 fallback
    assert s.customers["p_ret"].notna().all()
    import cahier
    assert cahier.calibration(s)["available"] is False


def test_cahier_views(tmp_path, monkeypatch):
    """Output 3 (degraded zones, plan, simulation), 4 (forecast), 6 (CX KPIs), M5, activation, M1."""
    d = c.get("/degraded", params={"granularity": "week"}).json()
    assert d["plan"] and d["regions"] and len(d["regions"]) == 7
    scores = [r["plan_score"] for r in d["plan"]]
    assert scores == sorted(scores, reverse=True)
    sim = c.post("/simulate", json={"sites": [d["plan"][0]["site"]]}).json()
    assert sim["qoe_after"] >= sim["qoe_before"] and sim["churners_after"] <= sim["churners_before"]
    f = c.get("/forecast", params={"gov": "TN-42"}).json()
    kinds = {p["kind"] for p in f["series"]}
    assert kinds == {"observé", "prévu"} and any(e.get("in_history") for e in f["events"])
    assert all(p["lower"] <= p["degradation"] <= p["upper"] for p in f["series"] if p["kind"] == "prévu")
    k = c.get("/cx-kpis").json()
    assert {m["metric"] for m in k["metrics"]} == {"complaint_rate", "repeat_rate", "churn_rate"}
    cp = c.get("/complaints").json()
    assert [x["family"] for x in cp["families"]] == ["technique", "commerciale", "résiliation"]
    a = c.get("/activation").json()
    assert a["n_new"] > 0 and a["n_abnormal"] <= a["n_new"]
    assert c.get("/quality").json()["sources"]
    for layer in ["global", "qos", "complaints", "tech"]:
        assert len(c.get("/zones", params={"layer": layer}).json()["zones"]) == 24
    z = c.get("/zone/gov/TN-42", params={"usage": "video"}).json()
    assert "prev" in z["stats"] and z["degraded_kpis"]


def test_user_actions():
    a = c.post("/user-actions", json={"kind": "site", "target": "Z42_0032", "title": "Audit interférence"}).json()
    assert a["status"] == "à faire"
    assert c.post(f"/user-actions/{a['id']}", json={"status": "fait"}).json()["status"] == "fait"


def test_agent_compare_simulate_create(monkeypatch):
    monkeypatch.setenv("CX_AGENT_MODE", "offline")
    for q, expect in [("Compare Kasserine et Sfax", "open_compare"),
                      ("Simule la réparation des sites à Gafsa", "open_page"),
                      ("Créer une action sur Z42_0001", "create_action")]:
        r = c.post("/agent/chat", json={"messages": [{"role": "user", "content": q}]}).json()
        assert r["actions"] and r["actions"][0]["type"] == expect, (q, r)
    r = c.post("/agent/chat", json={"messages": [{"role": "user", "content": "Compare Kasserine et Sfax"}]}).json()
    assert r["actions"][0]["id"] == "TN-42,TN-61"


# ---------------------------------------------------------------- formulas (Obsidian: "CX Pulse - Formulas")
import json  # noqa: E402

import numpy as np  # noqa: E402

import cahier  # noqa: E402
import effects  # noqa: E402
from store import AT_RISK_TOP, assign_segments, qoe_gravity  # noqa: E402


def test_at_risk_is_the_top_share():
    """F2: "at risk" = top 5 % of the probabilities, whatever the scale of the scores."""
    s = get_store()
    c = s.customers
    assert abs(c["at_risk"].mean() - AT_RISK_TOP) < 0.005
    assert c.loc[c["at_risk"], "churn_score"].min() >= c.loc[~c["at_risk"], "churn_score"].max()
    r = c_api("/rules")
    assert r["thresholds"]["at_risk_top"] == AT_RISK_TOP and r["thresholds"]["high_churn"] == round(s.high_churn, 4)


def c_api(path, **params):
    return c.get(path, params=params).json()


def test_call_first_formula(tmp_path):
    """F4: priority = p × (1 − return rate) × value rank × (1 + G). A high-risk customer with good QoE is called
    before a low-risk one with bad QoE (the old rule, rank × (1 − QoE/100), did the opposite)."""
    s = get_store()
    c = s.customers
    rr = c["product"].map(s.return_rate).fillna(0)
    assert np.allclose(c["churn_net"], c["churn_score"] * (1 - rr), atol=1e-4)
    assert np.allclose(c["priority"], c["churn_net"] * c["value_pct"] * (1 + c["qoe_gravity"]), atol=2e-4)
    assert list(qoe_gravity([30, 49.9, 50, 64.9, 65, 90, None])) == [1, 1, 0.5, 0.5, 0, 0, 0]
    # two customers, same product and same value: A risky with good QoE, B low risk with bad QoE
    for f in s.path.iterdir():
        if f.is_file():
            shutil.copy(f, tmp_path / f.name)
    cu = pd.read_parquet(tmp_path / "customers.parquet")
    a, b = cu.index[cu["product"] == "mobile"][:2]
    cu.loc[[a, b], "value_pct"] = 0.8
    cu.loc[a, ["churn_score", "qoe_score"]] = [0.50, 92.0]
    cu.loc[b, ["churn_score", "qoe_score"]] = [0.03, 30.0]
    cu.to_parquet(tmp_path / "customers.parquet")
    t = Store(tmp_path).customers
    assert t.at[a, "priority"] > t.at[b, "priority"]
    old = t["churn_score"].rank(pct=True) * (1 - t["qoe_score"].fillna(70) / 100) * (0.5 + 0.5 * t["value_pct"])
    assert old[a] < old[b]


def test_value_rank_within_product():
    """F3: value is a rank inside each product (Maxbox revenue is 0 in the BSS, amounts are masked)."""
    c = get_store().customers
    for _, v in c.groupby("product")["value_pct"]:
        assert v.min() < 0.05 and v.max() > 0.95 and abs(v.median() - 0.5) < 0.05


def test_segments_from_observed_states_only():
    """F5: segments never read the churn score, so "risk per segment" is a result; the order is respected."""
    c = get_store().customers
    shuffled = c.assign(churn_score=c["churn_score"].sample(frac=1, random_state=3).to_numpy())
    assert (assign_segments(c) == assign_segments(shuffled)).all()
    seg = c["segment"]
    assert (c.loc[seg == "New", "life_time"] <= 3).all()
    assert (c.loc[seg == "Fragile", "qoe_score"] < LOW_QOE).all()
    dec = c[seg == "En décrochage"]
    assert not (dec["qoe_score"] < LOW_QOE).any() and (dec["life_time"] > 3).all()
    hv = c[seg == "Fidèle haute valeur"]
    assert (hv["value_pct"] >= 0.75).all() and (hv["life_time"] >= 24).all()
    assert set(seg) <= {"New", "Irrité", "Fragile", "En décrochage", "Fidèle haute valeur", "Stable"}


def test_typologies_sum_probabilities_not_argmax():
    """F6: three customers who each lean RET632 at 40 %: the argmax says 100 % RET632, the expected mix is 40/35/25."""
    top3 = json.dumps([{"code": "RET632", "label": "Echec", "proba": 0.40}, {"code": "RET634", "label": "Lenteur", "proba": 0.35},
                       {"code": "REC541", "label": "Solde", "proba": 0.25}])
    df = pd.DataFrame({"next_typology_top3": [top3] * 3, "next_typology": ["RET632"] * 3})
    st = Store.__new__(Store)
    st.typo_long = Store._typology_long(df)
    mix = {x["code"]: x["share"] for x in st.typologies(df)}
    assert df["next_typology"].value_counts(normalize=True)["RET632"] == 1.0
    assert mix == {"RET632": 0.4, "RET634": 0.35, "REC541": 0.25}
    # map layer: technical contacts per 1 000 customers
    s = get_store()
    z = next(x for x in s.zones("gov", "typology")["zones"] if x["id"] == "TN-42")
    k = s.cust(gov="TN-42")
    assert abs(z["value"] - 1000 * k["contacts_tech_90d"].mean()) < 0.1


def test_site_priority_one_ranking():
    """F7: site priority = value at stake (QoE < 65) × (1 − QoS/100) × (1 + recurrence / 4); the network plan uses it."""
    s = get_store()
    st, c = s.sites, s.customers
    assert np.allclose(st["priority"], st["value_at_stake"] * st["severity"] * (1 + st["recurrence_weeks"].fillna(0) / 4), atol=1e-3)
    site = st.sort_values("priority").iloc[-1]["site"]
    bad = c[(c["site"] == site) & (c["qoe_score"] < LOW_QOE)]
    assert abs(st.set_index("site").at[site, "value_at_stake"] - bad["value_at_risk"].sum()) < 1e-3
    plan = [p["site"] for p in cahier.degraded_zones(s)["plan"]]
    acts = [r["site"] for r in s.action_sites(n=500)["rows"] if r["site"] in set(plan)]
    assert plan == acts[: len(plan)]


def test_matched_effect_removes_confounding():
    """F8: degraded sites sit where churn is high anyway; matching on the stratum recovers the true risk ratio."""
    rng = np.random.default_rng(0)
    n = 200_000
    prepaid = rng.random(n) < 0.5
    degraded = rng.random(n) < np.where(prepaid, 0.6, 0.2)            # confounding: prepaid more often degraded
    p = np.where(prepaid, 0.06, 0.02) * np.where(degraded, 1.5, 1.0)   # true effect: × 1.5 in each stratum
    df = pd.DataFrame({"product": "mobile", "offer_name": np.where(prepaid, "Prépayé", "Postpayé"), "life_time": 30,
                       "traffic": rng.random(n), "site_degraded": degraded.astype(int),
                       "churn_next": (rng.random(n) < p).astype(int)})
    r = effects.matched_effect(effects.add_bands(df))
    assert r["naive_rr"] > 1.9                      # the naive comparison more than doubles the risk
    assert r["rr_low"] < 1.5 < r["rr_high"] and abs(r["rr"] - 1.5) < 0.1


def test_simulation_needs_history(tmp_path):
    """F8: without churn_effect.json the simulation gives no churn figure instead of an invented one."""
    s = get_store()
    site = cahier.degraded_zones(s)["plan"][0]["site"]
    sim = cahier.simulate(s, [site])
    assert sim["churners_avoided_low"] <= sim["churners_avoided"] <= sim["churners_avoided_high"]
    for f in s.path.iterdir():
        if f.is_file() and f.name != "churn_effect.json":
            shutil.copy(f, tmp_path / f.name)
    sim = cahier.simulate(Store(tmp_path), [site])
    assert sim["churners_avoided"] is None and "non estimé" in sim["method"] and sim["qoe_after"] >= sim["qoe_before"]


def test_calibration_view():
    """F2: predicted vs observed churn per decile for customers whose October is known."""
    k = c_api("/calibration")
    assert k["available"] and len(k["deciles"]) == 10 and k["warning"] is None
    assert 0 < k["at_risk"]["precision"] <= 1 and k["at_risk"]["lift"] > 1


def test_period_changes_network_figures_only():
    """Jour / Semaine / Mois: degraded hours follow the period; customer scores are monthly and do not move."""
    month, day = c.get("/kpis").json(), c.get("/kpis", params={"period": "day"}).json()
    assert month["share_high_churn"] == day["share_high_churn"] and month["mean_qoe"] == day["mean_qoe"]
    s = c.get("/sites", params={"gov": "TN-42"}).json()
    sd = {x["site"]: x for x in c.get("/sites", params={"gov": "TN-42", "period": "day"}).json()}
    raw = get_store().sites.set_index("site")
    for x in s[:10]:
        want = raw.loc[x["site"], "degradation_day"]
        if want == want:  # not NaN
            assert abs(sd[x["site"]]["degradation_rate"] - want) < 1e-9
    assert c.get("/kpis", params={"period": "year"}).status_code == 422


def test_agent_stream_steps_and_text(monkeypatch):
    """/agent/stream: live steps in plain words, answer pieces without the model's <thinking>, then the full reply."""
    import json as _json
    import agent

    def ev_text(i, t):
        return {"contentBlockDelta": {"contentBlockIndex": i, "delta": {"text": t}}}

    turns = [
        [ev_text(0, "<thinking>je dois regarder"), ev_text(0, " Kasserine</thinking>"),
         {"contentBlockStart": {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t1", "name": "zone_summary"}}}},
         {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"gouvernorat": '}}}},
         {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '"Kasserine"}'}}}},
         {"messageStop": {"stopReason": "tool_use"}}],
        [ev_text(0, "Kasserine a "), ev_text(0, "25 % de clients à risque."), {"messageStop": {"stopReason": "end_turn"}}],
    ]

    class FakeClient:
        def converse_stream(self, **kw):
            return {"stream": iter(turns.pop(0))}

    import boto3
    monkeypatch.setattr(boto3, "client", lambda *a, **k: FakeClient())
    monkeypatch.setenv("CX_AGENT_MODE", "bedrock")
    r = c.post("/agent/stream", json={"messages": [{"role": "user", "content": "Pourquoi Kasserine est rouge ?"}]})
    events = [_json.loads(x) for x in r.text.strip().splitlines()]
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "done" and "step" in kinds and "text" in kinds
    assert any(e["type"] == "step" and "Kasserine" in e["label"] for e in events)
    streamed = "".join(e["delta"] for e in events if e["type"] == "text")
    assert "thinking" not in streamed and streamed.endswith("25 % de clients à risque.")
    done = events[-1]
    assert done["mode"] == "bedrock" and done["text"] == "Kasserine a 25 % de clients à risque."
    assert done["steps"] and "Kasserine" in done["steps"][0]


def test_stream_refused_falls_back_to_converse(monkeypatch):
    """A role without InvokeModelWithResponseStream still gets answers (no streaming)."""
    import boto3

    class Fake:
        def converse_stream(self, **kw):
            raise Exception("AccessDeniedException: not authorized to perform bedrock:InvokeModelWithResponseStream")

        def converse(self, **kw):
            return {"output": {"message": {"role": "assistant", "content": [{"text": "Réponse sans streaming."}]}},
                    "stopReason": "end_turn"}

    monkeypatch.setenv("CX_AGENT_MODE", "bedrock")
    monkeypatch.setattr(boto3, "client", lambda *a, **k: Fake())
    r = Agent(get_store()).chat([{"role": "user", "content": "Bonjour"}])
    assert "sans streaming" in r["text"] and r["mode"] == "bedrock"


def test_data_not_loaded(tmp_path, monkeypatch):
    """Before the model outputs are copied: 503 data_not_loaded everywhere, a plain message from the agent,
    and the data is picked up as soon as it appears (no restart)."""
    import json as _json
    import main
    import store as st
    from fastapi.testclient import TestClient

    monkeypatch.setenv("CX_DATA_DIR", str(tmp_path))
    st.get_store.cache_clear()
    try:
        cl = TestClient(main.app)
        for path in ["/health", "/meta", "/kpis", "/zones?level=gov&layer=churn"]:
            r = cl.get(path)
            assert r.status_code == 503 and r.json()["detail"] == "data_not_loaded", path
        r = cl.post("/agent/stream", json={"messages": [{"role": "user", "content": "Bonjour"}]})
        done = [_json.loads(x) for x in r.text.splitlines() if x.strip()][-1]
        assert done["text"].startswith("Données pas encore chargées")
        # outputs arrive: the next request loads them
        monkeypatch.setenv("CX_DATA_DIR", str(st.ROOT / "data"))
        assert cl.get("/health").status_code == 200
    finally:
        st.get_store.cache_clear()
