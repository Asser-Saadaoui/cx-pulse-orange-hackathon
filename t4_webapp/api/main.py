"""CX Pulse API (FastAPI). Run: uvicorn main:app --app-dir api --host 127.0.0.1 --port 8000

Next.js proxies /api/* to this server, so paths here have no /api prefix.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from agent import Agent, friendly_error
import cahier
from store import LAYERS, DataNotLoaded, get_store

log = logging.getLogger("cx.api")

app = FastAPI(title="CX Pulse API", version="0.1.0")


@app.exception_handler(DataNotLoaded)
def data_not_loaded(_req, e: DataNotLoaded):
    """No model outputs yet: one clear 503 for every page (the web app shows "Données pas encore chargées")."""
    log.warning("data not loaded: %s", e)
    return JSONResponse(status_code=503, content={"detail": "data_not_loaded"})
Layer = Literal["churn", "qoe", "typology", "incidents", "degradation", "global", "qos", "complaints", "tech"]
Period = Literal["day", "week", "month"]
Usage = Literal["voix", "data", "video"]


@app.get("/health")
def health():
    s = get_store()
    return {"ok": True, "mock": s.mock, "customers": len(s.customers), "sites": len(s.sites), "updated": s.updated,
            "data_dir": str(s.path), "agent_mode": os.environ.get("CX_AGENT_MODE", "bedrock")}


@app.get("/meta")
def meta():
    s = get_store()
    return {"layers": [{"id": k, "label": v[0], "unit": v[1]} for k, v in LAYERS.items()],
            "segments": sorted(s.customers["segment"].dropna().unique().tolist()),
            "gouvernorats": [{"id": k, "name": v} for k, v in sorted(s.gov_names.items())],
            "offers": sorted(s.customers["offer_name"].dropna().unique().tolist()),
            "mock": s.mock, "updated": s.updated,
            "allow_download": os.environ.get("CX_ALLOW_DOWNLOAD") == "1"}


@app.get("/kpis")
def kpis(product: str | None = None, segment: str | None = None, gov: str | None = None, deleg: str | None = None,
         offer: str | None = None, usage: Usage | None = None, period: Period | None = None):
    return get_store().at(period).kpis(product, segment, gov, deleg, offer, usage)


@app.get("/zones")
def zones(level: Literal["gov", "deleg"] = "gov", layer: Layer = "churn", product: str | None = None,
          segment: str | None = None, gov: str | None = None, offer: str | None = None, usage: Usage | None = None,
          period: Period | None = None):
    if level == "deleg" and not gov:
        raise HTTPException(400, "gov is required for level=deleg")
    return get_store().at(period).zones(level, layer, product, segment, gov, offer, usage)


@app.get("/zone/{level}/{zid}")
def zone(level: Literal["gov", "deleg"], zid: str, product: str | None = None, segment: str | None = None,
         offer: str | None = None, usage: Usage | None = None, period: Period | None = None):
    z = get_store().at(period).zone_detail(level, zid, product, segment, offer, usage)
    if not z:
        raise HTTPException(404, "zone not found")
    return z


@app.get("/sites")
def sites(gov: str | None = None, deleg: str | None = None, layer: Layer = "churn", product: str | None = None,
          segment: str | None = None, offer: str | None = None, usage: Usage | None = None,
          period: Period | None = None):
    return get_store().at(period).site_list(gov, deleg, layer, product, segment, offer, usage)


@app.get("/site/{site}")
def site(site: str, period: Period | None = None):
    d = get_store().at(period).site_detail(site)
    if not d:
        raise HTTPException(404, "site not found")
    return d


@app.get("/customers")
def customers(product: str | None = None, segment: str | None = None, gov: str | None = None, deleg: str | None = None,
              site: str | None = None, sort: str = "priority", page: int = 1, size: int = Query(25, le=50),
              offer: str | None = None):
    return get_store().customers_page(product, segment, gov, deleg, site, sort, page, size, offer)


@app.get("/customer/{msisdn}")
def customer(msisdn: str):
    c = get_store().customer(msisdn)
    if not c:
        raise HTTPException(404, "customer not found")
    return c


@app.get("/advice/{msisdn}")
def advice(msisdn: str):
    """Sales approach (A0–A4) and offers (O1–O6) for one customer: the same rules the agent uses."""
    a = get_store().sales_advice(msisdn)
    if not a:
        raise HTTPException(404, "customer not found")
    return a


@app.get("/actions/customers")
def act_customers(gov: str | None = None, product: str | None = None, segment: str | None = None,
                  n: int = Query(200, le=500)):
    return get_store().action_customers(gov, product, segment, n)


@app.get("/actions/sites")
def act_sites(gov: str | None = None, n: int = Query(100, le=500), period: Period | None = None):
    return get_store().at(period).action_sites(gov, n)


@app.get("/actions/segments")
def act_segments(product: str | None = None, gov: str | None = None):
    return get_store().action_segments(product, gov)


@app.get("/models")
def models():
    return get_store().metrics


@app.get("/qoe-formula")
def qoe_formula():
    return get_store().formula


@app.get("/rules")
def rules():
    """Every app formula with today's thresholds (Méthode page, agent)."""
    return get_store().rules()


@app.get("/calibration")
def calibration():
    """T1 predicted vs observed churn for customers whose October is known."""
    return cahier.calibration(get_store())


@app.get("/search")
def search(q: str = ""):
    return get_store().search(q)


class ExportReq(BaseModel):
    kind: Literal["customers", "sites"] = "customers"
    gov: str | None = None
    product: str | None = None
    segment: str | None = None
    n: int = 500


@app.post("/export")
def export(req: ExportReq):
    """Writes the CSV on the server (data stays on EC2) and returns its path + a small preview."""
    s = get_store()
    rows = (s.action_customers(req.gov, req.product, req.segment, req.n)["rows"] if req.kind == "customers"
            else s.action_sites(req.gov, req.n)["rows"])
    out_dir = Path(s.path).parent / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{req.kind}_{req.gov or 'TN'}_{datetime.now():%Y%m%d-%H%M%S}.csv"
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / name).write_text(buf.getvalue(), encoding="utf-8")
    return {"path": str(out_dir / name), "rows": len(rows)}


@app.get("/export/download")
def export_download(kind: Literal["customers", "sites"] = "customers", gov: str | None = None, n: int = 200):
    """Only enabled when CX_ALLOW_DOWNLOAD=1 (ask the organisers before using it with real data)."""
    if os.environ.get("CX_ALLOW_DOWNLOAD") != "1":
        raise HTTPException(403, "download disabled: exports stay on the server")
    s = get_store()
    rows = s.action_customers(gov, None, None, n)["rows"] if kind == "customers" else s.action_sites(gov, n)["rows"]
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={kind}.csv"})


class ChatMsg(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatReq(BaseModel):
    messages: list[ChatMsg]


@app.post("/agent/chat")
def agent_chat(req: ChatReq):
    return Agent(get_store()).chat([m.model_dump() for m in req.messages][-12:])


@app.post("/agent/stream")
def agent_stream(req: ChatReq):
    """Same answer as /agent/chat, sent as it is produced: one JSON object per line.
    {"type":"step","label"} while the agent checks data, {"type":"text","delta"} as the answer is written,
    {"type":"reset"} to drop thinking-aloud text, then {"type":"done", ...the /agent/chat reply...}."""
    q: queue.Queue = queue.Queue()
    msgs = [m.model_dump() for m in req.messages][-12:]

    def work():
        try:
            q.put({"type": "done", **Agent(get_store(), emit=q.put).chat(msgs)})
        except Exception as e:  # noqa: BLE001
            log.exception("agent stream failed")
            q.put({"type": "done", "text": friendly_error(e), "sources": [], "actions": [], "steps": [],
                   "mode": "erreur"})

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while True:
            ev = q.get()
            yield json.dumps(ev, ensure_ascii=False, default=str) + "\n"
            if ev.get("type") == "done":
                return

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- cahier des charges views (api/cahier.py)
@app.get("/degraded")
def degraded(granularity: Literal["day", "week", "month"] = "month", gov: str | None = None):
    return cahier.degraded_zones(get_store(), granularity, gov)


class SimReq(BaseModel):
    sites: list[str]


@app.post("/simulate")
def simulate(req: SimReq):
    return cahier.simulate(get_store(), req.sites[:200])


@app.get("/forecast")
def forecast(gov: str | None = None, site: str | None = None):
    return cahier.forecast(get_store(), gov, site)


@app.get("/cx-kpis")
def cx_kpis(gov: str | None = None, product: str | None = None):
    return cahier.cx_kpis(get_store(), gov, product)


@app.get("/complaints")
def complaints(gov: str | None = None, product: str | None = None):
    return cahier.complaints(get_store(), gov, product)


@app.get("/activation")
def activation(gov: str | None = None, product: str | None = None):
    return cahier.activation(get_store(), gov, product)


@app.get("/quality")
def quality():
    return cahier.quality(get_store())


@app.get("/events")
def events():
    return cahier.events(get_store())


class ActionReq(BaseModel):
    kind: str = "site"
    target: str
    target_label: str | None = None
    title: str
    owner: str | None = None
    note: str | None = None
    due: str | None = None


@app.get("/user-actions")
def user_actions():
    return cahier.list_actions(get_store())


@app.post("/user-actions")
def create_user_action(req: ActionReq):
    return cahier.create_action(get_store(), req.model_dump())


class StatusReq(BaseModel):
    status: Literal["à faire", "en cours", "fait"]


@app.post("/user-actions/{action_id}")
def update_user_action(action_id: str, req: StatusReq):
    a = cahier.update_action(get_store(), action_id, req.status)
    if not a:
        raise HTTPException(404, "action not found")
    return a


