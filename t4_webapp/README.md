<p align="center"><img src="docs/assets/map-national.png" alt="CX Pulse: churn risk per governorate on a map of Tunisia" width="760"></p>

<p align="center"><b>Orange AI Hackathon · TSYP 2026</b> · Challenge <b>CX Pulse</b> · Task <b>T4 · Web app</b></p>

A boutique adviser in Kasserine sees that a prepaid customer's top-ups have dropped by 40 %. They call to offer a bigger plan. They don't know the customer's data has been slow for three weeks because the local site is congested at busy hours. The customer hears "pay more for a network that doesn't work" and leaves.

CX Pulse is built for Orange's **sales teams** (boutiques, franchises, field sales). It tells them who to call, why that customer will call, and what to offer, or not offer.

**Know why before you sell.** The app combines the team's three results: October churn risk (T1), the likely reason for the next contact (T2) and an explainable QoE score (T3). They decide the approach. A technical reason plus bad QoE means fix first and sell nothing. A commercial reason means settle the request, then make an offer. No blocking signal means the adviser can sell. An agent on Amazon Bedrock turns this into talking points, a call script or an SMS, using only computed numbers.

```mermaid
flowchart LR
  T1[T1 churn risk] --> W{Who to call<br/>value at risk}
  W --> R{Why they will call<br/>T2 reason + T3 QoE}
  R -->|technical + QoE under 50| F[Fix first: sell nothing,<br/>bonus data, flag the site]
  R -->|commercial / cancellation| G[Settle or retain,<br/>then offer]
  R -->|no blocking signal| S[Offer from the catalogue<br/>rules O1–O6]
  F & G & S --> A[Agent: talking points<br/>with the numbers]
```

> [!IMPORTANT]
> The screenshots and the default data are **simulated** (`api/mock_outputs.py`). The real competition data stays on the team's EC2 workspace (NDA). Only pseudonymised tokens (`MSI_…`, `Zxx_####`, `PDV_…`) are ever shown.

**How to use it:** the user guide [`docs/USAGE.md`](docs/USAGE.md) explains each page, the agent prompts and five typical sessions per role (sales, customer care, network, marketing).

## What it does
It covers the four views asked for by T4, from a sales team's point of view. It does not train models: it reads the output tables written by the T1/T2/T3 code.

| | Feature | Example |
|---|---|---|
| **F1** | Map: gouvernorat → délégation → site → customers | Kasserine is dark red: 25.1 % of customers at risk vs 5.0 % nationally |
| **F2** | 5 map layers | churn risk (T1), contact typologies (T2), QoE (T3), incidents, busy-hour degradation |
| **F3** | Customer view | `MSI_…`: churn 15 % (top 1 %), next contact `RET634 · Lenteur`, QoE 8/100 pulled down by latency and stalls |
| **F4** | Actions with their rule | who to call first, which sites to fix first, which segment to target |
| **F5** | Agent CX (Amazon Bedrock, required for T4) | "Pourquoi Kasserine est rouge ?" → numbers + sources, and the map zooms to Kasserine by itself; creating an action still waits for **Confirmer** |
| **F6** | Method page | T1 PR-AUC, T2 weighted F1, T3 Pearson/Spearman, the QoE formula with each weight and why |
| **F7** | Sales advice per customer | `MSI_…` (Maxbox, next contact `RET634 · Lenteur` 57 %, QoE < 65) → rule **A1**: sell nothing, bonus data, site `Z42_0037` flagged (41 % of busy hours degraded) |
| **F8** | Call list per point of sale | "Qui appeler en premier pour PDV_… par valeur ?" → 5 customers ranked by value at risk, with the reason each will call |
| **F10** | Sales card on every customer | approach badge (A1 "Ne rien vendre"), offers with reason, what to say and what not to say |
| **F11** | Global score and cahier map | global /100 = 0.4 behaviour + 0.2 QoS + 0.4 QoE; map layer "share under 65" with the cahier legend; 9 layers in all |
| **F12** | Degraded zones and curative plan (M9) | day / week / month, monthly summary per region, plan ranked by the same site priority as Actions, repair simulation: fixing 5 sites → QoE 34 → 47, ≈3.4 departures avoided (95 % CI 2.7–4.0, matched history)d |
| **F13** | Forecasts and events (M7, M8) | weekly degradation with an interval and Ramadan / World Cup / summer bands, before/during/after table; complaint, repeat and churn rates predicted vs observed |
| **F14** | Complaints and activation (M5, objective 1) | per 1 000 customers by family, multi-complainants and unresolved; new customers with abnormal starts and their reason |
| **F16** | Filters on every table (ReUI) | column → values in one step: « Segment est l'un de Fragile » → 242 of 500 rows; numbers by condition or range, counts per value |
| **F15** | Compare, actions | two zones or two months side by side; "Créer une action" with status follow-up |

<table>
<tr>
<td width="50%"><img src="docs/assets/actions.png" alt="Ranked list of customers to call first, with the rule used"><br><sub><b>Actions</b>: who to call first, with the rule shown</sub></td>
<td width="50%"><img src="docs/assets/network.png" alt="Degraded sites per region and the repair plan"><br><sub><b>Réseau</b>: degraded zones and which sites to repair first</sub></td>
</tr>
</table>

## How it works
<p align="center"><img src="docs/assets/map-kasserine.png" alt="Kasserine: délégations and sites coloured by churn risk, side sheet with the numbers" width="760"></p>

- **API** (`api/`, Python, FastAPI + pandas): loads the output tables once, then answers the app and the agent. Every number on screen comes from `api/store.py`.
- **Web** (`web/`, Next.js 16 + React 19 + TypeScript): shadcn/ui layout, ReUI data grids, MapLibre map, Recharts, assistant-ui chat. `/api/*` is proxied to the API, so only port 3000 is exposed.
- **Agent** (`api/agent.py`): the organisers require an AI agent on Amazon Bedrock for T4. It runs **Nova Lite** (`amazon.nova-lite-v1:0`, eu-north-1) through the Converse API, with 13 tools over the same functions as the app, so every number comes from `store.py`. The sales tools are `suggest_offer` (approach + offers, rules A0–A4 and O1–O6 in `store.SALES_RULES`), `top_customers` (filter by point of sale `PDV_…`, sort by priority or value at risk) and `point_of_sale_summary`. Nova writes the sentences, and the tools give every number. The default `CX_AGENT_MODE` is `bedrock`: if Bedrock fails, the chat shows the error and never answers without the LLM. `offline` (rules, no LLM) is only for laptop dev and tests. `auto` tries Bedrock, then falls back, and marks the reply `offline`.
- **Boundaries** (`geo/`): Map Tunisia (ODbL) GeoJSON. `geo/assign_sites.py` places each site in its délégation from its coordinates.

| Rule | Formula (shown in the app, Méthode › Règles de l'application) |
|---|---|
| Customer at risk | the top 5 % of churn probabilities (≈ 2 × the 2.6 % base rate; the profit-optimal share sits near the base rate, Verbeke 2012) |
| Net risk | `p × (1 − return rate of the product)`: churn is reversible, about half of mobile churners are active again next month |
| Value | value rank **within the product** (Maxbox revenue is 0 in the BSS: offer tier, then tenure). Only ranks are shown |
| Call first | `net p × value rank × (1 + G)`, G = 1 if QoE < 50, 0.5 if 50–65, 0 otherwise or unmeasured (retention profit ∝ p × γ × CLV, Neslin 2006 / Verbeke 2012) |
| Fix first (Actions and Réseau) | `Σ net p × value over the site's customers with QoE < 65 × (1 − QoS/100) × (1 + recurrence weeks / 4)` |
| Segments | from observed states, first match: New (≤ 3 months) · Irrité (contact ≤ 60 d, multi-complainant, unresolved) · Fragile (QoE < 65) · En décrochage (top-ups or Maxbox data −30 % over 3 months) · Fidèle haute valeur (top 25 % value of its product, ≥ 24 months) · Stable. Never the churn score; segments are sorted by value at risk |
| Contact reasons | technical contacts per 1,000 customers (observed family when known, T2 probability otherwise); a zone's reasons = sum of T2 probabilities, not a count of argmaxes |
| Repair simulation | QoE gets back its network losses; churn falls by the **matched historical** risk ratio of degraded vs comparable healthy sites (`api/effects.py`), with its 95 % interval; no churn figure without that history |
| Value at risk (sales) | `net p × value rank` |
| Sales approach | **A1** technical reason + QoE < 65 → fix first, sell nothing · **A2** cancellation → retention team · **A3** commercial (balance, bill) → settle, gesture, then offer · **A4** QoE < 65 → reassure first · **A0** sell |
| Offers | **O1** prepaid, value top 40 % or SOS-dependent → most common hybrid · **O2** data use top 20 %, value below median → next offer up · **O3** Maxbox, data use top 20 % → next speed up · **O4** loyal high value (no other offer) → loyalty · **O5** New → welcome bonus · **O6** top-ups −30 % over 3 months → top-up bonus |
| Messages | drafts to validate before sending. Never shown to the customer: churn score, QoE, value rank, amounts in dinars |
| QoE grade | ≥ 90 very good · 80 satisfying · 65 degraded · 50 strongly degraded · < 50 critical; no data = "n.é." |

### Data contract
The API reads `$CX_DATA_DIR/outputs/`:

| File | Written by | Content |
|---|---|---|
| `customers.parquet` | T1 + T2 + T3 code | one row per active customer: product, offer, site, segment, value, `churn_score` + reasons, `next_typology` + top 3, `qoe_score` |
| ↳ sales columns (optional) | BSS, latest month | `type_offre`; `entity_name` (`PDV_…`) and `entity_type_name`; `data_use_pct` (percentile of `total_forfait + total_option` within the product); `sos_dependent` (`montant_achat_sos_*` > 0 in 2 of the last 3 months); `recharge_trend_3m` (`total_recharge` change over 3 months). If one is missing, the rules that need it are skipped and the advice lists it under `missing_data` |
| `qoe_components.parquet` | T3 code | per customer and parameter: raw value, sub-score, weight, contribution |
| `site_scores.parquet` | EDA code + `geo/assign_sites.py` | per site: coordinates, gouvernorat, délégation, degradation, incidents, RCA |
| `model_metrics.json`, `qoe_formula.json` | T1/T2/T3 code | metrics and formula shown on the Method page |
| ↳ extra columns (optional) | T3 + EDA code | customers: `score_behaviour`, `score_qos`, `score_global`, `qoe_voice/web/video`, `period` + `*_prev` (October), `n_complaints_tech/com/res`, `multi_complainant`, `unresolved`, `activation_month`, `first_month_data_pct`, `first_complaint_days`, `abnormal_start`. Sites: `score_qos`, `degradation_day/week/month`, `degradation_rate_prev`, `recurrence_weeks`, `degraded_kpis` (JSON) |
| ↳ formula columns (optional) | T1, T2, BSS code | `churn_observed` (October label of train customers, scores out-of-fold: calibration view), `p_ret/p_rec/p_res` (T2 probability summed per family), `contacts_tech_90d` (observed family, T2 probability if untyped), `last_contact_days`, `usage_trend_3m` (Maxbox data trend). Missing → the fallback in `store.py` |
| `model_metrics.json` › `T1_churn.return_rate` | EDA code | per product, share of month-m churners active again in m+1 (net risk). Missing → gross risk |
| `churn_effect.json` | `python api/effects.py history.parquet` | matched risk ratio, degraded vs comparable healthy sites, next-month churn, Feb–Oct. Missing → the simulation shows no churn figure |
| `site_weekly.parquet` | M7 code | site × week: observed degradation, then forecast with `lower` / `upper` and `events` |
| `cx_kpi_forecast.parquet` | M8 code | gouvernorat × product × metric (`complaint_rate`, `repeat_rate`, `churn_rate`) × month: predicted, observed, interval |
| `events.json`, `quality_report.json` | EDA code | event calendar (Ramadan, matches…) and M1 report (rows, missing, duplicates, join rate per source) |

A missing optional column or table hides the matching view or rule instead of failing. Created actions are written to `$CX_DATA_DIR/state/`.

`api/mock_outputs.py` writes the same files with random values, to build and demo without the real data.

## Run it
Needs Python 3.12, Node.js 22+ (26 on the workspace), npm. Run the commands from this folder (`t4_webapp/`); on EC2 it is deployed as `~/cx-pulse`.

**On the EC2 workspace** (code in `/home/ubuntu/cx-pulse`, data in `/home/ubuntu/cx-data`):
```bash
cd ~/cx-pulse
~/.venvs/odc-hackathon/bin/python -m pip install -r api/requirements.txt
export CX_DATA_DIR=/home/ubuntu/cx-data              # outputs/ inside it
~/.venvs/odc-hackathon/bin/python api/mock_outputs.py   # only until the real tables exist
~/.venvs/odc-hackathon/bin/python api/check_bedrock.py   # agent answers through Bedrock → "OK"
~/.venvs/odc-hackathon/bin/uvicorn main:app --app-dir api --host 127.0.0.1 --port 8000   # API :8000
cd web && npm ci && npm run build && npx next start -H 127.0.0.1 -p 3000                 # app :3000
```
Then, on your laptop: `ssh -N -L 3000:localhost:3000 odc-hackathon` and open http://localhost:3000.
To keep both running after logout, use the units in `deploy/` (instructions at the top of each file).

**On a laptop, with simulated data only:**
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r api/requirements.txt -r api/requirements-dev.txt
.venv/bin/python api/mock_outputs.py
CX_AGENT_MODE=offline .venv/bin/uvicorn main:app --app-dir api --port 8000
cd web && npm install && npm run dev                 # http://localhost:3000
```

| Variable | Default | Use |
|---|---|---|
| `CX_DATA_DIR` | `./data` | folder holding `outputs/` |
| `CX_AGENT_MODE` | `bedrock` | `bedrock` (EC2, required for T4), `offline` (laptop, no LLM) or `auto` |
| `CX_BEDROCK_MODEL` | `amazon.nova-lite-v1:0` | Bedrock model id (eu-north-1) |
| `CX_API_URL` | `http://127.0.0.1:8000` | where Next.js proxies `/api/*` |
| `CX_ALLOW_DOWNLOAD` | unset | `1` enables CSV download to the browser; otherwise exports stay on the server |

**Try it:** press the chat button and click "Qui appeler en premier, par valeur en jeu ?". Copy the first `MSI_…` token and ask "Quelle offre proposer à MSI_… ?". The customer view opens by itself. On the map, click **Kasserine** to see why so many customers there get rule A1 (fix first). On EC2 the reply ends with `mode bedrock`.

<p align="center"><img src="docs/assets/customer.png" alt="Customer view: churn risk and reasons, next contact typology, QoE and the parameters that drive it" width="760"></p>

## Tests and evaluation
The API tests read the simulated tables, so run `api/mock_outputs.py` first.

```bash
.venv/bin/python -m pytest api -q        # 24 API tests: one per app formula (at risk, call first, value rank, segments, contact reasons, site priority, matched effect, simulation without history, calibration), plus zones, drill-down, customer view, actions, search, agent intents, Bedrock errors shown, sales rules, old tables, cahier views (degraded zones, simulation, forecasts, KPIs, complaints, activation, quality), actions and views, agent compare / simulate / create action
cd web && npx tsc --noEmit && npm run lint && npm run build
```
- `api/check_bedrock.py` (on EC2): one plain Nova Lite call, then one agent question that must come back in mode `bedrock` with sources.
- Formula tests: the call-first test builds two customers (p 50 %, QoE 92 against p 3 %, QoE 30, same value) and checks the new rule calls the first one first while the old rule called the second. The matched-effect test builds a confounded set (true risk ratio 1.5, naive more than 1.9) and checks the matched estimate finds 1.5. Segments do not change when the churn scores are shuffled.
- Sales tests: a technical reason with QoE < 65 never gets an offer (A1). A high-value prepaid customer gets a hybrid offer that exists in the catalogue (O1). Value-at-risk lists are sorted. The point-of-sale filter keeps only that `PDV_…`. Tables without the sales columns still load.
- Checked on 14/12 after the formula change: 24/24 API tests, type-check, lint (0 errors) and build pass; a puppeteer run over Méthode, Actions (calls, sites, segments), Réseau (with a simulation) and the Kasserine map found no page errors.
- Checked on 13/12 with the simulated data: 13/13 API tests pass, type-check and build pass. A scripted browser run (puppeteer) found no page errors. It covered the sales card, the agent answer → automatic map zoom (and no replay when the panel reopens), creating an action from the agent, filters kept across links, the Actions tab in the URL, every new page (Réseau, Suivi client, Comparer, Méthode quality report), and search by gouvernorat and by `MSI_` token.
- Model metrics (T1 PR-AUC, T2 weighted F1, T3 correlations) come from the team's T1–T3 code and are shown on the Method page.

## Repository
| Folder | What it is |
|---|---|
| `api/` | FastAPI server, data access (`store.py`), cahier views (`cahier.py`), agent (`agent.py`), mock data (`mock_outputs.py`, `mock_extra.py`), tests |
| `web/` | Next.js app: pages in `app/` (carte, client, actions, reseau, suivi, comparer, methode), map in `components/map/`, agent side panel in `components/agent/` |
| `geo/` | Tunisia boundaries (ODbL), site → délégation script, SVG generator |
| `deploy/` | systemd user units for the API and the web app |
| `docs/USAGE.md` | user guide: pages, rules, agent prompts, typical sessions |
| `docs/assets/` | screenshots (simulated data) |

## Our contribution
**Built by us:** the API, the agent and its tools, the prioritisation and sales rules, the mock data generator, the web app (pages, map, panels, agent wiring), the site → délégation assignment and the deployment files.

**Reused:** UI components copied from shadcn/ui, ReUI and assistant-ui; the libraries and boundaries below.

## Disclosures
| Type | Name | Link | How we use it |
|---|---|---|---|
| Model | Amazon Nova Lite (AWS Bedrock) | https://aws.amazon.com/bedrock/ | agent answers and tool calls |
| Dataset | Orange Tunisie competition data (NDA) | organisers | read on EC2 only, never in this repo |
| Dataset | Map Tunisia boundaries (ODbL 1.0) | https://www.data4tunisia.org/datasets/decoupage-administratif-de-la-tunisie-gouvernorats-delegations-et-imadas-map-tunisia | gouvernorat and délégation shapes |
| Tiles | OpenStreetMap (ODbL) | https://www.openstreetmap.org/copyright | map background |
| Library | shadcn/ui (MIT), ReUI (MIT), assistant-ui (MIT) | https://ui.shadcn.com · https://reui.io · https://www.assistant-ui.com | UI components |
| Library | Next.js, React, MapLibre GL (BSD-3), react-map-gl, TanStack Query/Table, Recharts | npm | web app |
| Library | FastAPI, pandas, NumPy, PyArrow, boto3 | PyPI | API and Bedrock client |

## Team
**CX Pulse**: Houssein (web app and deployment) · _teammate_ (EDA, T3) · _teammate_ (T1, T2)
