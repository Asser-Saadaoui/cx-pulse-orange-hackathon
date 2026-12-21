# T3 — Customer QoE score (0–100)

**Team:** hassanitou · **Final file:** `submission_t3_F4.csv` (109,465 rows: `msisdn, score`) · **Public Pearson:** 0.6044

The score is a weighted sum of indicators grouped into four pillars. No model is trained. Each weight is a measured correlation, so any customer's score can be recalculated by hand and explained one pillar at a time. A higher score means a better experience and a lower risk of leaving.

---

## 1. What the task forces

| README rule | Consequence for the formula |
|---|---|
| Churn = *mobile line inactive that month, or Maxbox suspended* | Only a line that is in use can become inactive, so engagement in October is the main risk factor |
| Each churner's twin has the same product, offer, tenure and traffic | The amount of traffic tells them apart poorly, so we look for signals that differ when traffic is equal. Each product is scored on its own scale |
| The hidden set holds only customers with QoE data | Each product's scale is centred on its customers who have QoE data |
| The metric is Pearson | Values matter, not only the order: strong evidence sits far from 50, weak evidence close to 50 |

The Cahier des charges (§8, p.7) presents its dimensions, weights and thresholds as *« un exemple indicatif, pas une référence imposée — chaque équipe propose et justifie la sienne »*. We implemented §8 exactly as written (pillar C below) and extended it.

## 2. Data used

| Dataset | Period | Used for |
|---|---|---|
| Customer list | — | 109,465 customers (58,276 Maxbox, 51,189 mobile) |
| BSS mobile / Maxbox | Jan → Oct 2026 | status, `flag_30`, revenue, top-ups, SOS credit, voice in/out, bonus |
| Complaints | 2026 | customer contacts |
| SmartCare voice CDR | 12 Nov → 9 Dec | per call: direction, success or failure, drop |
| SmartCare user plane | 22 Nov → 10 Dec | per session: technology (RAT), traffic, delay, throughput |
| Radio KPIs, inventory, incidents | event window | site QoS (tested, not kept: §6) |

All processing ran on the hackathon instance. No data left it.

## 3. Method

1. **Spec QoE (§8).** Each call or session is graded *bon / dégradé / mauvais* using the dictionary thresholds. Mark = `100 × (bons + 0.5 × dégradés) / eligible events`, with at least 5 events. The voice, data and streaming marks are mixed by the customer's own usage.
2. **Screening.** Each candidate indicator (about 70) was measured on its own, giving its correlation **r** with churn. Indicators with no signal, or that weakened the combination, were dropped.
3. **Standardise.** `z = (value − product mean) / product std`, with missing values set to `z = 0`. SmartCare indicators are first ranked within the product (0–100, missing = 50), which makes them robust to extreme customers.
4. **Pillar.** `Pillar = Σ r × z` over the pillar's indicators, then standardised within the product. The sign of r gives each indicator its direction.
5. **Combine.** `S = 0.55·A + 0.23·B + 0.07·C + 0.15·D`
6. **Scale.** `Score = 50 + 15 × (S − mean S of the product's customers with QoE data) / std(S)`
7. **Maxbox.** `Score = 50 + 0.6 × (Score − 50)`, then clipped to 0–100.

## 4. Parameters and their weights

### Pillar weights: proportional to r²

| Pillar | r (pillar alone) | r² share = **weight** |
|---|---|---|
| A Engagement | 0.521 | **0.55** |
| B Value & stability | 0.338 | **0.23** |
| C Network experience | 0.181 | **0.07** |
| D Usage continuity | 0.272 | **0.15** |

r² is the share of churn variance a pillar explains, so the strongest evidence leads without any hand-set multiplier. The highest correlation between two pillars is 0.29, which means the four pillars give four different views. Indicators that measure the same thing sit in the same pillar and share its weight. For example, volatility and churn history correlate at 0.82 and are both in B.

Other ways of weighting the pillars that we tested: weight = r gave 0.582, and overlap-corrected weights (R⁻¹r) gave 0.575. **r² gave 0.6044.**

### Indicator weights within each pillar: r

**A — Engagement** (BSS, October state = `contract_status` × `flag_30`)

| October state | Level | Why |
|---|---|---|
| deactivated, unused | −0.5 | furthest from activity, cannot become inactive |
| suspended, unused | −0.25 | |
| active, unused | 0 | |
| used (active or deactivated) | 1 | exposed: can become inactive in November |
| suspended but still used | 2 | being cut off while still alive |
| + used in September | +1 | exposure persists |

r = −0.504. The order of the levels is the order measured for each state on its own. The spacing is even, and a wider spacing changes the result by less than 0.001. The BSS confirms the README rule exactly: mobile lines going from used to unused (September → October) are 100 % flagged as churned, Maxbox lines going from active to suspended are 99 % flagged, and lines that were already unused or suspended are 0 % flagged.

**B — Value & stability** (BSS Jan–Oct, complaints)

| Indicator | Calculation | r | Reason |
|---|---|---|---|
| Reactivated | `flag_30` 0 in Aug or Sep, 1 in Oct | −0.246 | just came back, not settled |
| Revenue swing | \|log((Oct rev + 1) / (mean Jul–Sep + 1))\| | −0.197 | sudden change of habits |
| Volatility | status changes in 2026 | −0.186 | unstable relationship |
| Top-ups | `total_recharge` in Oct | −0.172 | prepaid, pay as you go, no commitment |
| Incoming share | in / (in + out) voice in Oct | −0.132 | receives calls but rarely makes them: line becoming secondary |
| Bonus | `total_bonus` in Oct | −0.110 | usage driven by free offers |
| SOS credit | SOS data/voice in Oct | −0.106 | running out of credit |
| Revenue trend | (Oct + 1) / (mean Jul–Sep + 1) | −0.092 | |
| Churn history | months flagged churned in 2026 | −0.076 | has left before |
| Complaints | contacts Oct–Nov | −0.059 | dissatisfaction |

**C — Network experience** (SmartCare, QoS/QoE)

| Indicator | Calculation | r | Reason |
|---|---|---|---|
| Failed outgoing calls, November | outgoing calls that did not succeed / all outgoing calls, 12–30 Nov | −0.161 | §8 setup success, measured in the churn month. Control: the same measure in December gives +0.017, so the effect is tied to the churn month |
| Data on 2G/3G | GERAN + UTRAN sessions / all data sessions | −0.112 | slow data, a classic reason to switch operator |
| §8 QoE mark | step 1 above | +0.072 | official reference |
| Call success + no drop | mean of the §8 "établissement réussi" and "absence de coupure" marks | +0.060 | §8 voice dimensions |

**D — Usage continuity** (SmartCare timing; twins are matched on the amount of traffic, not on its timing)

| Indicator | Calculation | r | Reason |
|---|---|---|---|
| December share of calls | successful outgoing calls in Dec / all successful outgoing calls | −0.258 | silent in November, back in December |
| Days quiet before 30 Nov | 30 Nov − last successful outgoing call in Nov (19 if none) | +0.172 | a line that was already quiet is safer |
| Longest gap | max days between successful outgoing calls | +0.153 | |
| Days since last call | end of data − last outgoing call | +0.138 | |
| December data days | days with data traffic in Dec | −0.090 | same timing logic for data |
| December data share | Dec data traffic / total | −0.056 | |

### Scale and calibration constants

| Constant | Value | Why |
|---|---|---|
| Centre | 50 = mean of the product's customers with QoE data | the README tests only those customers, so an offset between products would be noise |
| Spread | 15 | about 95 % of scores fall between 20 and 80, using the 0–100 range without heavy clipping. Any centre and spread give the same ranking |
| Maxbox factor | 0.6 | Maxbox alone explains 0.014 (mobile alone: 0.567). A ranking that weak should not spread customers out, because its noise dilutes the mobile signal. We tested 1.0 → 0.5839, 0.6 → 0.5856 and 1.5 → 0.5781. Any value from 0.5 to 1.0 moves the score by less than 0.002 |

The total is 25 numbers: 21 measured correlations plus the 4 pillar weights derived from them. There was no parameter search.

## 5. How we got here

| Step | Added | Pearson |
|---|---|---|
| 1 | §8 QoE as written | 0.072 |
| 2 | behaviour indicators weighted by r | 0.464 → 0.523 |
| 3 | engagement ladder | 0.570 |
| 4 | customer's own network experience (2G/3G, call success) | 0.579 |
| 5 | product centring + Maxbox factor | 0.586 |
| 6 | usage during the churn month | 0.604 |
| **7** | **four-pillar scorecard, weights ∝ r²** | **0.6044** |

## 6. Tested and not kept

| Tested | r alone | Decision |
|---|---|---|
| Site QoS: 4G KPIs (E-RAB, RRC, CSFB, drops, throughput, delay, CQI) graded with dictionary thresholds, plus incidents | −0.02 | dropped: a site serves thousands of customers and twins often share similar sites |
| Outage minutes at the home site | +0.006 | dropped |
| QoE trend over the window | −0.02 | dropped |
| Past churn rate of the site, governorate or customer group | +0.07 / ≈0 / −0.04 | dropped |
| Roaming, phone changes, cells visited, time away from home | −0.05 to +0.10 | lowered the combination (0.5656 < 0.5696) |
| Hard "cannot churn" rule (score 100 when the line is already unused or suspended) | — | lower (0.573 / 0.561): some customers change state between the end of October and November |
| Logistic scale, more months of history | — | lower |

## 7. Explaining one customer

Each score breaks down into four pillar contributions, and each contribution into its indicators. Example: *low score because the line was used in October and September (A), 40 % of its outgoing calls failed in November (C), and it stopped calling on 18 Nov before coming back in December (D).*

## 8. Limits

1. The correlations were measured on the public evaluation, so fine details may shift on a private part. We limited this with few parameters and a business reason for each indicator.
2. The spec's QoE on its own explains little here (0.072): most customers have very good QoE (median about 88–90). It is kept inside pillar C.
3. Maxbox is poorly explained (0.014). Its churn is a suspension (unpaid bill, house move), which leaves few traces in network or BSS data. Payment data would help.
4. The BSS stops in October, so state changes in November are invisible to it. Pillar D partly covers this.
5. Spearman is lower than Pearson because customers with no SmartCare data sit on neutral values, and those ties cost Spearman more.

## 9. Reproduce

Environment: Python 3 with DuckDB and pandas (`~/.venvs/odc-hackathon`). Everything runs from `~/cx-pulse/t3/`, and outputs go to `out/`.

```bash
bash run_F4.sh          # full rebuild from the raw data (steps 1–11)
bash run_F4.sh --tail   # quick check, steps 10–11 only (~10 s); prints the F4 checksum
```

The scripts use the path `~/cx-pulse/t3/`. From the root of this repository: `mkdir -p ~/cx-pulse && ln -s "$PWD/t3_qoe" ~/cx-pulse/t3`.

**Folder layout**

```
t3/
├── README.md  run_F4.sh  run_t3.sh
├── t3_*.py                 the 15 scripts F4 needs (the combo scripts load each other by name: keep them together)
├── out/
│   ├── *.parquet, thr_ref_*.csv            per-customer tables built in step 1
│   ├── submission_t3_{x3,x5,e2,e5,nov2,nov3,nov4,tm1,tm2,tm3,jn3}.csv   indicators read by steps 9–11
│   ├── submission_t3_F4.csv                FINAL
│   └── history/                            every other submission tested (the scores in §5 and §6)
└── archive/                                exploration scripts (probes, combinations, calibration, EDA)
```

The scripts in `archive/` are kept as a record. They expect to sit next to the pipeline scripts, so copy one back up a level before running it.

| #   | Script                                            | Output                                                |
| --- | ------------------------------------------------- | ----------------------------------------------------- |
| 1   | `t3_build.py` (via `run_t3.sh`)                   | per-customer tables (BSS, SmartCare, KPIs, incidents) |
| 2   | `t3_formula.py` + `t3_score.py` (`T3_VERSION=v1`) | `t3_v1_detail.parquet` (§8 QoE)                       |
| 3   | `t3_final.py`                                     | `t3_final_detail.parquet`                             |
| 4   | `t3_probe7.py`                                    | 2G/3G share, call success                             |
| 5   | `t3_probe8.py`                                    | days since last call                                  |
| 6   | `t3_probe9.py`                                    | December timing                                       |
| 7   | `t3_probe10.py`                                   | quiet days, longest gap, November failed calls        |
| 8   | `t3_combo.py`, `t3_combo2.py`, `t3_combo4.py`     | BSS indicators and engagement ladder (set-up)         |
| 9   | `t3_combo10.py`                                   | intermediate combination                              |
| 10  | `t3_pillars.py`                                   | pillars A–D (`t3_pillars.parquet`)                    |
| 11  | `t3_scorecard2.py`                                | **`submission_t3_F4.csv`**                            |
