# CX Pulse

**Who will leave, why customers call, and how good their experience really is.**

Team hassanitou's machine learning work for the **Orange AI Hackathon 2026** (Orange Digital Center Tunisia), a 24-hour challenge on pseudonymised telecom data.

| Task | Question | Metric | Our score (public) | Approach |
|:--|:--|:--|--:|:--|
| [T1 · Churn](t1_churn/) | Which customers leave in October? | PR-AUC | **0.5630** | LightGBM + CatBoost vote, one model per product |
| [T2 · Contact reason](t2_typology/) | Which of 112 codes explains this contact, with no text? | Weighted F1 | **0.4085** | LightGBM + XGBoost ensemble, with a specialist for technical codes |
| [T3 · Experience score](t3_qoe/) | How good is each customer's experience, from 0 to 100? | Pearson | **0.6044** | Four-pillar scorecard, no trained model, every point explainable |

**[T4 · Web app](t4_webapp/)** puts these three results in front of Orange's sales teams: a map of Tunisia, a customer view, ranked actions and an agent on Amazon Bedrock. It is judged by the jury, so it has no leaderboard score.

**3rd overall in the first phase, on the private leaderboard**, with 87.0 / 100: 3rd on T2 and 9th on T1. We were also 6th on the T3 leaderboard, which is ranked separately: the overall score counts only T1 and T2, and the jury judges T3.

The scores in the table are from the public leaderboard (30 % of the test set for T1 and T2). Each folder has its own README with the full method, the versions tried and what did not work.

## How it fits together

```mermaid
flowchart LR
    A[Customer records<br/>offer, usage, status] --> T1[T1 Churn risk]
    A --> T2[T2 Contact reason]
    A --> T3[T3 Experience score]
    B[Contact history] --> T1
    B --> T2
    B --> T3
    C[Network sessions<br/>voice and data] --> T3
    D[Site incidents] --> T1
    T1 --> T4[T4 Web app and agent]
    T2 --> T4
    T3 --> T4
```

## The web app

<p align="center"><img src="t4_webapp/docs/assets/map-national.png" alt="Map of Tunisia coloured by churn risk, with the governorates ranked beside it" width="860"></p>

<table>
<tr>
<td width="50%"><img src="t4_webapp/docs/assets/map-kasserine.png" alt="Kasserine in 3D with its sites, and a panel explaining its churn risk"><br><sub><b>Map</b>: why a governorate is at risk, down to each site</sub></td>
<td width="50%"><img src="t4_webapp/docs/assets/customer.png" alt="Customer page with sales advice, churn risk, likely contact reason and experience score"><br><sub><b>Customer</b>: T1, T2 and T3 together, with what to say and what not to sell</sub></td>
</tr>
<tr>
<td width="50%"><img src="t4_webapp/docs/assets/actions.png" alt="Ranked list of customers to call first, with the rule used"><br><sub><b>Actions</b>: who to call first, with the rule shown</sub></td>
<td width="50%"><img src="t4_webapp/docs/assets/network.png" alt="Degraded sites per region and the repair plan"><br><sub><b>Network</b>: degraded zones and which sites to repair first</sub></td>
</tr>
</table>

All screenshots use **simulated data**. More in the [T4 README](t4_webapp/README.md).

## What made the difference

**T1 · Churn**
- Only customers at risk can churn. Scoring the others 0 covers every known churner and removes a third of the test set.
- Eight months of history become about 800,000 examples of the same question: "does this customer leave next month?"
- Versions were chosen on cross-validation and checked on a second split that was never used to choose.

**T2 · Contact reason**
- Folds are grouped by customer, so the model cannot recognise people.
- Class weights are fitted on four folds and scored on the fifth. This score stayed close to the public one.
- An adversarial check (train vs test) caught features that looked good and would have failed on the test set.

**T3 · Experience score**
- The score adds up four pillars: engagement (55 %), value and stability (23 %), usage continuity (15 %), network (7 %).
- Weights come from measured correlations, so any score can be recalculated by hand.
- Indicators were measured one at a time on the public leaderboard, so expect some change on private data. The [T3 README](t3_qoe/README.md#8-limits) explains the limits.

## Repository

```text
.
├── t1_churn/          final pipeline, plus experiments/, studies/ and history/
├── t2_typology/       final pipeline (01 to 04), plus experiments/
├── t3_qoe/            final pipeline (run_F4.sh), plus archive/
├── t4_webapp/         web app (Next.js), API and Bedrock agent (FastAPI), map boundaries
├── requirements.txt
└── README.md
```

## Run it

You need Python 3.12 and access to the hackathon data, which is **not** included.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Replace `YOUR-BUCKET` in the scripts with the S3 bucket that holds the data, then follow the "Reproduce" section of each task:

| Task | Start with | Machine we used |
|:--|:--|:--|
| T1 | [`t1_churn/README.md`](t1_churn/README.md#8-reproduce-v8) | 8 vCPU, 64 GB |
| T2 | `t2_typology/run_all.sh` (about 6 h) | 8 vCPU, 32 GB |
| T3 | `t3_qoe/run_F4.sh` | 8 vCPU, 64 GB |

T4 has its own dependencies (Python 3.12 and Node.js 22+) and runs on a laptop with simulated data: see [`t4_webapp/README.md`](t4_webapp/README.md#run-it).

## Data and confidentiality

The data belongs to Orange and was provided for the hackathon only. This repository holds **code and aggregate results**: no customer rows, no submissions, no trained models. Notebook outputs were removed.

## Built with

Python · pandas · DuckDB · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · AWS (EC2, S3)
