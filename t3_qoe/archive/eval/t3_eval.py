"""T3 · homemade copy of the hidden test: our own "leavers" + a twin for each, then Pearson / Spearman.

Leaver  = active on >= 3 days before the cut, then silent in every source until the data ends.
Stayer  = active on >= 3 days before the cut and on >= 2 days after it.
Cut     = last day of the product's data − silent days (mobile 7, Maxbox 3: its data covers only 1-8 Dec).
Twin    = a stayer with the same product, offer, tenure band and traffic decile (before the cut).
Score   = computed ONLY from data up to the cut (else the leaver's silence leaks into it).
Metrics = corr(score, stayed): Pearson (leaderboard) and Spearman, ± bootstrap over pairs,
          + per measure: % of pairs where the leaver has the worse value (50 % = useless).

    python t3_eval.py                      # v1 and v2
    T3_SILENT_MOBILE=5 T3_SILENT_MAXBOX=3 T3_W=0.6,0.2,0.2 python t3_eval.py
Prints aggregates only; writes out/t3_eval_results.json.
"""
import json
import warnings
import os

import duckdb
import numpy as np
import pandas as pd

from t3_formula import BAD_Q, OUT, W, compute

# Maxbox data covers only ~8 days (1-8 Dec), so its silence window is shorter
SILENT = {"mobile": int(os.environ.get("T3_SILENT_MOBILE", 7)), "maxbox": int(os.environ.get("T3_SILENT_MAXBOX", 3))}
SEED = int(os.environ.get("T3_SEED", 0))
DRAWS = int(os.environ.get("T3_DRAWS", 20))            # twin draws averaged (matching luck)
MIN_BEFORE = int(os.environ.get("T3_MIN_BEFORE", 2))    # active days before the cut
VERSIONS = ["v1", "v9", "v10", "v13"]
rng = np.random.default_rng(SEED)
warnings.filterwarnings("ignore", category=RuntimeWarning)

con = duckdb.connect()
con.sql("SET threads=7; SET memory_limit='40GB'")
cust = con.sql(f"SELECT msisdn, product FROM '{OUT}/customers.parquet'").df()

# ── activity days per customer and source ────────────────────────────────────
act = con.sql(f"""
    SELECT msisdn, day, 'data' AS src FROM read_parquet('{OUT}/up_*_mdrc.parquet') GROUP BY ALL
    UNION ALL SELECT msisdn, day, 'voice' AS src FROM '{OUT}/voice_mdtc.parquet' GROUP BY ALL""").df()
act = act.merge(cust, on="msisdn")
span = act.groupby(["product", "src"]).day.agg(["min", "max", "nunique"])
print("data span per product × source:\n", span, "\n")
end = span["max"].groupby(level=0).min()
cut = pd.Series({p: end[p] - pd.Timedelta(days=SILENT[p]) for p in end.index})
print("cut per product:", {k: str(v.date()) for k, v in cut.items()}, f"(silent days {SILENT})\n")

act["after"] = act.day > act["product"].map(cut)
days = act.groupby(["msisdn", "after"]).day.nunique().unstack(fill_value=0)
days.columns = ["before", "after"] if list(days.columns) == [False, True] else days.columns
days = days.reindex(columns=["before", "after"], fill_value=0)
lab = pd.Series(np.nan, index=days.index)
lab[(days.before >= MIN_BEFORE) & (days.after == 0)] = 0          # leaver
lab[(days.before >= MIN_BEFORE) & (days.after >= 2)] = 1          # stayer
lab = lab.dropna().rename("stayed").reset_index()

# ── BSS: latest offer and tenure ─────────────────────────────────────────────
months = con.sql(f"SELECT DISTINCT month FROM '{OUT}/bss_t3.parquet' ORDER BY 1").df().month.tolist()
print("BSS months:", months[:2], "…", months[-2:])
bss = con.sql(f"""SELECT msisdn, arg_max(offer_name, month) AS offer,
                         arg_max(TRY_CAST(life_time AS DOUBLE), month) AS life
                  FROM '{OUT}/bss_t3.parquet' GROUP BY msisdn""").df()

# ── score with data up to the cut, per product ───────────────────────────────
scored = []
for prod, c in cut.items():
    cp = cust[cust["product"] == prod]
    scored.append(compute(con, cp, day_max=c.date()))
df = pd.concat(scored).merge(lab, on="msisdn").merge(bss, on="msisdn", how="left")

# ── twins: same product, offer, tenure band, traffic decile (before the cut) ─
df["offer"] = df.offer.fillna("NA")
df["ten_b"] = pd.cut(df.life, [-np.inf, 3, 12, 36, np.inf], labels=False).fillna(-1)
df["traffic"] = df.up_n + df.v_elig
df["tr_b"] = df.groupby("product").traffic.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))

def draw_pairs():
    pairs, used = [], set()
    for keys in (["product", "offer", "ten_b", "tr_b"], ["product", "ten_b", "tr_b"]):   # exact, then without offer
        for _, g in df.groupby(keys):
            L = g[(g.stayed == 0) & ~g.msisdn.isin(used)]
            S = g[(g.stayed == 1) & ~g.msisdn.isin(used)]
            k = min(len(L), len(S))
            if k == 0:
                continue
            l = L.sample(k, random_state=int(rng.integers(1 << 31)))
            s = S.sample(k, random_state=int(rng.integers(1 << 31)))
            for a, b in zip(l.msisdn, s.msisdn):
                pairs.append((a, b))
                used.update((a, b))
    return pd.DataFrame(pairs, columns=["leaver", "stayer"])


def corr(a, b):
    s = np.r_[a, b]
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    return np.corrcoef(s, y)[0, 1], np.corrcoef(pd.Series(s).rank().values, y)[0, 1]


idx = df.set_index("msisdn")
print(f"\nleavers {int((df.stayed == 0).sum()):,} · stayers {int((df.stayed == 1).sum()):,} "
      f"(active ≥ {MIN_BEFORE} days before the cut) · {DRAWS} twin draws")

lower_is_better = {"bad_share"}
cols = ["m_v_success", "m_v_setup", "m_v_nodrop", "s_voice", "m_d_success", "m_d_latency", "m_d_thr",
        "m_d_nocut", "s_data", "s_stream", "s_im", "s_voip", "qoe", "bad_share", "worst_day"] + VERSIONS
rows, wins = [], []
for d in range(DRAWS):
    P = draw_pairs()
    prod = idx.loc[P.leaver, "product"].values
    for sub in ["all", "mobile", "maxbox"]:
        p = P if sub == "all" else P[prod == sub]
        base = None
        for v in VERSIONS:
            pe, sp = corr(idx.loc[p.leaver, v].values, idx.loc[p.stayer, v].values)
            base = pe if v == "v1" else base
            rows.append({"draw": d, "product": sub, "version": v, "pearson": pe, "spearman": sp,
                         "diff_vs_v1": pe - base, "pairs": len(p)})
        if sub == "all":
            continue
        for c in cols:
            a, b = idx.loc[p.leaver, c].values, idx.loc[p.stayer, c].values
            ok = ~(np.isnan(a) | np.isnan(b))
            if ok.sum() == 0:
                continue
            a, b = (-a[ok], -b[ok]) if c in lower_is_better else (a[ok], b[ok])
            wins.append({"draw": d, "product": sub, "measure": c,
                         "leaver_worse": ((a < b) + 0.5 * (a == b)).mean(), "pairs": int(ok.sum())})

R = pd.DataFrame(rows)
summary = R.groupby(["product", "version"], sort=False).agg(
    pearson=("pearson", "mean"), pearson_sd=("pearson", "std"), spearman=("spearman", "mean"),
    diff_vs_v1=("diff_vs_v1", "mean"), beats_v1=("diff_vs_v1", lambda x: (x > 0).mean()), pairs=("pairs", "mean"))
pd.set_option("display.width", 160)
print("\nmean over draws · pearson_sd = spread from the twin luck · beats_v1 = share of draws where it beats v1 on the same pairs")
print(summary.round(4).to_string())

Wn = pd.DataFrame(wins).groupby(["product", "measure"], sort=False).agg(
    leaver_worse=("leaver_worse", "mean"), sd=("leaver_worse", "std"), pairs=("pairs", "mean"))
print("\n% of pairs where the leaver is worse (50 % = no signal), mean over draws")
print(Wn.unstack(0).round(3).to_string())

res = {"silent_days": SILENT, "min_before": MIN_BEFORE, "draws": DRAWS, "weights": W, "bad_q": BAD_Q,
       "summary": summary.reset_index().to_dict("records"), "measures": Wn.reset_index().to_dict("records")}
(OUT / "t3_eval_results.json").write_text(json.dumps(res, indent=1, default=str))
print(f"\nwrote {OUT / 't3_eval_results.json'}")
