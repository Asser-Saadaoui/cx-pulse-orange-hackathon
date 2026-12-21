"""Generate ~/cx-pulse/t3/eda_t3.ipynb (cells below, no outputs)."""
import json
import sys

cells = []
BUILD = open(__file__.replace("make_eda_t3.py", "t3_build.py")).read().split('"""', 2)[2].lstrip("\n")


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# T3 EDA · QoE score that explains November churn
Score each of the 109,465 customers 0 (very bad experience) → 100 (very good) with an explainable formula, no ML.
Checked on hidden pairs (Nov churner + non-churner with the same product, offer, tenure and traffic): Pearson (leaderboard) and Spearman.

| Table (`out/`) | One row = |
|---|---|
| `up_{mobile,maxbox}_mdrc` | customer × day × RAT × cell, data sessions, counts per bon / dégradé / mauvais |
| `voice_mdtc` | customer × day × 2G/3G × cell, calls |
| `voice_release_causes` | release cause × status, all calls |
| `kpi_{2g..5g}_window` | cell, KPI means 12/11 → 10/12 |
| `site_incidents_window` | site × incident family × criticity |
| `bss_t3` | T3 customer × month, Jan → Oct |

Mark of a dimension = 100 × (bon + 0.5 × dégradé) / eligible sessions (guide §8).
""")

md("## Setup")
code(r"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path.home() / "cx-pulse" / "t3" / "out"
RAW = Path.home() / "data" / "raw"
db = duckdb.connect()
db.sql("SET threads=3; SET memory_limit='5GB'")


def q(sql):
    return db.sql(sql).df()


MIN_N = 5            # fewer eligible sessions/calls → dimension "non évalué"
DAYS = {"mobile": 16, "maxbox": 7, "voice": 28}

plt.rcParams.update({
    "figure.figsize": (12, 4), "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 11,
})
pd.set_option("display.max_columns", 60, "display.width", 200)
C = ["#ff7900", "#4bb4e6", "#50be87", "#a885d8", "#ffb4e6", "#ffd200", "#595959", "#cd3c14", "#085ebd", "#a07f5a"]
PROD_C = {"maxbox": "#ff7900", "mobile": "#4bb4e6"}
BAND_C = {"bon": "#50be87", "dégradé": "#ffd200", "mauvais": "#cd3c14"}
GREY = "#bbbbbb"
""")
code(r'''
def mark(good, deg, n, min_n=MIN_N):
    """100 × (bon + 0.5 dégradé) / n, NaN below min_n eligible events."""
    m = 100 * (good + 0.5 * deg) / n.where(n > 0)
    return m.where(n >= min_n)


def rate(num, den, min_n=MIN_N):
    return (num / den.where(den > 0)).where(den >= min_n)


def dist(ax, series_by, title, bins=40, log=False, clip=None, lines=(), xlabel=""):
    """Overlaid histograms (share of customers), one per group; median in the legend."""
    vals = [s.dropna() for s in series_by.values()]
    allv = pd.concat(vals) if vals else pd.Series(dtype=float)
    if clip is not None:
        allv = allv.clip(*clip)
    if log:
        allv = allv[allv > 0]
        b = np.logspace(np.log10(max(allv.min(), 1e-3)), np.log10(allv.max()), bins)
        ax.set_xscale("log")
    else:
        b = np.linspace(allv.min(), allv.max(), bins) if len(allv) else bins
    for (k, s) in series_by.items():
        s = s.dropna()
        if clip is not None:
            s = s.clip(*clip)
        if log:
            s = s[s > 0]
        if len(s) == 0:
            continue
        ax.hist(s, bins=b, weights=np.ones(len(s)) / len(s), histtype="stepfilled", alpha=0.45,
                color=PROD_C.get(k, C[len(ax.patches) % len(C)]), label=f"{k} · n={len(s):,} · med {s.median():.3g}")
    for x in lines:
        ax.axvline(x, color=C[6], lw=0.8, ls=":")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend(frameon=False, fontsize=8)


def bands(ax, tab, title):
    """Stacked horizontal bars: share of bon / dégradé / mauvais per row; eligible count on the right."""
    tot = tab.sum(1)
    sh = tab.div(tot, axis=0)
    left = np.zeros(len(sh))
    for b, col in BAND_C.items():
        ax.barh(sh.index, sh[b], left=left, color=col, label=b)
        for i, (l, v) in enumerate(zip(left, sh[b])):
            if v > 0.04:
                ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7)
        left += sh[b].to_numpy()
    for i, n in enumerate(tot):
        ax.text(1.01, i, f"{n:,.0f}", va="center", fontsize=8)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02))


def heatmap(ax, table, fmt="{:.2f}", cmap="RdBu_r", vmin=-1, vmax=1, title=""):
    v = table.to_numpy(float)
    ax.imshow(v, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(v.shape[1]), [str(c) for c in table.columns], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(v.shape[0]), [str(i) for i in table.index], fontsize=8)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v[i, j]) > 0.6 * max(abs(vmin), abs(vmax)) else "black")
    ax.set_title(title)
    ax.grid(False)


def barlabels(ax, fmt="{:,.0f}", horizontal=False):
    for p in ax.patches:
        v = p.get_width() if horizontal else p.get_height()
        if horizontal:
            ax.text(p.get_x() + v, p.get_y() + p.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8)
        else:
            ax.text(p.get_x() + p.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
''')

md("""
# 0 · Build the tables (run once, ~20-40 min)
Reads the raw copy in `~/data/raw` once and writes small Parquet tables to `out/`. Tables that already exist are skipped, so re-running is cheap.
DuckDB is capped at 5 GB RAM / 3 threads and spills to `~/data/tmp`. Close other kernels while it runs.
""")
code(BUILD)
md("## Files")
code(r"""
pd.DataFrame([(f.name, round(f.stat().st_size / 1e6, 1), db.sql(f"SELECT count(*) FROM '{f}'").fetchone()[0])
              for f in sorted(OUT.glob("*.parquet"))], columns=["file", "MB", "rows"])
""")
code(r"""
pd.concat({p: pd.read_csv(OUT / f"thr_ref_{p}.csv") for p in ["mobile", "maxbox"]}, names=["product"])
""")
md("**Reference throughput:** median `dl_thr_kbps` per RAT over sessions ≥ 100 KB (2 days per product). The throughput bands are measured against it.")

# ── 1 ────────────────────────────────────────────────────────────────────────
md("# 1 · Customers and coverage")
code(r"""
cust = q(f"SELECT * FROM '{OUT}/customers.parquet'")
SUMCOLS = "* EXCLUDE (msisdn, day, rat, cell, hours_mask)"
up = q(f'''
    SELECT msisdn, sum(COLUMNS({SUMCOLS})), count(DISTINCT day) AS days, min(day) AS first_day, max(day) AS last_day
    FROM read_parquet('{OUT}/up_*_mdrc.parquet') GROUP BY msisdn''')
vo = q(f'''
    SELECT msisdn, sum(COLUMNS(* EXCLUDE (msisdn, day, tech, cell, hours_mask))), count(DISTINCT day) AS days,
           min(day) AS first_day, max(day) AS last_day,
           sum(calls) FILTER (tech = '2G') / sum(calls) AS share_2g
    FROM '{OUT}/voice_mdtc.parquet' GROUP BY msisdn''')
bss = q(f"SELECT * FROM '{OUT}/bss_t3.parquet'")
bss["month"] = bss["month"].astype(int)
print(f"customers {len(cust):,} · with data sessions {len(up):,} · with calls {len(vo):,} · BSS rows {len(bss):,}")
cust.product.value_counts().to_frame("customers")
""")
code(r"""
cov = cust.assign(
    data=cust.msisdn.isin(up.msisdn), voice=cust.msisdn.isin(vo.msisdn),
    bss_any=cust.msisdn.isin(bss.msisdn), bss_oct=cust.msisdn.isin(bss.loc[bss.month == 202610, "msisdn"]))
cov["qoe"] = np.select([cov.data & cov.voice, cov.data, cov.voice], ["data + voice", "data only", "voice only"], "no QoE")
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 3.5))
cov.groupby("product")[["data", "voice", "bss_any", "bss_oct"]].mean().T.plot.barh(ax=a, color=PROD_C, width=0.8)
barlabels(a, "{:.1%}", horizontal=True)
a.set_xlim(0, 1.15)
a.set_title("Share of T3 customers found in each source")
ct = pd.crosstab(cov["product"], cov.qoe)
ct.plot.barh(ax=b, stacked=True, color=[C[2], C[1], C[5], GREY][:ct.shape[1]], width=0.6)
b.set_title("QoE evidence per customer")
b.legend(frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02))
fig.tight_layout()
ct
""")
md("**How to read:** left, share of each product's customers present in each source (`bss_oct` = has an October BSS row). Right, how many customers have data, voice, both or no QoE at all. Customers with no QoE are not in the hidden set.")
code(r"""
prod_of = cust.set_index("msisdn")["product"]
src = q(f'''SELECT 'up_mobile' AS file, msisdn FROM '{OUT}/up_mobile_mdrc.parquet' GROUP BY ALL
            UNION ALL SELECT 'up_maxbox', msisdn FROM '{OUT}/up_maxbox_mdrc.parquet' GROUP BY ALL
            UNION ALL SELECT 'voice', msisdn FROM '{OUT}/voice_mdtc.parquet' GROUP BY ALL''')
pd.crosstab(src.file, src.msisdn.map(prod_of), margins=True)
""")
md("Sanity check: which T3 product the customers of each SmartCare file have. Off-diagonal cells = msisdn in the \"wrong\" file.")

# ── 2 ────────────────────────────────────────────────────────────────────────
md("# 2 · Activity and continuity")
code(r"""
daily = q(f'''
    SELECT 'mobile data' AS source, day, count(DISTINCT msisdn) AS customers, sum(n) AS events, sum(mb) AS mb
    FROM '{OUT}/up_mobile_mdrc.parquet' GROUP BY day
    UNION ALL SELECT 'maxbox data', day, count(DISTINCT msisdn), sum(n), sum(mb) FROM '{OUT}/up_maxbox_mdrc.parquet' GROUP BY day
    UNION ALL SELECT 'voice', day, count(DISTINCT msisdn), sum(calls), NULL FROM '{OUT}/voice_mdtc.parquet' GROUP BY day
    ORDER BY day''')
SRC_C = {"mobile data": PROD_C["mobile"], "maxbox data": PROD_C["maxbox"], "voice": C[3]}
fig, (a, b) = plt.subplots(1, 2, figsize=(18, 4))
for s, g in daily.groupby("source"):
    a.plot(g.day, g.customers, marker="o", ms=3, color=SRC_C[s], label=s)
    b.plot(g.day, g.events / g.customers, marker="o", ms=3, color=SRC_C[s], label=s)
a.set_title("Active T3 customers per day")
b.set_title("Sessions (or calls) per active customer per day")
for ax in (a, b):
    ax.legend(frameon=False)
    ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
""")
md("**How to read:** missing days in the files show as gaps in the lines (mobile: 27–29 Nov; maxbox: 2 Dec). A drop on a day that has a file = fewer customers seen.")
code(r"""
dd = q(f'''
    SELECT 'mobile' AS product, msisdn, day, sum(n) AS n, sum(mb) AS mb, bit_count(bit_or(hours_mask)) AS hours
    FROM '{OUT}/up_mobile_mdrc.parquet' GROUP BY ALL
    UNION ALL SELECT 'maxbox', msisdn, day, sum(n), sum(mb), bit_count(bit_or(hours_mask))
    FROM '{OUT}/up_maxbox_mdrc.parquet' GROUP BY ALL''')
dd = dd.sort_values(["msisdn", "day"])
dd["gap"] = dd.groupby("msisdn").day.diff().dt.days
cont = dd.groupby(["product", "msisdn"]).agg(days=("day", "nunique"), first=("day", "min"), last=("day", "max"),
                                             hours_day=("hours", "mean"), max_gap=("gap", "max"),
                                             mb_day=("mb", "mean")).reset_index()
cont["day_share"] = cont.days / cont["product"].map(DAYS)
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
dist(axes[0], {p: g.day_share for p, g in cont.groupby("product")}, "Share of file days with sessions", bins=17)
dist(axes[1], {p: g.hours_day for p, g in cont.groupby("product")}, "Active hours per active day", bins=24)
dist(axes[2], {p: g.max_gap.fillna(0) for p, g in cont.groupby("product")}, "Largest gap between active days (days)", bins=19)
fig.tight_layout()
""")
md("**How to read:** per customer with data sessions. Left: active days ÷ days with a file (16 mobile, 7 maxbox). Middle: distinct hours with ≥ 1 session, averaged over active days. Right: largest number of days between two active days (a missing file counts as a gap).")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(18, 4))
for ax, col in zip(axes, ["first", "last"]):
    t = cont.groupby(["product", col]).size().unstack(0).fillna(0)
    t = t / t.sum()
    t.plot.bar(ax=ax, color=PROD_C, width=0.85)
    ax.set_xticklabels([d.strftime("%d/%m") for d in t.index], rotation=0, fontsize=8)
    ax.set_title(f"Customers by {col} day seen (share of product)")
fig.tight_layout()
""")
md("**How to read:** the day each customer is seen first (left) and last (right). A customer whose last day is early stopped generating sessions before the end of the files.")
code(r"""
vd = q(f'''SELECT msisdn, count(DISTINCT day) AS days, min(day) AS first, max(day) AS last,
                  sum(calls) AS calls FROM '{OUT}/voice_mdtc.parquet' GROUP BY msisdn''')
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
dist(axes[0], {"mobile": vd.days / DAYS["voice"]}, "Voice: share of the 28 days with a call", bins=28)
dist(axes[1], {"mobile": vd.calls}, "Voice: calls per customer", log=True)
t = vd.groupby("last").size()
axes[2].bar(t.index, t / t.sum(), color=C[3])
axes[2].set_title("Voice: last day with a call")
axes[2].tick_params(axis="x", rotation=45)
fig.tight_layout()
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(18, 4))
dist(axes[0], {p: g.n for p, g in up.assign(product=up.msisdn.map(prod_of)).groupby("product")}, "Sessions per customer", log=True)
dist(axes[1], {p: g.mb for p, g in up.assign(product=up.msisdn.map(prod_of)).groupby("product")}, "Traffic per customer (MB)", log=True)
fig.tight_layout()
""")
md("Volume is matched inside the hidden pairs, so it cannot separate churners from non-churners. It still matters as a confounder (see § 7).")

# ── 3 ────────────────────────────────────────────────────────────────────────
md("# 3 · Voice (mobile, 2G/3G)")
code(r"""
rc = q(f"SELECT * FROM '{OUT}/voice_release_causes.parquet'")
dic = q(f"SELECT * FROM '{OUT}/voice_dictionary.parquet'")
print(dic.colonne.value_counts().to_dict())
fig, axes = plt.subplots(1, 3, figsize=(18, 3.5))
for ax, col in zip(axes, ["connection_status", "release_direction", "radio_drop"]):
    s = rc.groupby(col, dropna=False).n.sum().sort_values()
    ax.barh(s.index.astype(str), s / s.sum(), color=C[1])
    barlabels(ax, "{:.1%}", horizontal=True)
    ax.set_title(f"All calls by {col}")
fig.tight_layout()
""")
code(r"""
lab = dic[dic.colonne.str.contains("cause", case=False)].set_index("code").libelle
t = rc.groupby(["release_cause_id", "connection_status"]).n.sum().unstack(fill_value=0)
t = t.loc[t.sum(1).sort_values(ascending=False).index[:25]]
t.index = [f"{i} · {str(lab.get(i, ''))[:55]}" for i in t.index]
fig, ax = plt.subplots(figsize=(14, 8))
(t / t.values.sum()).plot.barh(ax=ax, stacked=True, color=[C[2], C[7], C[5], C[6]][:t.shape[1]], width=0.8)
ax.invert_yaxis()
ax.set_title("Top 25 release causes, split by connection status (share of all calls)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
""")
md("**How to read:** one bar per release cause (code · label from the dictionary). Red part = calls that failed to connect with that cause. Use it to pick which causes count as \"abnormal\" drops.")
code(r"""
v = vo.copy()
v["fail_rate"] = rate(v.fail, v.elig)
v["user_fail_rate"] = rate(v.user_fail, v.calls)
v["drop_rate"] = rate(v.drop_radio, v.ok)
v["netrel_rate"] = rate(v.rel_net, v.ok)
v["setup_s"] = (v.setup_ms_sum / v.setup_n.where(v.setup_n >= MIN_N)) / 1000
v["m_success"] = mark(v.ok, 0, v.elig)
v["m_setup"] = mark(v.setup_good, v.setup_deg, v.setup_n)
v["m_nodrop"] = mark(v.ok - v.drop_radio, 0, v.ok)
v["short_share"] = rate(v.short_calls, v.answered)
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for ax, (col, t, kw) in zip(axes.flat, [
    ("fail_rate", "Setup failure rate (network, excl. user_failure)", {}),
    ("user_fail_rate", "user_failure share of calls", {}),
    ("drop_rate", "Radio drop rate of connected calls", {}),
    ("netrel_rate", "Network-released share of connected calls", {}),
    ("setup_s", "Mean setup delay, MO (s)", {"lines": [3, 6], "clip": (0, 15)}),
    ("share_2g", "Share of calls on 2G", {}),
    ("short_share", "Share of answered calls < 10 s", {}),
    ("calls", "Calls per customer", {"log": True})]):
    dist(ax, {"mobile": v[col]}, t, **kw)
fig.tight_layout()
""")
md(f"**How to read:** one value per mobile customer with ≥ MIN_N eligible calls. Dotted lines = guide thresholds (3 s, 6 s).")
code(r"""
pool = v[["ok", "fail", "setup_good", "setup_deg", "setup_bad", "drop_radio"]].sum()
tab = pd.DataFrame({
    "établissement": [pool.ok, 0, pool.fail],
    "délai d'établissement": [pool.setup_good, pool.setup_deg, pool.setup_bad],
    "absence de coupure (radio)": [pool.ok - pool.drop_radio, 0, pool.drop_radio],
}, index=list(BAND_C)).T
fig, (a, b) = plt.subplots(1, 2, figsize=(18, 3.5))
bands(a, tab, "Voice: all calls pooled, bon / dégradé / mauvais")
dist(b, {"établissement": v.m_success, "délai": v.m_setup, "coupure": v.m_nodrop}, "Voice marks per customer (0–100)", bins=50)
fig.tight_layout()
""")
code(r"""
vt = q(f'''SELECT tech, sum(elig) elig, sum(fail) fail, sum(ok) ok, sum(drop_radio) drop_radio, sum(rel_net) rel_net,
                  sum(setup_good) sg, sum(setup_deg) sd, sum(setup_n) sn
           FROM '{OUT}/voice_mdtc.parquet' GROUP BY tech''').set_index("tech")
pd.DataFrame({"calls eligible": vt.elig, "fail %": 100 * vt.fail / vt.elig, "radio drop %": 100 * vt.drop_radio / vt.ok,
              "network release %": 100 * vt.rel_net / vt.ok, "setup mark": 100 * (vt.sg + 0.5 * vt.sd) / vt.sn}).round(2)
""")

# ── 4 ────────────────────────────────────────────────────────────────────────
md("# 4 · Data sessions (mobile and Maxbox)")
code(r"""
mix = q(f'''SELECT 'mobile' AS product, rat, sum(n_web) web, sum(n_im) im, sum(n_str) streaming, sum(n_voip) voip
            FROM '{OUT}/up_mobile_mdrc.parquet' GROUP BY rat
            UNION ALL SELECT 'maxbox', rat, sum(n_web), sum(n_im), sum(n_str), sum(n_voip)
            FROM '{OUT}/up_maxbox_mdrc.parquet' GROUP BY rat''')
fig, (a, b) = plt.subplots(1, 2, figsize=(18, 3.5))
t = mix.groupby("product")[["web", "im", "streaming", "voip"]].sum()
(t.div(t.sum(1), axis=0)).plot.barh(ax=a, stacked=True, color=C[:4], width=0.6)
a.set_title("Sessions by type")
a.legend(frameon=False, ncol=4, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.02))
t = mix.assign(n=mix[["web", "im", "streaming", "voip"]].sum(1)).pivot_table(index="product", columns="rat", values="n", aggfunc="sum")
(t.div(t.sum(1), axis=0)).plot.barh(ax=b, stacked=True, color=C[4:], width=0.6)
b.set_title("Sessions by RAT")
b.legend(frameon=False, ncol=5, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.02))
fig.tight_layout()
""")
code(r"""
u = up.copy()
u["product"] = u.msisdn.map(prod_of)
DIMS = {   # name: (good, degraded, n)  — bad = n - good - degraded
    "latence (RTT)": ("rtt_good", "rtt_deg", "rtt_n"),
    "débit vs réf. RAT": ("thr_good", "thr_deg", "thr_n"),
    "coupure (retrans/perte)": (None, None, "rt_n"),
    "streaming (stalls)": ("str_good", "str_deg", "str_n"),
    "messagerie (délai)": ("im_good", "im_deg", "im_n"),
    "VoIP (MOS)": ("vq_good", "vq_deg", "vq_n"),
    "DNS": (None, None, "dns_n"),
    "page web (non chiffré)": (None, None, "page_n"),
}
u["cut_ok"] = u.rt_n - u.cut_bad
u["dns_ok"] = u.dns_n - u.dns_fail
u["page_ok"] = u.page_n - u.page_fail
OK_COL = {"coupure (retrans/perte)": "cut_ok", "DNS": "dns_ok", "page web (non chiffré)": "page_ok"}
fig, axes = plt.subplots(1, 2, figsize=(18, 4.5))
for ax, (p, g) in zip(axes, u.groupby("product")):
    s = g.sum(numeric_only=True)
    rows = {}
    for d, (gc, dc, nc) in DIMS.items():
        good = s[OK_COL[d]] if d in OK_COL else s[gc]
        deg = 0 if d in OK_COL else s[dc]
        rows[d] = [good, deg, s[nc] - good - deg]
    bands(ax, pd.DataFrame(rows, index=list(BAND_C)).T, f"{p}: all sessions pooled")
fig.tight_layout()
""")
md("**How to read:** every eligible session classed bon / dégradé / mauvais with the guide's thresholds (RTT ≤ 50 / 100 ms, throughput ≥ 80 / 50 % of the RAT median, stalls ≤ 0.5 / 2 % of play time, IM ≤ 200 / 1000 ms, MOS ≥ 4 / 3.6). Binary dimensions have no dégradé. The number on the right = eligible sessions.")
code(r"""
u["m_rtt"] = mark(u.rtt_good, u.rtt_deg, u.rtt_n)
u["m_thr"] = mark(u.thr_good, u.thr_deg, u.thr_n)
u["m_cut"] = mark(u.cut_ok, 0, u.rt_n)
u["m_str"] = mark(u.str_good, u.str_deg, u.str_n)
u["m_im"] = mark(u.im_good, u.im_deg, u.im_n)
u["m_vq"] = mark(u.vq_good, u.vq_deg, u.vq_n)
u["m_dns"] = mark(u.dns_ok, 0, u.dns_n)
u["m_page"] = mark(u.page_ok, 0, u.page_n)
MARKS = {"m_rtt": "latence", "m_thr": "débit", "m_cut": "coupure", "m_str": "streaming",
         "m_im": "messagerie", "m_vq": "VoIP", "m_dns": "DNS", "m_page": "page web"}
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for ax, (c, t) in zip(axes.flat, MARKS.items()):
    dist(ax, {p: g[c] for p, g in u.groupby("product")}, f"Mark {t} (0–100)", bins=41)
fig.tight_layout()
u.groupby("product")[list(MARKS)].agg(lambda s: s.notna().mean()).rename(columns=MARKS).round(3)
""")
md("**How to read:** one value per customer with ≥ MIN_N eligible sessions in that dimension. The table = share of each product's customers that get a mark (coverage).")
code(r"""
u["rtt_gm"] = np.expm1(u.rtt_logsum / u.rtt_n.where(u.rtt_n >= MIN_N))
u["thr_gm"] = np.expm1(u.thr_logsum / u.thr_n.where(u.thr_n >= MIN_N))
u["retrans"] = u.rt_sum / u.rt_n.where(u.rt_n >= MIN_N)
u["loss"] = u.loss_sum / u.rt_n.where(u.rt_n >= MIN_N)
u["jitter"] = u.jit_sum / u.jit_n.where(u.jit_n >= MIN_N)
u["stall_share"] = u.stall_ms_sum / u.str_ms_sum.where(u.str_n >= MIN_N)
u["stalled_rate"] = rate(u.str_stalled, u.str_n)
u["im_gm"] = np.expm1(u.im_logsum / u.im_n.where(u.im_n >= MIN_N))
u["mos"] = u.vq_sum / u.vq_n.where(u.vq_n >= MIN_N) / 100
u["dns_fail"] = rate(u.dns_fail, u.dns_n)
u["dns_ms"] = u.dns_ms_sum / u.dns_n.where(u.dns_n >= MIN_N)
u["http_err"] = rate(u.http_err, u.http_n)
u["prd_gm"] = np.expm1(u.prd_logsum / u.prd_n.where(u.prd_n >= MIN_N))
RAWP = [("rtt_gm", "RTT, geometric mean (ms)", {"log": True, "lines": [50, 100]}),
        ("thr_gm", "Throughput, geometric mean (kbps)", {"log": True}),
        ("retrans", "Mean TCP retransmission (%)", {"clip": (0, 30)}),
        ("loss", "Mean packet loss (%)", {"clip": (0, 10)}),
        ("jitter", "Mean UDP jitter (ms)", {"clip": (0, 100)}),
        ("stall_share", "Stall time / play time", {"clip": (0, 0.1), "lines": [0.005, 0.02]}),
        ("stalled_rate", "Share of streams with ≥ 1 stall", {}),
        ("im_gm", "IM delay, geometric mean (ms)", {"log": True, "lines": [200, 1000]}),
        ("mos", "VoIP quality (MOS)", {"lines": [3.6, 4]}),
        ("dns_fail", "DNS failure rate", {"clip": (0, 0.2)}),
        ("dns_ms", "Mean DNS delay (ms)", {"log": True}),
        ("http_err", "HTTP 4xx/5xx share", {}),
        ("prd_gm", "Page response delay, geom. mean (ms)", {"log": True})]
fig, axes = plt.subplots(4, 4, figsize=(20, 15))
for ax, (c, t, kw) in zip(axes.flat, RAWP):
    dist(ax, {p: g[c] for p, g in u.groupby("product")}, t, **kw)
for ax in axes.flat[len(RAWP):]:
    ax.axis("off")
fig.tight_layout()
""")
md("**How to read:** raw parameters per customer (≥ MIN_N eligible sessions), before any banding. Dotted lines = guide thresholds. Log axes for delays and throughput.")
code(r"""
r = q(f'''SELECT 'mobile' AS product, rat, sum(rtt_good) rg, sum(rtt_deg) rd, sum(rtt_n) rn, sum(thr_good) tg, sum(thr_deg) td,
                 sum(thr_n) tn, sum(cut_bad) cb, sum(rt_n) cn, sum(n) n
          FROM '{OUT}/up_mobile_mdrc.parquet' GROUP BY rat
          UNION ALL SELECT 'maxbox', rat, sum(rtt_good), sum(rtt_deg), sum(rtt_n), sum(thr_good), sum(thr_deg), sum(thr_n),
                 sum(cut_bad), sum(rt_n), sum(n) FROM '{OUT}/up_maxbox_mdrc.parquet' GROUP BY rat''')
pd.DataFrame({"product": r["product"], "rat": r.rat, "sessions": r.n,
              "latency mark": 100 * (r.rg + 0.5 * r.rd) / r.rn, "throughput mark": 100 * (r.tg + 0.5 * r.td) / r.tn,
              "cut %": 100 * r.cb / r.cn}).sort_values(["product", "sessions"], ascending=[True, False]).round(1)
""")
code(r"""
qd = q(f'''SELECT 'mobile' AS product, day, sum(rtt_good + 0.5 * rtt_deg) / sum(rtt_n) AS lat, sum(thr_good + 0.5 * thr_deg) / sum(thr_n) AS thr,
                  1 - sum(cut_bad) / sum(rt_n) AS cut, sum(str_good + 0.5 * str_deg) / nullif(sum(str_n), 0) AS stream
           FROM '{OUT}/up_mobile_mdrc.parquet' GROUP BY day
           UNION ALL SELECT 'maxbox', day, sum(rtt_good + 0.5 * rtt_deg) / sum(rtt_n), sum(thr_good + 0.5 * thr_deg) / sum(thr_n),
                  1 - sum(cut_bad) / sum(rt_n), sum(str_good + 0.5 * str_deg) / nullif(sum(str_n), 0)
           FROM '{OUT}/up_maxbox_mdrc.parquet' GROUP BY day ORDER BY day''')
fig, axes = plt.subplots(1, 2, figsize=(18, 3.8), sharey=True)
for ax, (p, g) in zip(axes, qd.groupby("product")):
    for i, c in enumerate(["lat", "thr", "cut", "stream"]):
        ax.plot(g.day, 100 * g[c], marker="o", ms=3, color=C[i + 1], label=c)
    ax.set_title(f"{p}: pooled mark per day")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
""")
md("**How to read:** network-wide mark per day (all sessions of the day pooled). A dip = a bad day for everyone, which the formula would charge to every customer active that day.")

# ── 5 ────────────────────────────────────────────────────────────────────────
md("# 5 · Site QoS (main cell of each customer)")
code(r"""
main = q(f'''
    WITH c AS (SELECT msisdn, cell, sum(n) AS n FROM read_parquet('{OUT}/up_*_mdrc.parquet') WHERE cell <> 'NA' GROUP BY ALL
               UNION ALL SELECT msisdn, cell, sum(calls) FROM '{OUT}/voice_mdtc.parquet' WHERE cell <> 'NA' GROUP BY ALL)
    SELECT msisdn, arg_max(cell, n) AS main_cell, max(n) / sum(n) AS main_share, count(DISTINCT cell) AS cells
    FROM (SELECT msisdn, cell, sum(n) AS n FROM c GROUP BY ALL) GROUP BY msisdn''')
inv = pd.read_csv(RAW / "inventaire" / "inventaire_cellules.csv")
kpi = pd.concat([q(f"SELECT * FROM '{OUT}/kpi_{t}_window.parquet'") for t in ["2g", "3g", "4g", "5g"]], ignore_index=True)
main["product"] = main.msisdn.map(prod_of)
main["in_inventory"] = main.main_cell.isin(inv.cell_name)
main["in_kpi"] = main.main_cell.isin(kpi.cell)
main = main.merge(inv[["cell_name", "site_code", "techno", "gouvernorat", "latitude", "longitude"]].drop_duplicates("cell_name"),
                  left_on="main_cell", right_on="cell_name", how="left")
fig, axes = plt.subplots(1, 3, figsize=(18, 3.8))
dist(axes[0], {p: g.main_share for p, g in main.groupby("product")}, "Share of events on the main cell", bins=20)
dist(axes[1], {p: g.cells for p, g in main.groupby("product")}, "Distinct cells per customer", log=True)
main.groupby("product")[["in_inventory", "in_kpi"]].mean().T.plot.barh(ax=axes[2], color=PROD_C)
barlabels(axes[2], "{:.1%}", horizontal=True)
axes[2].set_xlim(0, 1.15)
axes[2].set_title("Main cell found in inventory / KPI files")
fig.tight_layout()
""")
md("**How to read:** main cell = the cell with most sessions + calls. Left: how concentrated a customer is on it (Maxbox should be near 1, a fixed box). Right: share of main cells that join the inventory and the daily KPI files; a low share means the cell names need a mapping.")
code(r"""
K4 = ["cssr_pct", "drop_rate_pct", "erab_sr_pct", "dl_prb_load_pct", "dl_user_thr_mbps", "avg_cqi", "ul_interference_dbm", "dl_radio_delay_ms"]
k4 = main.merge(kpi[kpi.techno == "4G"][["cell", "kpi_days", *K4]], left_on="main_cell", right_on="cell", how="inner")
print(f"customers whose main cell has 4G KPIs: {len(k4):,}")
fig, axes = plt.subplots(2, 4, figsize=(20, 7))
for ax, c in zip(axes.flat, K4):
    dist(ax, {p: g[c] for p, g in k4.groupby("product")}, f"Main cell {c}", bins=40)
fig.tight_layout()
""")
code(r"""
inc = q(f"SELECT * FROM '{OUT}/site_incidents_window.parquet'")
site_inc = inc.groupby("site_code").agg(incidents=("incidents", "sum"), minutes=("minutes", "sum"))
main = main.merge(site_inc, left_on="site_code", right_index=True, how="left").fillna({"incidents": 0, "minutes": 0})
fig, axes = plt.subplots(1, 3, figsize=(18, 3.8))
t = inc.groupby("famille").incidents.sum().sort_values()
axes[0].barh(t.index.astype(str), t.values, color=C[7])
axes[0].set_title("Incidents touching a site, 12/11 → 10/12, by family")
dist(axes[1], {p: g.incidents for p, g in main[main.site_code.notna()].groupby("product")}, "Incidents on the customer's main site", bins=20)
dist(axes[2], {p: g.minutes / 60 for p, g in main[main.minutes > 0].groupby("product")}, "Outage hours (customers with ≥ 1 incident)", log=True)
fig.tight_layout()
main.groupby("product").apply(lambda g: pd.Series({"main site known": g.site_code.notna().mean(),
                                                   "site had ≥ 1 incident": (g.incidents > 0).mean()})).round(3)
""")
code(r"""
site = main.merge(u[["msisdn", "m_rtt", "m_thr", "m_cut"]], on="msisdn").groupby("site_code").agg(
    lat=("latitude", "first"), lon=("longitude", "first"), customers=("msisdn", "size"),
    m_rtt=("m_rtt", "mean"), m_thr=("m_thr", "mean"), m_cut=("m_cut", "mean"))
site = site[site.customers >= 5]
fig, axes = plt.subplots(1, 3, figsize=(18, 7))
for ax, c in zip(axes, ["m_rtt", "m_thr", "m_cut"]):
    sc = ax.scatter(site.lon, site.lat, c=site[c], s=np.clip(site.customers, 5, 80), cmap="RdYlGn", alpha=0.8)
    fig.colorbar(sc, ax=ax, shrink=0.6)
    ax.set_title(f"Mean {MARKS[c]} mark of the site's customers")
    ax.set_aspect("equal")
fig.tight_layout()
""")
md("**How to read:** one dot per site with ≥ 5 T3 customers, size = customers, colour = their mean mark (red = bad). Clusters of red = regional problems.")

# ── 6 ────────────────────────────────────────────────────────────────────────
md("# 6 · BSS profile of the T3 customers (Jan → Oct)")
code(r"""
for c in ["life_time", "flag_30", "churn_mobile", "churn_max", "revenu_total", "total_recharge", "total_usage_data"]:
    bss[c] = pd.to_numeric(bss[c], errors="coerce")
bss["churn"] = np.where(bss["product"] == "mobile", bss.churn_mobile, bss.churn_max)
m = bss.groupby(["product", "month"]).agg(customers=("msisdn", "nunique"), churn=("churn", "mean"), flag_30=("flag_30", "mean"))
fig, axes = plt.subplots(1, 3, figsize=(18, 3.8))
for ax, c in zip(axes, ["customers", "churn", "flag_30"]):
    for p, g in m.reset_index().groupby("product"):
        ax.plot(g.month.astype(str), g[c], marker="o", color=PROD_C[p], label=p)
    ax.set_title(f"T3 customers per month: {c}")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
fig.tight_layout()
""")
md("**How to read:** the T3 customers' own BSS history. Middle = share of them flagged churn each month (churn is reversible, so active-in-November customers can have past churn months).")
code(r"""
oct_ = bss[bss.month == 202610].drop_duplicates("msisdn").set_index("msisdn")
prof = cust.set_index("msisdn").join(oct_[["offer_name", "type_offre", "life_time", "contract_status", "flag_30"]])
prof["past_churn_months"] = bss.groupby("msisdn").churn.sum()
prof["tenure"] = pd.cut(prof.life_time, [0, 3, 6, 12, 24, 60, 1000], labels=["≤3", "4-6", "7-12", "13-24", "25-60", ">60"])
fig, axes = plt.subplots(2, 3, figsize=(20, 8))
for ax, c in zip(axes.flat, ["offer_name", "type_offre", "tenure", "contract_status", "flag_30", "past_churn_months"]):
    t = prof.groupby([c, "product"], observed=True).size().unstack(fill_value=0)
    t = t.loc[t.sum(1).sort_values(ascending=False).index[:12]] if c == "offer_name" else t
    (t / t.sum()).plot.barh(ax=ax, color=PROD_C, width=0.8)
    ax.invert_yaxis()
    ax.set_title(f"October {c} (share of product)" if c != "past_churn_months" else "Months flagged churn, Jan → Oct")
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
""")
md("Offer and tenure are matched inside the hidden pairs. Past churn months are not: they are behaviour, not experience (decide whether they belong in a QoE score).")

# ── 7 ────────────────────────────────────────────────────────────────────────
md("# 7 · How the parameters relate")
code(r"""
feat = (cust.set_index("msisdn")
        .join(u.set_index("msisdn")[[*MARKS, "rtt_gm", "thr_gm", "retrans", "loss", "jitter", "stall_share", "im_gm", "mos", "dns_fail", "n", "mb"]])
        .join(v.set_index("msisdn")[["m_success", "m_setup", "m_nodrop", "fail_rate", "drop_radio", "share_2g", "calls"]].add_prefix("v_"))
        .join(cont.set_index("msisdn")[["day_share", "hours_day", "max_gap"]])
        .join(main.set_index("msisdn")[["incidents", "minutes", "cells", "main_share"]])
        .join(k4.set_index("msisdn")[K4].add_prefix("k4_"))
        .join(prof[["life_time", "past_churn_months", "flag_30"]]))
feat["log_mb"] = np.log1p(feat.mb)
feat = feat.drop(columns=["mb"])
fig, axes = plt.subplots(1, 2, figsize=(22, 10))
for ax, (p, g) in zip(axes, feat.groupby("product")):
    g = g.drop(columns="product")
    g = g.loc[:, g.notna().mean() > 0.05]
    heatmap(ax, g.corr(method="spearman", min_periods=200), title=f"{p}: Spearman between parameters")
fig.tight_layout()
""")
md("**How to read:** rank correlation between every pair of per-customer parameters (columns with < 5 % coverage dropped). Blocks of strong colour = parameters that say the same thing; give one weight to the block, not one per parameter.")
code(r"""
rows = []
for p, g in feat.groupby("product"):
    for c in g.columns.drop("product"):
        s = g[[c, "log_mb", "past_churn_months"]].dropna()
        if len(s) > 200 and s[c].nunique() > 2:
            rows.append({"product": p, "parameter": c, "coverage": g[c].notna().mean(),
                         "ρ with traffic": s[c].corr(s.log_mb, method="spearman"),
                         "ρ with past churn months": s[c].corr(s.past_churn_months, method="spearman")})
rel = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 2, figsize=(18, 10))
for ax, (p, g) in zip(axes, rel.groupby("product")):
    g = g.set_index("parameter").sort_values("ρ with past churn months")
    ax.barh(g.index, g["ρ with past churn months"], color=C[7], alpha=0.8, label="past churn months")
    ax.scatter(g["ρ with traffic"], g.index, color=C[6], marker="|", s=120, label="traffic (log MB)")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title(f"{p}: Spearman of each parameter with past churn (bars) and traffic (ticks)")
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
rel.round(3).sort_values(["product", "ρ with past churn months"])
""")
md("**How to read:** bars = how each parameter ranks against the number of months the customer was flagged churn in Jan → Oct, the only churn signal we have (a proxy, not the November target). Ticks = correlation with traffic: the hidden pairs have the same traffic, so a parameter that mostly follows traffic will not separate them.")
code(r"""
fig, axes = plt.subplots(2, 4, figsize=(20, 7))
for ax, c in zip(axes.flat, ["m_rtt", "m_thr", "m_cut", "m_im", "day_share", "hours_day", "v_m_success", "v_m_nodrop"]):
    s = feat[[c, "product", "past_churn_months"]].dropna()
    s["past churn"] = np.where(s.past_churn_months > 0, "≥ 1 month", "never")
    for i, ((p, pc), g) in enumerate(s.groupby(["product", "past churn"])):
        ax.boxplot(g[c], positions=[i], widths=0.6, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": PROD_C[p], "alpha": 0.35 if pc == "never" else 0.9})
    ax.set_xticks(range(4), ["maxbox\n≥1", "maxbox\nnever", "mobile\n≥1", "mobile\nnever"][:len(s.groupby(["product", "past churn"]))], fontsize=8)
    ax.set_title(c)
fig.tight_layout()
""")
md("**How to read:** each parameter for customers who churned at least one month in Jan → Oct (dark) vs never (light), per product.")

md("# 8 · Findings")
md("""
| # | Finding | Evidence (section) | Decision for the formula |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 5 | | | |
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "odc-hackathon", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print("cells:", len(cells))
