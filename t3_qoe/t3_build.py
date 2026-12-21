"""T3 · build per-customer tables from the raw files (run once, ~15-30 min).

Reads ~/data/raw (copy of s3://.../Data/lot_teams) and writes ~/cx-pulse/t3/out/*.parquet.
Session counts are split into bon / dégradé / mauvais with the guide's thresholds (§8),
so the notebook can compute any mark = 100 × (bon + 0.5 × dégradé) / eligible.
"""
import time
from pathlib import Path

import duckdb

import os
RAW = Path(os.environ.get("T3_RAW", Path.home() / "data" / "raw"))
OUT = Path.home() / "cx-pulse" / "t3" / "out"
OUT.mkdir(parents=True, exist_ok=True)
WIN = ("2026-11-12", "2026-12-10")          # QoE window (voice starts 12/11, sessions end 10/12)

con = duckdb.connect()
MEM, THREADS = os.environ.get("T3_MEM", "5GB"), os.environ.get("T3_THREADS", "3")
(Path.home() / "data" / "tmp").mkdir(parents=True, exist_ok=True)
con.sql(f"SET threads={THREADS}; SET memory_limit='{MEM}'; SET temp_directory='{Path.home()}/data/tmp'; SET preserve_insertion_order=false")
T0 = time.time()


def step(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def save(sql, name):
    if (OUT / name).exists():
        step(f"{name}: exists, skipped")
        return
    tmp = OUT / (name + ".tmp")
    con.sql(f"COPY ({sql}) TO '{tmp}' (FORMAT parquet)")
    tmp.rename(OUT / name)
    n = con.sql(f"SELECT count(*) FROM '{OUT / name}'").fetchone()[0]
    step(f"{name}: {n:,} rows")


# ── customers ────────────────────────────────────────────────────────────────
con.sql(f"CREATE TABLE cust AS SELECT * FROM read_csv('{RAW}/t3/customers.csv')")
save("SELECT * FROM cust", "customers.parquet")

# ── user plane (mobile, maxbox) ──────────────────────────────────────────────
VARCHAR_COLS = ["get_requests", "get_success", "post_requests", "post_success", "page_response_delay_ms",
                "page_browsing_delay_ms", "initial_buffer_delay_ms", "stall_count", "stall_duration_ms",
                "low_def_duration_ms", "interactive_delay_ms", "call_duration_s", "ul_voip_quality",
                "dl_voip_quality", "dns_response_code", "streaming_success", "streaming_disconnect"]
TYPES = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in VARCHAR_COLS) + "}"


def up_files(prod):
    return f"read_csv('{RAW}/smartcare_userplane/{prod}/*.csv.gz', types={TYPES}, union_by_name=true)"


for prod in ["mobile", "maxbox"]:
    src = up_files(prod)
    # reference throughput per RAT = median over eligible sessions (≥ 100 KB), from 2 days
    days = sorted((RAW / "smartcare_userplane" / prod).glob("*.csv.gz"))
    sample = ", ".join(f"'{d}'" for d in [days[0], days[len(days) // 2]])
    if (OUT / f"up_{prod}_mdrc.parquet").exists():
        step(f"up_{prod}_mdrc.parquet: exists, skipped")
        continue
    ref = con.sql(f"""
        SELECT rat, quantile_cont(dl_thr_kbps, 0.5) AS ref_kbps, count(*) AS n
        FROM read_csv([{sample}], types={TYPES}, union_by_name=true)
        WHERE dl_traffic_kb >= 100 AND dl_thr_kbps > 0 AND roaming = 'Local'
        GROUP BY rat""").df()
    ref.to_csv(OUT / f"thr_ref_{prod}.csv", index=False)
    step(f"{prod} reference throughput per rat: {dict(zip(ref.rat, ref.ref_kbps.round(0)))}")
    ref_case = "CASE rat " + " ".join(f"WHEN '{r}' THEN {v}" for r, v in zip(ref.rat, ref.ref_kbps)) + " END"

    save(f"""
    WITH s AS (
        SELECT msisdn, start_time::DATE AS day, coalesce(rat, 'NA') AS rat, coalesce(cell, 'NA') AS cell,
               xdr_type, l4_protocol,
               hour(start_time) AS hr,
               greatest(epoch_ms(end_time) - epoch_ms(start_time), 0) AS dur_ms,
               coalesce(dl_traffic_kb, 0) + coalesce(ul_traffic_kb, 0) AS kb,
               CASE WHEN l4_protocol = 'TCP' AND dl_rtt_us > 0 THEN dl_rtt_us / 1000.0 END AS rtt_ms,
               CASE WHEN dl_traffic_kb >= 100 AND dl_thr_kbps > 0 THEN dl_thr_kbps / ({ref_case}) END AS thr_ratio,
               CASE WHEN dl_traffic_kb >= 100 AND dl_thr_kbps > 0 THEN dl_thr_kbps END AS thr,
               least(greatest(dl_tcp_retrans_pct, 0), 100) AS rt,
               least(greatest(dl_packet_loss_pct, 0), 100) AS loss,
               CASE WHEN l4_protocol = 'UDP' THEN dl_jitter_ms END AS jit,
               page_browsing_status AS pbs,
               failure_cause AS http,
               nullif(dns_response_code, '') AS dns,
               TRY_CAST(dns_delay_ms AS DOUBLE) AS dns_ms,   -- text in some files (crash of 13/12)
               TRY_CAST(page_response_delay_ms AS DOUBLE) AS prd,
               TRY_CAST(stall_count AS DOUBLE) AS stalls,
               TRY_CAST(stall_duration_ms AS DOUBLE) AS stall_ms,
               TRY_CAST(interactive_delay_ms AS DOUBLE) AS im_ms,
               TRY_CAST(dl_voip_quality AS DOUBLE) AS vq
        FROM {src}
        WHERE roaming = 'Local' AND msisdn IN (SELECT msisdn FROM cust)
    )
    SELECT msisdn, day, rat, cell,
        count(*) AS n, sum(kb) / 1024 AS mb, sum(dur_ms) / 1000 AS dur_s,
        bit_or(1::BIGINT << hr) AS hours_mask,
        count(*) FILTER (xdr_type = 'WEB') AS n_web, count(*) FILTER (xdr_type = 'IM') AS n_im,
        count(*) FILTER (xdr_type = 'Streaming') AS n_str, count(*) FILTER (xdr_type = 'VoIP') AS n_voip,
        -- latency (TCP RTT, ms): ≤ 50 · 50–100 · > 100
        count(rtt_ms) AS rtt_n, count(*) FILTER (rtt_ms <= 50) AS rtt_good,
        count(*) FILTER (rtt_ms > 50 AND rtt_ms <= 100) AS rtt_deg, count(*) FILTER (rtt_ms > 100) AS rtt_bad,
        sum(ln(rtt_ms + 1)) AS rtt_logsum,
        -- throughput vs RAT reference: ≥ 80 % · 50–80 % · < 50 %
        count(thr_ratio) AS thr_n, count(*) FILTER (thr_ratio >= 0.8) AS thr_good,
        count(*) FILTER (thr_ratio >= 0.5 AND thr_ratio < 0.8) AS thr_deg, count(*) FILTER (thr_ratio < 0.5) AS thr_bad,
        sum(ln(thr + 1)) AS thr_logsum,
        -- cuts: retransmission > 10 % or loss > 2 %
        count(rt) AS rt_n, sum(rt) AS rt_sum, count(*) FILTER (rt > 10) AS rt_bad,
        sum(loss) AS loss_sum, count(*) FILTER (loss > 2) AS loss_bad,
        count(*) FILTER (rt > 10 OR loss > 2) AS cut_bad,
        count(jit) AS jit_n, sum(jit) AS jit_sum, count(*) FILTER (jit > 30) AS jit_bad,
        -- web
        count(pbs) AS page_n, count(*) FILTER (pbs = 'Failure') AS page_fail,
        count(http) AS http_n, count(*) FILTER (left(http, 1) IN ('4', '5')) AS http_err,
        count(dns) AS dns_n, count(*) FILTER (dns <> '0') AS dns_fail,
        sum(dns_ms) FILTER (dns IS NOT NULL) AS dns_ms_sum, count(*) FILTER (dns_ms > 200) AS dns_slow,
        count(*) FILTER (prd > 0) AS prd_n, sum(ln(prd + 1)) FILTER (prd > 0) AS prd_logsum,
        count(*) FILTER (prd > 3000) AS prd_slow,
        -- streaming: stall share of play time ≤ 0.5 % · 0.5–2 % · > 2 %
        count(stalls) AS str_n, count(*) FILTER (stalls > 0) AS str_stalled,
        sum(stall_ms) AS stall_ms_sum, sum(dur_ms) FILTER (stalls IS NOT NULL) AS str_ms_sum,
        count(*) FILTER (stalls IS NOT NULL AND dur_ms > 0 AND stall_ms / dur_ms <= 0.005) AS str_good,
        count(*) FILTER (stalls IS NOT NULL AND dur_ms > 0 AND stall_ms / dur_ms > 0.005 AND stall_ms / dur_ms <= 0.02) AS str_deg,
        count(*) FILTER (stalls IS NOT NULL AND dur_ms > 0 AND stall_ms / dur_ms > 0.02) AS str_bad,
        -- instant messaging delay: ≤ 200 ms · 200–1000 · > 1000
        count(im_ms) AS im_n, count(*) FILTER (im_ms <= 200) AS im_good,
        count(*) FILTER (im_ms > 200 AND im_ms <= 1000) AS im_deg, count(*) FILTER (im_ms > 1000) AS im_bad,
        sum(ln(im_ms + 1)) AS im_logsum,
        -- VoIP quality (index 100–500 = MOS × 100): ≥ 4 · 3.6–4 · < 3.6
        count(vq) AS vq_n, sum(vq) AS vq_sum, count(*) FILTER (vq >= 400) AS vq_good,
        count(*) FILTER (vq >= 360 AND vq < 400) AS vq_deg, count(*) FILTER (vq < 360) AS vq_bad
    FROM s GROUP BY ALL""", f"up_{prod}_mdrc.parquet")

    # product check: msisdns of this file family by T3 product
    chk = con.sql(f"""SELECT c.product, count(DISTINCT u.msisdn) FROM '{OUT}/up_{prod}_mdrc.parquet' u
                      JOIN cust c USING (msisdn) GROUP BY 1""").fetchall()
    step(f"up_{prod} customers by T3 product: {chk}")

# ── voice CDR ────────────────────────────────────────────────────────────────
VOICE = f"read_csv('{RAW}/smartcare/smartcare_voix_cdr.csv')"
save(f"""
WITH v AS (
    SELECT msisdn, start_time::DATE AS day, coalesce(initial_access_type, 'NA') AS tech,
           coalesce(initial_cell, 'NA') AS cell, hour(start_time) AS hr, direction, connection_status AS cs,
           release_direction AS rd, TRY_CAST(alerting_time_ms AS DOUBLE) AS al, TRY_CAST(answer_time_ms AS DOUBLE) AS an,
           TRY_CAST(end_time_ms AS DOUBLE) AS en,
           wireless_drop_cause AS wdc
    FROM {VOICE} WHERE msisdn IN (SELECT msisdn FROM cust)
)
SELECT msisdn, day, tech, cell,
    count(*) AS calls, count(*) FILTER (direction = 'MO') AS mo, count(*) FILTER (direction = 'MT') AS mt,
    bit_or(1::BIGINT << hr) AS hours_mask,
    count(*) FILTER (cs IN ('success', 'failure')) AS elig, count(*) FILTER (cs = 'success') AS ok,
    count(*) FILTER (cs = 'failure') AS fail, count(*) FILTER (cs = 'user_failure') AS user_fail,
    count(*) FILTER (cs = 'failure' AND rd = 'intelligent') AS fail_net,
    -- setup delay (MO, connected): ≤ 3 s · 3–6 s · > 6 s
    count(*) FILTER (direction = 'MO' AND cs = 'success' AND al IS NOT NULL) AS setup_n,
    count(*) FILTER (direction = 'MO' AND cs = 'success' AND al <= 3000) AS setup_good,
    count(*) FILTER (direction = 'MO' AND cs = 'success' AND al > 3000 AND al <= 6000) AS setup_deg,
    count(*) FILTER (direction = 'MO' AND cs = 'success' AND al > 6000) AS setup_bad,
    sum(al) FILTER (direction = 'MO' AND cs = 'success') AS setup_ms_sum,
    -- drops of connected calls
    count(*) FILTER (cs = 'success' AND wdc IS NOT NULL) AS drop_radio,
    count(*) FILTER (cs = 'success' AND rd = 'intelligent') AS rel_net,
    count(*) FILTER (an IS NOT NULL) AS answered, sum(greatest(en - an, 0)) FILTER (an IS NOT NULL) / 1000 AS talk_s,
    count(*) FILTER (an IS NOT NULL AND en - an < 10000) AS short_calls
FROM v GROUP BY ALL""", "voice_mdtc.parquet")

save(f"""SELECT release_cause_id, release_phase_id, connection_status, release_direction,
                (wireless_drop_cause IS NOT NULL) AS radio_drop, count(*) AS n
         FROM {VOICE} GROUP BY ALL""", "voice_release_causes.parquet")
save(f"SELECT * FROM read_csv('{RAW}/smartcare/smartcare_voix_dictionnaire.csv')", "voice_dictionary.parquet")

# ── cell KPIs over the QoE window ────────────────────────────────────────────
for tech in ["2g", "3g", "4g", "5g"]:
    f = f"read_csv('{RAW}/kpi_radio/kpi_radio_{tech}_daily.csv')"
    cols = con.sql(f"DESCRIBE SELECT * FROM {f}").fetchall()
    num = [c for c, t, *_ in cols if t in ("DOUBLE", "BIGINT", "INTEGER") and c != "integrity_pct"]
    aggs = ", ".join(f"avg({c}) AS {c}" for c in num)
    save(f"""SELECT cell, '{tech.upper()}' AS techno, count(*) AS kpi_days, avg(integrity_pct) AS integrity_pct, {aggs}
             FROM {f} WHERE date BETWEEN '{WIN[0]}' AND '{WIN[1]}' GROUP BY cell""", f"kpi_{tech}_window.parquet")

# ── incidents touching each site during the window ───────────────────────────
save(f"""
SELECT s.site_code, i.famille, i.criticite, count(DISTINCT i.incident_id) AS incidents,
       sum(date_diff('minute', greatest(s.date_debut, TIMESTAMP '{WIN[0]}'),
                     least(coalesce(s.date_fin, TIMESTAMP '{WIN[1]} 23:59'), TIMESTAMP '{WIN[1]} 23:59'))) AS minutes
FROM read_csv('{RAW}/incidents/incidents_sites_2026.csv') s
JOIN read_csv('{RAW}/incidents/incidents_2026.csv') i USING (incident_id)
WHERE s.date_debut <= TIMESTAMP '{WIN[1]} 23:59' AND coalesce(s.date_fin, TIMESTAMP '{WIN[1]} 23:59') >= TIMESTAMP '{WIN[0]}'
GROUP BY ALL""", "site_incidents_window.parquet")

# ── BSS history of the T3 customers ──────────────────────────────────────────
save(f"""
SELECT b.*, c.product FROM read_csv(['{RAW}/bss/bss_mobile_2026.csv', '{RAW}/bss/bss_maxbox_2026.csv'],
                                    union_by_name=true, all_varchar=true) b
JOIN cust c USING (msisdn)""", "bss_t3.parquet")

# ── join checks (aggregates only) ────────────────────────────────────────────
inv = f"read_csv('{RAW}/inventaire/inventaire_cellules.csv')"
for name, q in {
    "up cells in inventory": f"SELECT avg((cell IN (SELECT cell_name FROM {inv}))::int) FROM (SELECT DISTINCT cell FROM read_parquet('{OUT}/up_*_mdrc.parquet'))",
    "voice cells in inventory": f"SELECT avg((cell IN (SELECT cell_name FROM {inv}))::int) FROM (SELECT DISTINCT cell FROM '{OUT}/voice_mdtc.parquet')",
    "up cells in KPI files": f"SELECT avg((cell IN (SELECT cell FROM read_parquet('{OUT}/kpi_*_window.parquet')))::int) FROM (SELECT DISTINCT cell FROM read_parquet('{OUT}/up_*_mdrc.parquet'))",
    "voice cells in KPI files": f"SELECT avg((cell IN (SELECT cell FROM read_parquet('{OUT}/kpi_*_window.parquet')))::int) FROM (SELECT DISTINCT cell FROM '{OUT}/voice_mdtc.parquet')",
}.items():
    step(f"{name}: {con.sql(q).fetchone()[0]:.1%} of distinct cells")
step("DONE")
con.close()
