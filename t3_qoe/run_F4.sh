#!/bin/bash
# T3 · rebuild the final score out/submission_t3_F4.csv (see README_T3.md §9).
# Full:   nohup bash ~/cx-pulse/t3/run_F4.sh > ~/cx-pulse/t3/archive/logs/run_F4.log 2>&1 &
# Quick:  bash ~/cx-pulse/t3/run_F4.sh --tail      (steps 10–11 only, tables already built)
set -euo pipefail
PY=~/.venvs/odc-hackathon/bin/python
cd ~/cx-pulse/t3
step() { echo "[$(date +%T)] $1"; $PY -u "$1"; }

if [ "${1:-}" != "--tail" ]; then
  bash run_t3.sh            # 1–2  sync raw data, build per-customer tables, §8 QoE → t3_v1_detail
  step t3_final.py          # 3    t3_final_detail (used by probe7)
  step t3_probe7.py         # 4    x3 (data on 2G/3G), x5 (call success + no drop)
  step t3_probe8.py         # 5    e2, e5 (days since last call)
  step t3_probe9.py         # 6    nov2–nov4 (December timing)
  step t3_probe10.py        # 7    tm1–tm3 (quiet days, longest gap, November failed calls)
  step t3_combo10.py        # 8–9  loads t3_combo → combo2 → combo4 (BSS indicators, ladder) → jn3
fi
step t3_pillars.py          # 10   pillars A–D → t3_pillars.parquet
step t3_scorecard2.py       # 11   weights ∝ r² → submission_t3_F4.csv
md5sum out/submission_t3_F4.csv
