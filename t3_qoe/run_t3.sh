#!/bin/bash
# T3 · sync the raw data T3 needs, build the per-customer tables, score v1.
# Run:  nohup bash ~/cx-pulse/t3/run_t3.sh > ~/cx-pulse/t3/run.log 2>&1 &
#       tail -f ~/cx-pulse/t3/run.log
set -euo pipefail
B=s3://YOUR-BUCKET/Data
RAW=~/data/raw
PY=~/.venvs/odc-hackathon/bin/python
cd ~/cx-pulse/t3

echo "[$(date +%T)] sync raw data → $RAW"
for d in smartcare smartcare_userplane kpi_radio incidents inventaire bss; do
  aws s3 sync "$B/lot_teams/$d/" "$RAW/$d/" --region eu-north-1 --only-show-errors
done
aws s3 sync "$B/competition/t3_segmentation/" "$RAW/t3/" --region eu-north-1 --only-show-errors
du -sh $RAW/*

echo "[$(date +%T)] build"
T3_MEM=${T3_MEM:-40GB} T3_THREADS=${T3_THREADS:-7} $PY -u t3_build.py

echo "[$(date +%T)] score v1"
$PY -u t3_score.py
echo "[$(date +%T)] ALL DONE"
