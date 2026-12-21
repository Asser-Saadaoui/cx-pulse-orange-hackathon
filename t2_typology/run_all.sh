#!/bin/bash
# Reproduce the final T2 submission (submission_t2_v11.csv). Logs and outputs go to ~/cx-pulse/out/.
set -euo pipefail
cd "$(dirname "$0")"
OUT=~/cx-pulse/out
mkdir -p "$OUT"
PY=${PYTHON:-python}

echo "[1/4] lot_teams features";  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
                                  --output "$OUT/01_eda_t2_lot.done.ipynb" 01_eda_t2_lot.ipynb
echo "[2/4] v5";                  $PY -u 02_t2_v5.py      > "$OUT/t2_v5.log"  2>&1
echo "[3/4] v6";                  $PY -u 03_t2_v6.py all  > "$OUT/t2_v6.log"  2>&1
echo "[4/4] v11 (final)";         $PY -u 04_t2_v11.py     > "$OUT/t2_v11.log" 2>&1
echo "done: $OUT/submission_t2_v11.csv"
