#!/usr/bin/env bash
# Resume of the 2026-11-11 full re-run after step 19 stopped on a worker SIGILL (dmpnn_rdkit fold 18 crashed 3 times;
# the other 99 tasks are in the checkpoint). Same environment as launch_rerun.sh; run.txt is appended, not rewritten.
set -u
ROOT=/home/andrey/Projects/__GITHUB__aavzpy2023/analysispaperKarimova2025
OUT=$ROOT/rerun_20261111
cd "$ROOT" || exit 1
export MLGNN_OUT_DIR=$OUT
export MLGNN_SENS_DIR=$OUT/sensitivity
export MLGNN_SCAFFOLD_DIR=$OUT/scaffold
export MLGNN_GEN_HOLDOUT_DIR=$OUT/generalization_holdout
export MLGNN_TF_PYTHON=/home/andrey/anaconda3/envs/karimova_repro/bin/python
PY=/home/andrey/anaconda3/envs/mlvsgnn_repro/bin/python
echo "resumed           : $(date -Is) --from 19 (HEAD $(git rev-parse --short HEAD), tracked diff unchanged since launch)" >> "$OUT/provenance/run.txt"
$PY -u run_pipeline.py --strict --from 19 2>&1 | tee "$OUT/provenance/master_resume19.log"
echo "EXIT=${PIPESTATUS[0]} finished $(date -Is)" | tee -a "$OUT/provenance/run.txt"
