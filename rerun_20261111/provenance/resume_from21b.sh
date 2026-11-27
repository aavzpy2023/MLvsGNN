#!/usr/bin/env bash
# Second leg of the step-21 resume. The first leg scored CHEMBL2835_Ki and was then stopped on purpose, to pick up
# max_attempts=8 for the chemprop training: the illegal instruction hits in the first seconds and often twice in a
# row, so 3 attempts would have aborted the cohort with high probability. Appends to the same master log.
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
{
    echo "resumed           : $(date -Is) --from 21, second leg (HEAD $(git rev-parse --short HEAD))"
    echo "  step 21 now allows 8 attempts for the chemprop training (two SIGILLs in a row were observed on the first"
    echo "  target); CHEMBL2835_Ki is already in the checkpoint and is skipped. Diff in provenance/step21_fix.diff."
} >> "$OUT/provenance/run.txt"
git diff -- scripts/21_generalization_holdout.py scripts/qsartools/parallel.py > "$OUT/provenance/step21_fix.diff"
$PY -u run_pipeline.py --strict --from 21 2>&1 | tee -a "$OUT/provenance/master_resume21.log"
echo "EXIT=${PIPESTATUS[0]} finished $(date -Is)" | tee -a "$OUT/provenance/run.txt"
