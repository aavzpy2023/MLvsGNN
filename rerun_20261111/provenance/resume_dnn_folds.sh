#!/usr/bin/env bash
# Third leg of the re-run. Steps 17 and SC17 had scored the PUBLISHED folds (859 compounds) instead of this run's
# (827): scripts/tf/17_dnn_nested_cv.py read the fold table from ROOT/results, ignoring MLGNN_OUT_DIR. The fold table
# is now resolved against the run's main output folder, which run_pipeline passes to variant steps as
# MLGNN_MAIN_OUT_DIR. The stale outputs are in provenance/stale_step17_prefix_folds/.
# Re-runs 17 and SC17 (the DNN nested CVs), then everything downstream of them: 18, 13, the figures and 11.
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
    echo "resumed           : $(date -Is) --only 17 18 SC17 13 figures 11 (HEAD $(git rev-parse --short HEAD))"
    echo "  reason: steps 17 and SC17 had scored the published folds (859 cpds) because the fold table was read from"
    echo "  ROOT/results. Fixed by MLGNN_MAIN_OUT_DIR; stale outputs moved to provenance/stale_step17_prefix_folds/."
    echo "  Diff in provenance/dnn_folds_fix.diff."
} >> "$OUT/provenance/run.txt"
git diff -- run_pipeline.py scripts/tf/17_dnn_nested_cv.py > "$OUT/provenance/dnn_folds_fix.diff"
$PY -u run_pipeline.py --strict --only 17 18 SC17 13 figures 11 2>&1 | tee -a "$OUT/provenance/master_resume_dnn.log"
echo "EXIT=${PIPESTATUS[0]} finished $(date -Is)" | tee -a "$OUT/provenance/run.txt"
