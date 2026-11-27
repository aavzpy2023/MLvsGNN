#!/usr/bin/env bash
# Resume of the 2026-11-11 full re-run after step 21 aborted on 2026-11-21 (a joblib pool cannot be created inside the
# spawned child of qsartools.parallel; only the chemprop training is isolated now). Same environment as
# launch_rerun.sh; run.txt is appended, not rewritten.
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
    echo "resumed           : $(date -Is) --from 21 (HEAD $(git rev-parse --short HEAD))"
    echo "  code change since launch: step 21 isolates only the chemprop training in a child process, and"
    echo "  qsartools/parallel.run_tasks documents why; diff in provenance/step21_fix.diff. No other step is touched,"
    echo "  and step 21 had produced no output before this change."
    echo "  MACROS.md backed up to provenance/MACROS.md.before_resume21 (step 11 writes it to the project root even"
    echo "  when MLGNN_OUT_DIR is set)."
} >> "$OUT/provenance/run.txt"
git diff -- scripts/21_generalization_holdout.py scripts/qsartools/parallel.py > "$OUT/provenance/step21_fix.diff"
$PY -u run_pipeline.py --strict --from 21 2>&1 | tee "$OUT/provenance/master_resume21.log"
echo "EXIT=${PIPESTATUS[0]} finished $(date -Is)" | tee -a "$OUT/provenance/run.txt"
