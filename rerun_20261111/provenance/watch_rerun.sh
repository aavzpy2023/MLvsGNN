#!/usr/bin/env bash
# Durable progress watcher for the 2026-11-11 re-run. It lives in the tmux session, not in an SSH session, so it keeps
# recording while the laptop is disconnected. Appends one timestamped line per step boundary, worker crash or failure
# to provenance/status.log, which is the timeline to read after reconnecting.
set -u
ROOT=/home/andrey/Projects/__GITHUB__aavzpy2023/analysispaperKarimova2025
# Every resume writes its own master log, and tail -F takes them all, including ones that do not exist yet.
LOGS=("$ROOT"/rerun_20261111/provenance/master_resume19.log "$ROOT"/rerun_20261111/provenance/master_resume21.log
      "$ROOT"/rerun_20261111/provenance/master_resume_dnn.log)
OUT=$ROOT/rerun_20261111/provenance/status.log

echo "$(date -Is) [watcher] started, following ${#LOGS[@]} master log(s)" >> "$OUT"
# Appends, never truncates: the timeline of earlier watcher runs is part of the record.
tail -n0 -F "${LOGS[@]}" 2>/dev/null \
    | grep -E --line-buffered "=== END LOG|Executing [0-9SC.]+:|FATAL|Traceback|run_tasks\]|Killed|EXIT=|Fold [0-9]+/25" \
    | while IFS= read -r line; do
          echo "$(date -Is) $line" >> "$OUT"
      done
