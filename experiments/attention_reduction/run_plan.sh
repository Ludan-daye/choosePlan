#!/bin/bash
# Step 4: append a correct plan to the last user message, then down-weight the proposal
# ("event") or the whole discussion before the plan ("history"). One process per job.
# Needs the base run from step 1. Usage: bash attention_reduction/run_plan.sh [--limit 5]
# PLAN_STYLES: full, key, named (see regenerate_with_plan.py); results/plan for full,
# results/plan_<style> otherwise. WEIGHT_GROUPS: one job per condition and group, each
# "weights:span modes"; the default runs every weight in one job per condition.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
BASE="$ROOT/intent_eval/runs/qwen3-8b_math${RUN_SUFFIX:-}/multi/full.jsonl"
STYLES=(${PLAN_STYLES:-full})
CONDITIONS=(${CONDITIONS:-discussed revision clean})
WEIGHT_GROUPS=(${WEIGHT_GROUPS:-1,0.1,0:event,history})
PARALLEL=${PARALLEL:-3}  # each Qwen3-8B process needs ~20 GB of GPU memory
SOURCE=()
[ -n "${MODEL_PATH:-}" ] && SOURCE=(--model "$MODEL_PATH" --revision "")  # local copy of the pinned revision
test -s "$BASE" || { echo "missing base run $BASE (run run_base.sh first)" >&2; exit 1; }

out_dir() { if [ "$1" = full ]; then echo "$ROOT/results/plan${RUN_SUFFIX:-}"; else echo "$ROOT/results/plan_$1${RUN_SUFFIX:-}"; fi; }

for group in "${WEIGHT_GROUPS[@]}"; do  # groups outer, so every w = 1 job starts first
  weights=${group%%:*}
  modes=${group#*:}
  for style in "${STYLES[@]}"; do
    out=$(out_dir "$style")
    mkdir -p "$out"
    for condition in "${CONDITIONS[@]}"; do
      name=$condition
      [ ${#WEIGHT_GROUPS[@]} -gt 1 ] && name="${condition}_w${weights//,/_}"
      while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n || true; done
      "$PY" "$ROOT/attention_reduction/regenerate_with_plan.py" --intent-root "$ROOT/intent_eval" --run "$BASE" \
        --plan-style "$style" --conditions "$condition" --weights ${weights//,/ } --span-modes ${modes//,/ } \
        "${SOURCE[@]}" --output "$out/$name.jsonl" "$@" > "$out/$name.log" 2>&1 &
      sleep 60  # stagger model loading (the host has little RAM)
    done
  done
done
wait

for style in "${STYLES[@]}"; do
  out=$(out_dir "$style")
  "$PY" "$ROOT/attention_reduction/summarize.py" "$out"/*.jsonl | tee "$out/summary.txt"
done
