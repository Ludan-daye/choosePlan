#!/bin/bash
# Step 3: re-run the dialogue from the decision turn with the proposal span down-weighted.
# Every (condition, weight) pair is its own process and output file; at most PARALLEL run at once.
# Needs the base run from step 1. Usage: bash attention_reduction/run_dialogue.sh [--limit 5]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
BASE="$ROOT/intent_eval/runs/qwen3-8b_math${RUN_SUFFIX:-}/multi/full.jsonl"
OUT="$ROOT/results/dialogue${RUN_SUFFIX:-}"
CONDITIONS=(${CONDITIONS:-discussed revision})
WEIGHTS=(${WEIGHTS:-1 0.1 0})
PARALLEL=${PARALLEL:-3}  # each Qwen3-8B process needs ~20 GB of GPU memory
SOURCE=()
[ -n "${MODEL_PATH:-}" ] && SOURCE=(--model "$MODEL_PATH" --revision "")  # local copy of the pinned revision
test -s "$BASE" || { echo "missing base run $BASE (run run_base.sh first)" >&2; exit 1; }
mkdir -p "$OUT"

for condition in "${CONDITIONS[@]}"; do
  for w in "${WEIGHTS[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n || true; done
    "$PY" "$ROOT/attention_reduction/regenerate_dialogue.py" --intent-root "$ROOT/intent_eval" --run "$BASE" \
      --conditions "$condition" --weights "$w" "${SOURCE[@]}" --output "$OUT/${condition}_w$w.jsonl" "$@" \
      > "$OUT/${condition}_w$w.log" 2>&1 &
    sleep 60  # stagger model loading (the host has little RAM)
  done
done
wait

"$PY" "$ROOT/attention_reduction/summarize.py" "$OUT"/*.jsonl | tee "$OUT/summary.txt"
