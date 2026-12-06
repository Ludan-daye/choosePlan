#!/bin/bash
# Step 5: with no plan given, ask the model at the point of its final answer which version
# of the disputed condition is in effect (probe_conditions.py), judge the free restatements
# with DeepSeek, and cross the result with the base run's answers.
# Needs the base run from step 1 and ~/.config/intent_eval/deepseek_key.
# Usage: bash attention_reduction/run_probe.sh [--limit 5]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
BASE="$ROOT/intent_eval/runs/qwen3-8b_math${RUN_SUFFIX:-}/multi/full.jsonl"
OUT="$ROOT/results/probe${RUN_SUFFIX:-}"
CONDITIONS=(${CONDITIONS:-discussed revision})
SOURCE=()
[ -n "${MODEL_PATH:-}" ] && SOURCE=(--model "$MODEL_PATH" --revision "")  # local copy of the pinned revision
test -s "$BASE" || { echo "missing base run $BASE (run run_base.sh first)" >&2; exit 1; }
mkdir -p "$OUT"

files=()
for condition in "${CONDITIONS[@]}"; do
  "$PY" "$ROOT/attention_reduction/probe_conditions.py" --intent-root "$ROOT/intent_eval" --run "$BASE" \
    --conditions "$condition" "${SOURCE[@]}" --output "$OUT/$condition.jsonl" "$@" > "$OUT/$condition.log" 2>&1 &
  files+=("$OUT/$condition.jsonl")
  sleep 60  # stagger model loading (the host has little RAM)
done
wait

"$PY" "$ROOT/attention_reduction/judge_probe.py" "${files[@]}" --output "$OUT/judged.jsonl" > "$OUT/judge.log" 2>&1
"$PY" "$ROOT/attention_reduction/summarize_probe.py" "${files[@]}" "$OUT/judged.jsonl" | tee "$OUT/summary.txt"
