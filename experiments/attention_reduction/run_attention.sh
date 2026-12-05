#!/bin/bash
# Step 2: regenerate the final answer with the discussion span down-weighted.
# Needs the base run from step 1 and a free GPU (run_base.sh stops vLLM when it exits).
# Order: main arm first, controls after; each arm has its own output file and resumes if rerun.
# Usage: bash attention_reduction/run_attention.sh [--limit 5]   (extra args go to every arm)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
BASE="$ROOT/intent_eval/runs/qwen3-8b_math${RUN_SUFFIX:-}/multi/full.jsonl"
OUT="$ROOT/results/attention${RUN_SUFFIX:-}"
WEIGHTS=(${WEIGHTS:-1 0.3 0.1 0})
SOURCE=()
[ -n "${MODEL_PATH:-}" ] && SOURCE=(--model "$MODEL_PATH" --revision "")  # local copy of the pinned revision
test -s "$BASE" || { echo "missing base run $BASE (run run_base.sh first)" >&2; exit 1; }
mkdir -p "$OUT"

PARALLEL=${PARALLEL:-1}  # arms run as separate processes; each Qwen3-8B process needs ~18 GB of GPU memory

arm() {  # name, then regenerate_final.py args
  local name=$1; shift
  echo "=== $name"
  "$PY" "$ROOT/attention_reduction/regenerate_final.py" --intent-root "$ROOT/intent_eval" --run "$BASE" \
    --weights "${WEIGHTS[@]}" "${SOURCE[@]}" --output "$OUT/$name.jsonl" "$@" >> "$OUT/$name.log" 2>&1
  echo "=== $name exited $?"
}

ARMS=(
  "discussed_event --conditions discussed --span-mode event"  # main: proposal rejected
  "revision_event --conditions revision --span-mode event"    # proposal accepted: should get worse
  "clean_random --conditions clean --span-mode random"        # same-length random span: should not help
  "neutral_event --conditions neutral --span-mode event"      # discussion without an alternative value
)
for spec in "${ARMS[@]}"; do
  arm $spec "$@" || true &
  sleep 60  # stagger model loading (the host has little RAM)
  while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n || true; done
done
wait

"$PY" "$ROOT/attention_reduction/summarize.py" "$OUT"/*.jsonl | tee "$OUT/summary.txt"
