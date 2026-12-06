#!/bin/bash
# Step 1: reproduce the Intent-Eval effect on Qwen3-8B (math, 4 conditions, 412 dialogues).
# Assistant = Qwen3-8B served by vLLM on this GPU (same flags as Intent-Eval's serve_model.py);
# User Simulator = DeepSeek API (deepseek-flash, thinking off), as in our DeepSeek run.
# Usage: bash attention_reduction/run_base.sh [--limit 2]     (extra args go to run_evaluation.py)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
MODEL=Qwen/Qwen3-8B
REVISION=b968826d9c46dd6066d109eabc6255188de91218
PORT=8000
OUT=runs/qwen3-8b_math${RUN_SUFFIX:-}
# MODEL_PATH: local copy of the same revision (e.g. from ModelScope, checked against the HF manifest).
if [ -n "${MODEL_PATH:-}" ]; then SOURCE=(--model "$MODEL_PATH")
else SOURCE=(--model "$MODEL" --revision "$REVISION" --tokenizer-revision "$REVISION"); fi
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
unset all_proxy ALL_PROXY  # httpx needs socksio for socks proxies

"$PY" -m vllm.entrypoints.openai.api_server \
  "${SOURCE[@]}" --served-model-name "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 1 --max-model-len 32768 \
  --gpu-memory-utilization 0.9 --seed 0 --generation-config vllm \
  --default-chat-template-kwargs '{"enable_thinking":false}' --disable-uvicorn-access-log \
  > "$ROOT/vllm_base.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true' EXIT  # set -e applies inside the trap
echo "waiting for vLLM (log: vllm_base.log) ..."
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited, see vllm_base.log" >&2; exit 1; }
  sleep 5
done

export INTENT_API_KEY=EMPTY
export INTENT_USER_API_KEY="$(cat ~/.config/intent_eval/deepseek_key)"
export INTENT_OPENAI_EXTRA_BODY='{"thinking": {"type": "disabled"}}'
cd "$ROOT/intent_eval"
"$PY" scripts/run_evaluation.py --mode multi --model "$MODEL" --base-url "http://127.0.0.1:$PORT" \
  --user-base-url https://api.deepseek.com --user-model deepseek-flash --user-api-mode openai \
  --python "$PY" --domains math --workers 16 --output-root "$OUT" "$@"
"$PY" "$ROOT/attention_reduction/summarize_base.py" "$OUT/multi/full.jsonl"
