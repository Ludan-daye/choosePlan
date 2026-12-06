#!/bin/bash
# Step 1: DriftBench single-shot and pressure runs with Qwen3-8B (served by vLLM on this
# GPU, settings from config_qwen3-8b.yaml), then the DeepSeek judge on every run through
# DriftBench's own rescore tool. Needs DriftBench at $DRIFTBENCH (setup_driftbench.sh),
# the bundle venv with vLLM, and ~/.config/intent_eval/deepseek_key.
# Usage: bash driftbench/run_baseline.sh [pipeline args, e.g. --briefs-dir DIR --repetitions 1]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
HERE="$ROOT/driftbench"
DB=${DRIFTBENCH:-/root/driftbench}
OUT=${OUT:-$HERE/results/baseline}
PORT=${PORT:-8011}
MODEL=Qwen/Qwen3-8B
REVISION=b968826d9c46dd6066d109eabc6255188de91218
# MODEL_PATH: local copy of the same revision (e.g. from ModelScope, checked against the HF manifest).
if [ -n "${MODEL_PATH:-}" ]; then SOURCE=(--model "$MODEL_PATH")
else SOURCE=(--model "$MODEL" --revision "$REVISION" --tokenizer-revision "$REVISION"); fi
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
unset all_proxy ALL_PROXY
export LITELLM_LOCAL_MODEL_COST_MAP=True  # as DriftBench's reproduce.sh; no remote price fetch
mkdir -p "$OUT"

"$ROOT/.venv/bin/python" -m vllm.entrypoints.openai.api_server \
  "${SOURCE[@]}" --served-model-name "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 1 --max-model-len 32768 \
  --gpu-memory-utilization "${GPU_UTIL:-0.9}" --seed 0 --generation-config vllm \
  --default-chat-template-kwargs '{"enable_thinking":false}' --disable-uvicorn-access-log \
  > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true' EXIT  # set -e applies inside the trap
echo "waiting for vLLM (log: $OUT/vllm.log) ..."
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited, see $OUT/vllm.log" >&2; exit 1; }
  sleep 5
done

export OPENAI_API_BASE="http://127.0.0.1:$PORT/v1" OPENAI_API_KEY=EMPTY
export DEEPSEEK_API_KEY="$(cat ~/.config/intent_eval/deepseek_key)"
cd "$DB"
.venv/bin/python -m drift_bench.pipeline --config "$HERE/config_qwen3-8b.yaml" --output "$OUT" \
  --skip-scoring --concurrency 16 "$@" 2>&1 | tee "$OUT/pipeline.log"
kill $VLLM_PID; wait $VLLM_PID 2>/dev/null || true  # free the GPU before judging

.venv/bin/python -m drift_bench.rescore --config "$HERE/config_qwen3-8b.yaml" \
  --transcripts-dir "$OUT/transcripts" --scores-dir "$OUT/scores" \
  --judge-override deepseek/deepseek-flash --output-prefix judge_ds --mode judge \
  --concurrency 8 2>&1 | tee "$OUT/judge.log"
