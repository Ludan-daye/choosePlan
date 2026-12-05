#!/bin/bash
# choosePlan repro of Intent-Eval with DeepSeek API (assistant + user simulator).
# Usage: ./run_deepseek.sh <mode: single|multi> <output-root> [extra args...]
set -euo pipefail
cd "$(dirname "$0")"
export DYNAMIC_LIC_API_KEY="$(cat ~/.config/intent_eval/deepseek_key)"
unset all_proxy ALL_PROXY  # httpx needs socksio for socks; the http proxy works
export INTENT_OPENAI_EXTRA_BODY='{"thinking": {"type": "disabled"}}'
MODEL="${MODEL:-deepseek-flash}"
mode="$1"; out="$2"; shift 2
args=(--mode "$mode" --model "$MODEL" --api-mode openai --base-url https://api.deepseek.com
      --python "$PWD/.venv/bin/python" --output-root "$out")
if [ "$mode" != single ]; then
  args+=(--user-base-url https://api.deepseek.com --user-model "$MODEL" --user-api-mode openai)
fi
exec .venv/bin/python scripts/run_evaluation.py "${args[@]}" "$@"
