#!/bin/bash
# Step 0 on the GPU machine: Python env + Qwen3-8B weights.
# Run from the unpacked bundle root:  bash attention_reduction/setup_gpu.sh
# Mainland China: export HF_ENDPOINT=https://hf-mirror.com first (and a pip mirror if needed).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

if command -v python3.12 >/dev/null; then
  python3.12 -m venv "$ROOT/.venv"
elif command -v conda >/dev/null; then
  conda create -y -p "$ROOT/.conda" python=3.12
  "$ROOT/.conda/bin/python" -m venv "$ROOT/.venv"
else
  echo "need python3.12 or conda" >&2; exit 1
fi
PY="$ROOT/.venv/bin/python"
"$PY" -m pip install -U pip
# Versions pinned by Intent-Eval's requirements.txt (only what evaluation + transformers need).
"$PY" -m pip install vllm==0.20.0 torch==2.11.0 transformers==5.8.0 accelerate==1.13.0 \
  openai==2.36.0 httpx==0.28.1 python-dotenv==1.2.2 numpy==2.2.6 sentencepiece==0.2.1 protobuf==6.33.6

if [ -z "${MODEL_PATH:-}" ]; then  # skip when a verified local copy is used
"$PY" - <<'EOF'
from huggingface_hub import snapshot_download
path = snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
print("Qwen3-8B at", path)
EOF
fi
"$PY" -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test -s ~/.config/intent_eval/deepseek_key || echo "WARNING: put the DeepSeek key in ~/.config/intent_eval/deepseek_key"
