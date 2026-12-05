#!/bin/bash
# On the Mac: pack Intent-Eval (with our chat.py patch) + this folder for the GPU machine.
# Usage: bash pack_bundle.sh [intent-eval-dir] [output.tar.gz]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
INTENT="${1:-$HERE/../../../intent_eval_repro}"
OUT="${2:-$HERE/../../../attention_bundle.tar.gz}"
STAGE="$(mktemp -d)"
mkdir -p "$STAGE/bundle"
rsync -a --exclude .venv --exclude runs --exclude __pycache__ --exclude '*.log' "$INTENT/" "$STAGE/bundle/intent_eval/"
rsync -a --exclude __pycache__ --exclude pack_bundle.sh "$HERE/" "$STAGE/bundle/attention_reduction/"
tar -czf "$OUT" -C "$STAGE" bundle
rm -rf "$STAGE"
echo "wrote $(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT") ($(du -h "$OUT" | cut -f1))"
