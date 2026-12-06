#!/bin/bash
# Install DriftBench (github.com/kruthof/driftbench, commit 95d01d9) at $DRIFTBENCH in its
# own venv with the paper's pinned versions, then apply deepseek_judge.patch.
# Copy the checkout there first (git clone + git checkout 95d01d9f3b8aa75040553bb800c84a22d674ea71;
# the rented host had no git, so we uploaded a tarball of that commit).
# Mainland China: export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple first.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DB=${DRIFTBENCH:-/root/driftbench}
cd "$DB"
test -d .venv || python3.12 -m venv .venv
.venv/bin/pip install -q -U pip
.venv/bin/pip install -q -r requirements-lock.txt
.venv/bin/pip install -q -e . --no-deps
patch -p1 --forward < "$HERE/deepseek_judge.patch" || grep -q "choosePlan: DeepSeek judge" drift_bench/runners/base.py
echo "DriftBench ready at $DB"
