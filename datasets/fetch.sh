#!/bin/bash
# Clone the datasets listed in README.md into raw/, each at a pinned commit.
# Intent-Eval and DriftBench use the commits of our December runs; the others are the
# upstream HEAD on the day they were added (2026-12-11, or 2026-12-12 for the last five).
# Re-running only re-checks out the pinned commits.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RAW="$HERE/raw"
mkdir -p "$RAW"

fetch() {  # name url commit
  local dir="$RAW/$1"
  test -d "$dir/.git" || git clone -q "$2" "$dir"
  git -C "$dir" checkout -q "$3"
  echo "$1 $(git -C "$dir" rev-parse --short HEAD) $(du -sh "$dir" | cut -f1)"
}

fetch intent-eval        https://github.com/junle-chen/intent                 27f201e
fetch driftbench         https://github.com/kruthof/driftbench                95d01d9f3b8aa75040553bb800c84a22d674ea71
fetch evolving-intent    https://github.com/microsoft/evolving-intent         993d6be9597ac03854b46362ccd647eb1bfd267a
fetch statetrack         https://github.com/xzzvsxd/StateTrack                e24c6379e825d99e07065cdc25bacf011e884813
fetch multichallenge     https://github.com/ekwinox117/multi-challenge        5ccefcca6a39020d66c1383c4e6a809cb07afa33
fetch lost-in-conversation https://github.com/microsoft/lost_in_conversation  c865793fe34a929d316119b0451d01bd9183bcfd
fetch pi-llm             https://github.com/zhuangziGiantfish/Unable-to-Forget 51c131691e75c293694b883d5e310ab8523ed778
fetch drift-bench-z3     https://github.com/chreia/drift-bench                d24cda4f59a6ee06bafe886f4724899a7ec94f1c
fetch evolif             https://github.com/JiaQiSJTU/EvolIF                  00be379c882c15353d43dbabe0bf91ee4152b6c8
# DriftBench's released transcripts and scores (paper models plus Qwen3-235B and Llama-3.3-70B)
fetch driftbench-hf      https://huggingface.co/datasets/driftbench/DriftBench 7f794354f62af86078f73f7332f64283fce3f0d3
# Added 2026-12-12: datasets with a paired control (prior-chat-bias is about 590 MB of result CSVs)
fetch reset-is-not-recovery https://github.com/AdiShnaidman/Reset-Is-Not-Recovery 401a836b484fa57004d47e5bb4e50df162475707
fetch sequor             https://github.com/deep-spin/SEQUOR                  6574f28abcc128f2a497ef8a7bf5b628aa432903
fetch prior-chat-bias    https://github.com/alsentzerlab/prior_chat_bias      7efcbe105fc3f8b7c8c81827da142daeef85ba65
fetch llms-ate-their-words https://github.com/jinnanli/llms-ate-their-words   f9e427894e6c79419738e8ec2978d6fad9ebb25e
fetch evocodebench       https://github.com/UniPat-AI/EvoCodeBench            f8fcfaa1c9ad1c5b0bbc433323b587e4ddea2f32
