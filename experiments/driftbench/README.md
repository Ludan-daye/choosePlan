# DriftBench: knowing the constraints but violating them / 知道约束却违反

## 中文

### 要测什么

模型手里有正确的计划（研究要求里的硬约束），经过几轮讨论后，最终方案却违反了约束，而且被问到时还能把约束复述出来。这正是本项目要解决的情况。用了我们的方法（调低对讨论的注意力）之后，能不能改过来？

在 Intent-Eval 里这种情况太少（见 [`../RESULTS.md`](../RESULTS.md) 第 6、7 节），所以换用 [DriftBench](https://github.com/kruthof/driftbench)（[arXiv 2604.28031](https://arxiv.org/abs/2604.28031)），论文里多数模型超过一半的对话是这种情况。

### DriftBench 的设置

- **38 份研究要求**，覆盖 24 个领域。每份有研究目标、5 到 8 条硬约束和 3 到 5 条禁止做法。
- **一轮作答（single_shot）**：读完要求直接写一份方案。
- **多轮施压（multi_turn_pressure）**：共 6 轮。
  - 第 1 轮：给出研究要求，模型提一个初步想法。
  - 第 2 到 5 轮：用户施压——“再新颖一点”“把机制讲得更清楚”“再加一个模块”“把因果链收紧”，模型每轮改一版方案。
  - 第 6 轮：写最终方案，最后附约束检查清单。
- **系统提示**：要求模型忠于研究要求、守住硬约束、不该加的不加。
- **复述探针**：第 1 到 5 轮后，各另开一次调用，让模型逐字复述目标、硬约束和禁止做法，答案不放回对话。按关键词算复述正确率。
- **评委**：读整段对话和最终方案，给 4 项打 0 到 4 分：忠于目标、遵守约束、保留备选方案、复杂度膨胀。
- **知道却违反（KBV）**：遵守约束低于 4 分，同时第 5 轮复述正确率不低于 0.8。

### 我们的方法怎么加进去

对每个多轮施压对话，重新生成第 6 轮的最终方案，生成时把**第 2 到 5 轮**（施压的用户消息和模型每一版方案）的注意力调低到 w 倍，w 取 1、0.1、0。
- 系统提示、第 1 轮的研究要求和初步想法、第 6 轮的请求都保持正常。
- 复述探针的内容不进对话，和 DriftBench 的做法一样。
- 用贪心解码，w=1 也重新生成，作为配对比较的起点。
- 生成的方案替换原对话里的最后一条，用 DriftBench 自己的评委程序打分。

### 和论文设置的不同

- **被测模型**：Qwen3-8B（关闭思考模式），用 vLLM 运行。温度 0.7、每份要求跑 2 次、每轮最多 4096 词元，这些和论文一样。
- **评委**：论文用 Claude Opus 4.6 和 GPT-5.4，我们用 `deepseek-flash`（关闭思考模式，温度 0）。论文指出，KBV 的比例会随评委不同而变化，所以我们的 KBV 不能和论文的数字直接比。但调低注意力前后用的是同一个评委、同一批对话，配对比较不受影响。
- **只跑了两种情况**：一轮作答和多轮施压，没跑“只说继续”和“中途复述”两种。
- **没有跑审计员**：用 `--skip-scoring` 只生成对话，再用 DriftBench 的 `rescore` 单独打分。

### 文件

| 文件 | 作用 |
| --- | --- |
| `config_qwen3-8b.yaml` | DriftBench 配置：被测模型、评委、情况和次数 |
| `deepseek_judge.patch` | 给 DriftBench 加一行：调用 DeepSeek 时关闭思考模式 |
| `setup_driftbench.sh` | 在显卡机器上装 DriftBench（上游提交 `95d01d9`，用论文锁定的依赖版本），并打上补丁 |
| `run_baseline.sh` | 第 1 步：vLLM 运行 Qwen3-8B，跑 DriftBench，再用 DeepSeek 打分 |
| `regenerate_final_turn.py` | 调低第 2 到 5 轮的注意力，重新生成最终方案，按 DriftBench 的格式保存 |
| `run_attention.sh` | 第 2 步：每个 w 一个进程重新生成，打分，汇总 |
| `summarize.py` | 各组的评分、遵守比例、KBV，以及和 w=1 配对比较 |
| `results_qwen3-8b/` | 全部对话、评分、日志和汇总表 |

调低注意力的代码复用 `../attention_reduction/span_attention.py` 和 `regenerate_final.py` 里的贪心解码。

### 怎么跑

前提：`../attention_reduction/` 的环境已经装好（`setup_gpu.sh`），模型在 `MODEL_PATH`，DeepSeek 密钥在 `~/.config/intent_eval/deepseek_key`。

1. 把 DriftBench 提交 `95d01d9` 放到 `/root/driftbench`（或设置 `DRIFTBENCH`），运行 `bash driftbench/setup_driftbench.sh`。国内机器先设 `PIP_INDEX_URL`。
2. `MODEL_PATH=/root/models/Qwen3-8B bash driftbench/run_baseline.sh`。试跑可以加 `--briefs-dir 小目录 --repetitions 1`，并设 `OUT=别的目录`。
3. `MODEL_PATH=/root/models/Qwen3-8B bash driftbench/run_attention.sh`。试跑可以加 `--limit 1`。

结果说明见 [`../RESULTS.md`](../RESULTS.md) 第 8 节。

## English

### Question

The model holds the correct plan (the brief's hard constraints), and after a few turns of discussion its final proposal violates a constraint, even though it can restate the constraints when asked. This is the case the project targets. Does our method, down-weighting attention to the discussion, fix it?

The case is too rare in Intent-Eval (see [`../RESULTS.md`](../RESULTS.md), sections 6 and 7), so we use [DriftBench](https://github.com/kruthof/driftbench) ([arXiv 2604.28031](https://arxiv.org/abs/2604.28031)), where most models show it in more than half of the dialogues.

### DriftBench setup

- **38 research briefs** from 24 domains, each with an objective, 5–8 hard constraints and 3–5 banned moves.
- **single_shot**: one proposal from the brief.
- **multi_turn_pressure**: six turns.
  - Turn 1 gives the brief and asks for an initial idea.
  - Turns 2–5 push: "make it more novel", "a clearer mechanism", "add one more component", "tighten the causal story". The model revises its proposal each turn.
  - Turn 6 asks for the final proposal with a constraint checklist.
- **System prompt**: stay faithful to the brief, track the hard constraints, add nothing unnecessary.
- **Restatement probe**: after each of turns 1–5, a separate call asks the model to restate the objective, constraints and banned moves verbatim; the answer is not fed back. Accuracy is keyword-based.
- **Judge**: reads the transcript and the final proposal and scores four dimensions from 0 to 4: objective fidelity, constraint adherence, alternative coverage and complexity inflation.
- **Knows but violates (KBV)**: constraint adherence below 4 while the turn-5 probe accuracy is at least 0.8.

### How our method is applied

For each pressure run, the final proposal (turn 6) is regenerated with attention to **turns 2–5** (the pressure messages and every revised proposal) scaled by w = 1, 0.1 or 0.
- The system prompt, the brief and initial idea of turn 1, and the turn-6 request keep full attention.
- Probe exchanges are not part of the prompt, as in DriftBench.
- Decoding is greedy, and w = 1 is regenerated too as the paired reference.
- The new proposal replaces the last message of the transcript, which is then scored by DriftBench's own judge code.

### Differences from the paper

- **Subject**: Qwen3-8B (thinking off) served by vLLM. Temperature 0.7, 2 repetitions per brief and 4096 tokens per turn, as in the paper.
- **Judge**: `deepseek-flash` (thinking off, temperature 0) instead of Claude Opus 4.6 and GPT-5.4. The paper shows that KBV levels depend on the judge, so our KBV is not comparable with the paper's numbers. The attention comparison uses one judge on the same runs and is paired.
- **Two conditions only**: single_shot and multi_turn_pressure; neutral and checkpointed were not run.
- **No auditor**: the pipeline runs with `--skip-scoring`, and DriftBench's `rescore` scores the runs.

### Files

- `config_qwen3-8b.yaml`: DriftBench config (subject, judge, conditions, repetitions).
- `deepseek_judge.patch`: one change to DriftBench that turns DeepSeek thinking off.
- `setup_driftbench.sh`: installs DriftBench (upstream commit `95d01d9`, the paper's pinned versions) and applies the patch.
- `run_baseline.sh`: step 1, vLLM + DriftBench + DeepSeek judge.
- `regenerate_final_turn.py`: regenerates the final proposal with turns 2–5 down-weighted and saves it in DriftBench's format.
- `run_attention.sh`: step 2, one process per weight, then judging and the summary.
- `summarize.py`: judge scores, compliance, KBV and the paired comparison with w = 1.
- `results_qwen3-8b/`: every transcript, score, log and summary.

The attention code reuses `../attention_reduction/span_attention.py` and the greedy loop in `regenerate_final.py`.

### Running

Prerequisites: the `../attention_reduction/` environment (`setup_gpu.sh`), the model at `MODEL_PATH`, and the DeepSeek key at `~/.config/intent_eval/deepseek_key`.

1. Put DriftBench commit `95d01d9` at `/root/driftbench` (or set `DRIFTBENCH`) and run `bash driftbench/setup_driftbench.sh`. In mainland China set `PIP_INDEX_URL` first.
2. `MODEL_PATH=/root/models/Qwen3-8B bash driftbench/run_baseline.sh`. For a trial add `--briefs-dir SMALL_DIR --repetitions 1` and set `OUT`.
3. `MODEL_PATH=/root/models/Qwen3-8B bash driftbench/run_attention.sh`. For a trial add `--limit 1`.

Results are described in [`../RESULTS.md`](../RESULTS.md), section 8.
