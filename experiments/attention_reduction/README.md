# Attention reduction on discussed content / 降低对讨论内容的注意力

## 中文

### 要测什么

在 Intent-Eval 的"提议后否决"对话里，调低模型对讨论段的注意力，看最后答案的正确率能否回升。讨论段指用户的提议，加上模型对提议的回复。

做法是：对讨论段里的每个词，让它之后所有位置对它的注意力分数在 softmax 之前加上 log(w)。

- w=1 等于不改。
- w=0 等于看不见这一段，但所有词的位置编号不变。

用户否决的那句话不调。讨论段的位置直接取自 Intent-Eval 的对话记录，也就是已知位置。

### 文件

| 文件 | 作用 |
| --- | --- |
| `span_attention.py` | 注册一个 transformers 注意力实现，在 sdpa 前加上述偏置；只支持 batch=1 |
| `regenerate_final.py` | 旧方法：读取基线对话，去掉最后一条回答，按每个 w 重新贪心生成，再用 Intent-Eval 自带的程序打分；中断后重跑会接着做 |
| `regenerate_dialogue.py` | 新方法：从用户否决（或接受）那一轮起，按每个 w 重新生成之后模型的每一轮回答，最后一条照样打分；之后的用户发言照抄基线记录 |
| `regenerate_with_plan.py` | 给计划：在最后一条用户消息后附一份计划（完整 full / 只写决定 key / 点名被否决的条件 named），再调低提议那段（event）或计划前的全部讨论（history），重新生成最终回答 |
| `probe_conditions.py` | 直接问模型：不给计划，在最终回答的位置另开一次调用，问哪个版本的条件生效（二选一 choice、复述题目 restate） |
| `judge_probe.py` | 用 `deepseek-flash` 判断复述题目用的是哪个版本 |
| `summarize_probe.py` | 把问模型的结果和基线最终回答的对错放在一起统计 |
| `summarize.py` | 按"情况 × 段落方式 × w"汇总正确率、相对 w=1 的变化、配对检验 p 值 |
| `summarize_base.py` | 汇总基线四种情况的正确率 |
| `test_span_attention.py` | 代码正确性检查，不是实验 |
| `setup_gpu.sh` | 在显卡机器上装环境、下载 Qwen3-8B |
| `run_base.sh` | 第 1 步：用 vLLM 跑 Qwen3-8B 的数学题四种情况，模拟用户用 DeepSeek |
| `run_attention.sh` | 第 2 步（旧方法）：调低注意力，只重写最后一条回答，跑主实验和三组对照 |
| `run_dialogue.sh` | 第 3 步（新方法）：从决定那一轮起重跑对话，默认跑“提议后否决”和“提议后接受”两种情况，w 取 1、0.1、0 |
| `run_plan.sh` | 第 4 步：给计划再调低注意力。`PLAN_STYLES` 选计划写法，`WEIGHT_GROUPS` 把不同 w 拆成单独的进程 |
| `run_probe.sh` | 第 5 步：直接问模型，再判断复述、汇总 |
| `pack_bundle.sh` | 在 Mac 上把 Intent-Eval 和本目录打成一个包 |

### 四组实验

| 组 | 情况 | 调低哪一段 | 预期 |
| --- | --- | --- | --- |
| `discussed_event` | 提议后否决 | 提议和模型的回复 | 主实验，看能否回升 |
| `revision_event` | 提议后接受 | 同上 | 应该变差，说明不能见讨论就调 |
| `clean_random` | 原题 | 随机一段，长度和同题的讨论段相同 | 不应变好 |
| `neutral_event` | 只讨论、不给替代值 | 澄清问题和回复 | 参考 |

w 默认取 1、0.3、0.1、0。可以用环境变量 `WEIGHTS="1 0.5 0.2 0"` 改。

### 在显卡机器上怎么跑（约 40GB 显存）

1. **在 Mac 上打包。** 运行 `bash pack_bundle.sh`，会生成 `Research/attention_bundle.tar.gz`。把它和密钥文件 `~/.config/intent_eval/deepseek_key` 一起传到显卡机器。密钥放到机器上同样的路径。
2. **解包。** `tar xzf attention_bundle.tar.gz && cd bundle`
3. **装环境。** 国内机器先运行 `export HF_ENDPOINT=https://hf-mirror.com`，再运行 `bash attention_reduction/setup_gpu.sh`。
4. **试跑。** `bash attention_reduction/run_base.sh --limit 2`，确认能跑通。试跑的结果目录要删掉，或者正式跑时换 `RUN_SUFFIX`。
5. **基线复现。** `bash attention_reduction/run_base.sh`。跑完会打印四种情况的正确率，结果在 `intent_eval/runs/qwen3-8b_math/`。
6. **调低注意力（旧方法）。** `bash attention_reduction/run_attention.sh`。可以先加 `--limit 5` 试跑。结果在 `results/attention/`，汇总表在 `summary.txt`。
7. **重跑对话（新方法）。** `bash attention_reduction/run_dialogue.sh`。结果在 `results/dialogue/`，汇总表在 `summary.txt`。
8. **给计划。** 完整计划：`bash attention_reduction/run_plan.sh`，结果在 `results/plan/`。只写决定和点名被否决的条件（我们实际用的设置）：
   `PLAN_STYLES="key named" CONDITIONS="discussed revision" WEIGHT_GROUPS="1:event,history 0.1:event,history 0:event" bash attention_reduction/run_plan.sh`，结果在 `results/plan_key/` 和 `results/plan_named/`。
9. **直接问模型。** `bash attention_reduction/run_probe.sh`，结果在 `results/probe/`。

结果说明和数字见 [`../RESULTS.md`](../RESULTS.md) 第 6、7 节。

模型已经下载到本地时，设 `MODEL_PATH=/本地/目录`。`PARALLEL` 控制同时跑几个进程（每个约 20GB 显存）。

### 已做过的检查（2026-12-05，Mac CPU，Qwen2.5-0.5B）

1. 走修改后的注意力路径、但没有任何位置被调低时，结果和原版 sdpa 完全一样。
2. w=0 的结果，等于删掉那一段、但保留其他位置编号的结果，最大误差 5e-5。
3. 用缓存逐词生成，和每一步全部重算的结果一致。
4. 在真实对话里找出的讨论段，首尾和提议、回复的原文对得上。
5. 端到端流程跑通，重跑时会跳过已完成的条目。

transformers 的 `generate` 会混入模型自带的重复惩罚等参数，所以这里改用自己写的贪心解码，和 vLLM 的 `--generation-config vllm` 一致。

### 局限

- **旧方法只重新生成最后一次回答。** 否决之后模型的几轮回复里已经带着被否决的值，旧方法没有处理，新方法 `regenerate_dialogue.py` 就是为此写的。
- **新方法照抄之后的用户发言。** 重跑时不再调用模拟用户，否则不同 w 看到的用户发言不同，就不能逐题配对比较。
- **用的是已知位置。** 没有测试自动找出讨论段。
- **以 w=1 为基线比较。** w=1 也由 transformers 重新生成，作为这组实验的基线；它和 vLLM 基线的结果不保证逐字相同。

## English

### Question

In Intent-Eval "proposed then rejected" dialogues, does down-weighting attention to the discussion span (the proposal turn plus the assistant's reply to it) restore final-answer accuracy?

For each token in the span, every later position gets + log(w) on its attention logit before the softmax:

- w = 1 is the unmodified model.
- w = 0 hides the span while keeping all positions.

The rejection turn is not changed. The span comes from the Intent-Eval dialogue record (oracle position).

### Files

See the table above:

- `span_attention.py`: attention bias.
- `regenerate_final.py`: old method, regenerates only the final answer and scores it with Intent-Eval's verifier.
- `regenerate_dialogue.py`: new method, regenerates every assistant turn from the reply to the decision onward; later user turns are copied from the base run.
- `regenerate_with_plan.py`: appends a plan to the last user message (`full`, `key` = decision only, `named` = decision plus the version not in effect), down-weights the proposal (`event`) or the whole discussion before the plan (`history`), and regenerates the final answer.
- `probe_conditions.py`, `judge_probe.py`, `summarize_probe.py`: with no plan, ask the model at the final-answer position which version of the condition is in effect (`choice`, `restate`), label the restatements with `deepseek-flash`, and cross the result with the base run's answers.
- `summarize.py`: accuracy, change against w = 1, exact McNemar p.
- `test_span_attention.py`: code checks only.
- `setup_gpu.sh`, `run_base.sh`, `run_attention.sh` (old method), `run_dialogue.sh` (new method), `run_plan.sh` (plans; `PLAN_STYLES`, `WEIGHT_GROUPS`), `run_probe.sh` (probe): GPU steps.
- `pack_bundle.sh`: builds the bundle on the Mac.

### Arms

| Arm | Condition | Down-weighted span | Expectation |
| --- | --- | --- | --- |
| `discussed_event` | proposal rejected | proposal + reply | main arm |
| `revision_event` | proposal accepted | proposal + reply | should get worse |
| `clean_random` | original task | random span, same length as the paired discussed span | should not help |
| `neutral_event` | discussion without an alternative value | clarification + reply | reference |

Default weights are 1, 0.3, 0.1 and 0; override them with `WEIGHTS`.

### Running (one GPU with about 40 GB)

The steps are the same as in the Chinese section: pack, copy the key, set up, run `run_base.sh --limit 2`, then run `run_base.sh`, `run_attention.sh`, `run_dialogue.sh`, `run_plan.sh` and `run_probe.sh`. The short plans were run with `PLAN_STYLES="key named" CONDITIONS="discussed revision" WEIGHT_GROUPS="1:event,history 0.1:event,history 0:event"`. Results are described in [`../RESULTS.md`](../RESULTS.md), sections 6 and 7. Set `MODEL_PATH` for a local model copy and `PARALLEL` for the number of processes (about 20 GB of GPU memory each).

### Checks done (2026-12-05, Mac CPU, Qwen2.5-0.5B)

- The mask path with no biased rows equals stock sdpa exactly.
- w = 0 equals removing the span with positions kept (max diff 5e-5).
- Cached decoding equals full recomputation.
- The located span matches the message text.
- The end-to-end run and resume both work.

`model.generate` is not used because it merges checkpoint defaults such as repetition_penalty. A plain greedy loop matches vLLM's `--generation-config vllm`.

### Limitations

- The old method regenerates only the final answer, while post-rejection assistant turns already carry the rejected value. `regenerate_dialogue.py` was written to fix this.
- The new method copies later user turns instead of calling the user simulator, so that every weight sees the same user messages and the comparison stays paired.
- The span is the oracle position; automatic detection is not tested.
- The w = 1 transformers regeneration is the baseline for these arms, and it is not guaranteed to be token-identical to the vLLM base run.
