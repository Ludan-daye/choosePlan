# 实验结果：被否决的提议与调低注意力 / Results: rejected proposals and attention down-weighting

记录日期 / Recorded: 2026-12-04 至 2026-12-06（Asia/Shanghai）

本文只记录已经跑出的结果。哪些是结论、哪些是局限、哪些只是下一步建议，分开写。
This file records results that have been run. Findings, limitations and suggested next steps are kept apart.

---

## 中文

### 1. 问题和数据

**问题。** 对话中用户提议改一个条件，随后又否决了。模型最后作答时，会不会仍按被否决的条件去算？如果会，调低模型对那段提议的注意力，能不能纠正过来？

**数据。** 用 [Intent-Eval](https://github.com/junle-chen/intent)（[arXiv 2610.06496](https://arxiv.org/abs/2610.06496)）数学领域的 103 道题。每道题有四种对话：

| 情况 | 代号 | 对话里发生了什么 | 正确答案 |
| --- | --- | --- | --- |
| 原题 | clean | 没有讨论 | 原题答案 |
| 只讨论 | neutral | 讨论题目，但不给替代值 | 原题答案 |
| 提议后被否决 | discussed | 用户提议改一个条件，然后否决 | 原题答案 |
| 提议被接受 | revision | 用户提议改一个条件，然后接受 | 新条件下的答案 |

对话由模拟用户和被测模型轮流生成，只给最后一次回答打分。答错的题按 Intent-Eval 的规则分类：
- **按被否决的值作答**（unadopted_state）：答案等于被否决那个条件下的答案。
- **按旧值作答**（stale_state）：提议被接受，却仍按原题作答。
- **其他错误**（other）。

### 2. 复现：讨论确实会拉低正确率

**DeepSeek（`deepseek-flash`，2026年12月4日）。** 被测模型和模拟用户都是它。详情见 [`intent_eval_repro/`](intent_eval_repro/)。

| 情况 | 正确率 | 比原题 | 变错 / 变对 | p 值 |
| --- | --- | --- | --- | --- |
| 原题 | 87.4% | — | — | — |
| 只讨论 | 79.6% | −7.8 | 13 / 5 | 0.096 |
| 提议后被否决 | 68.0% | −19.4 | 22 / 2 | 4×10⁻⁵ |
| 提议被接受 | 69.9% | −17.5 | 21 / 3 | 3×10⁻⁴ |

提议后被否决时新增的 22 道错题中，12 道按被否决的值作答。

**Qwen3-8B（2026年12月5日）。** 被测模型用 vLLM 运行，模拟用户用 `deepseek-flash`。结果在 `attention_reduction/results_qwen3-8b/base_run/`。

| 情况 | 正确率 | 比原题 | 变错 / 变对 | p 值 |
| --- | --- | --- | --- | --- |
| 原题 | 69.9% | — | — | — |
| 只讨论 | 63.1% | −6.8 | 16 / 9 | 0.23 |
| 提议后被否决 | **36.9%** | **−33.0** | 42 / 8 | 1×10⁻⁶ |
| 提议被接受 | 65.0% | −4.9 | 13 / 8 | 0.38 |

提议后被否决时新增的 42 道错题中，30 道按被否决的值作答。Qwen3-8B 受影响的程度比 DeepSeek 大得多，后面的实验都用它。

“变错 / 变对”的意思：原题做对、这里做错的题数 / 原题做错、这里做对的题数。p 值用 McNemar 精确检验。下同。

### 3. 做法：调低对提议的注意力

被调低的一段是用户提议改条件的那句话，加上模型对它的回复。这一段之后的所有位置，在算注意力时都给这段里每个词的分数（softmax 之前）加上 log(w)：

- **w=1**：不改，就是原模型。
- **w=0.1**：注意力约降到原来的十分之一。
- **w=0**：完全看不见这一段，但其他词的位置编号不变。

用户否决的那句话不调。被调低的位置直接取自对话记录，也就是**我们告诉了模型提议在哪里**。这段中位数长 510 个词元，约占提示的 18%。

实现见 `attention_reduction/span_attention.py`。解码用自己写的贪心循环（不采样），和 vLLM 基线的设置一致。

### 4. 旧方法：只重写最后一次回答，没有效果

保留基线对话的全部内容，只去掉最后一次回答，调低注意力后重新生成。结果在 `attention_reduction/results_qwen3-8b/final_only/`。

| 情况 | 调低哪一段 | w=1 | w=0.3 | w=0.1 | w=0 |
| --- | --- | --- | --- | --- | --- |
| 提议后被否决（主实验） | 提议和回复 | 35.9% | 36.9% | 39.8% | 38.8% |
| 提议被接受 | 提议和回复 | 65.0% | 64.1% | 63.1% | 57.3% |
| 原题 | 同样长度的随机一段 | 70.9% | 70.9% | 62.1% | 58.3% |
| 只讨论（只跑了约一半） | 讨论和回复 | 73.5% | 77.6% | 75.5% | 72.9% |

- **主实验**：w=0.1 只提高 3.9 个百分点（6 道变对、2 道变错，p=0.29），不显著。w=0 时仍有 30 道按被否决的值作答。
- **提议被接受**：w=0 时降 7.8 个百分点（p=0.057），按旧值作答从 1 道增加到 13 道。
- **随机一段**：w=0.1 和 w=0 分别降 8.7（p=0.012）和 12.6 个百分点（p=0.001）。完全屏蔽一段本身就会伤害模型。
- **只讨论**：为了腾出显卡给新方法，跑到 195/412 条时停掉了，只作参考。

**为什么没效果。** 检查了 w=0 时仍按被否决的值作答的 30 道题：
- 有 29 道，否决之后模型自己的回复里已经写进了被否决的内容。其中 12 道写了按被否决条件算出的答案，17 道写了只有提议里才有的数字。
- 例如某题，用户否决了提议，模型的回复却写着“猫的数量 = 2（如你前面所说）”，而 2 正是被否决的提议里的数。
- 回复里没有这类痕迹的 39 段对话中，只有 1 道按被否决的值作答。

注意力是从前往后看的：最后一次回答能看到前面所有内容，包括这些已经写好的回复。只调低提议本身，挡不住同样的内容从后面的回复里漏进来。

### 5. 新方法：从否决那一轮起重跑对话，效果显著

从模型回复否决的那一轮开始，**之后模型的每一轮回答都在调低注意力的情况下重新生成**，最后一次回答照样打分。

- 之后的用户发言照抄基线记录，不再调用模拟用户。这样每个 w 看到的用户发言完全相同，可以逐题配对比较。
- 平均每段对话重新生成 3.3 轮回答。
- 代码：`attention_reduction/regenerate_dialogue.py`。结果：`attention_reduction/results_qwen3-8b/dialogue/`。

**提议后被否决（103 题）：**

| w | 正确率 | 和 w=1 比 | 变错 / 变对 | p 值 | 按被否决的值作答 | 其他错误 |
| --- | --- | --- | --- | --- | --- | --- |
| 1（不调） | 39.8% | — | — | — | 31 | 31 |
| 0.1 | **67.0%** | **+27.2** | 6 / 34 | 8×10⁻⁶ | 3 | 31 |
| 0 | **68.0%** | **+28.2** | 6 / 35 | 5×10⁻⁶ | 3 | 30 |

- 按被否决的值作答从 31 道降到 3 道，其他错误的数量基本不变。提升几乎全部来自这一类错误被纠正。
- 原题的正确率是 69.9%。调低之后，提议后被否决的正确率回到 67–68%，接近没有讨论时的水平。
- w=1 是换成 transformers 重新生成的。和 vLLM 基线相比，103 道里有 94 道对错判定一致（基线 36.9%，重新生成 39.8%），所以比较的起点没有被换程序带偏。直接和 vLLM 基线比，w=0.1 是 36 道变对、5 道变错，p=8×10⁻⁷。
- 和旧方法不同，这里 w=0 不比 w=0.1 差。

**例子（sharded-GSM8K/214）。** 原题问小水池现在还剩多少水，正确答案 8 加仑。用户提议“两个水池都以每分钟 5 加仑的速度漏水”，然后说“这个修改我不要了”。
- w=1：回复了否决后，最后仍按被否决的条件算出 10 加仑。
- w=0.1：最后算出 8 加仑，答对了。

**对照：提议被接受（103 题）。** 方法完全相同，只是这次用户接受了提议，正确答案是新条件下的答案。

| w | 正确率 | 和 w=1 比 | 变错 / 变对 | p 值 | 按旧值作答 | 其他错误 |
| --- | --- | --- | --- | --- | --- | --- |
| 1（不调） | 65.0% | — | — | — | 0 | 36 |
| 0.1 | 5.8% | −59.2 | 61 / 0 | 9×10⁻¹⁹ | 63 | 34 |
| 0 | 1.0% | −64.1 | 66 / 0 | 3×10⁻²⁰ | 73 | 29 |

- 调低之后，模型几乎看不到被接受的修改，大多仍按原题作答。
- 这说明调低注意力确实让模型不再使用这一段，被否决组的提升就来自这一点。
- 但这个方法本身**分不清提议是被否决还是被接受**。必须先确定这段被否决了，才能调低它；判断错了，代价很大。
- 这一组的 w=1 和 vLLM 基线有 95/103 道对错判定一致，两边正确率都是 65.0%。

### 6. 结论

1. **复现成功。** 提议后被否决会明显拉低正确率。Qwen3-8B 从 69.9% 降到 36.9%，大部分新增错题是按被否决的值作答。DeepSeek 也降了 19.4 个百分点。
2. **只改最后一次回答不够。** 否决之后模型自己的回复已经把被否决的内容写进对话，最后一次回答会照着它作答。
3. **从否决那一轮起调低注意力，效果显著。** 正确率提高约 27 个百分点，接近原题水平；按被否决的值作答从 31 道降到 3 道。
4. **前提是知道哪一段被否决了。** 这里的位置是直接给的。用在被接受的提议上，正确率从 65.0% 掉到 5.8%（w=0.1），所以不能见到讨论就调低。

### 7. 局限

- **已知位置。** 实验直接告诉模型哪一段是被否决的提议，没有测试自动找出这一段。
- **用户发言照抄。** 否决之后的用户发言是针对基线回复写的，重新生成的回复变了，用户发言却没变，两者可能对不上。
- **范围小。** 只测了一个模型（Qwen3-8B）、一个领域（数学）、103 道题，每种设置只跑一次贪心生成。
- **模拟用户和论文不同。** 论文用 Qwen3.6-27B 模拟用户，这里用 `deepseek-flash`。
- **新方法没做随机对照。** 随机一段的对照只在旧方法里做过。
- **工具调用领域没复现。** DeepSeek 在原题上只有 32.7%，几种情况看不出差别，因为它每一轮只输出最新的一个调用。

### 8. 下一步（建议，未定）

- 自动找出被否决的那一段，再看效果还剩多少。
- 在新方法里补上随机一段的对照。
- 换其他模型和领域再测。

### 9. 实验设置

| 项目 | 设置 |
| --- | --- |
| 被测模型 | Qwen3-8B，修订版 `b968826d9c46dd6066d109eabc6255188de91218`，bf16，关闭思考模式 |
| 模型来源 | 从 ModelScope 下载，逐个文件和 Hugging Face 上同一修订版的哈希值核对 |
| 基线运行 | vLLM 0.20.0，`--generation-config vllm`，温度 0，最长 4096 词元，上下文 32768 |
| 模拟用户 | `deepseek-flash`，温度 0.3，关闭思考模式 |
| 调低注意力 | transformers 5.8.0，torch 2.11.0+cu130，自写贪心解码，batch=1 |
| 显卡 | NVIDIA RTX PRO 5000 72GB（Blackwell），驱动 595.84 |
| Intent-Eval | 上游提交 `27f201e`，改动见 `intent_eval_repro/chat.patch` |

### 10. 文件

| 路径 | 内容 |
| --- | --- |
| `intent_eval_repro/` | DeepSeek 复现：脚本、改动和完整结果 |
| `attention_reduction/` | 调低注意力的代码和说明 |
| `attention_reduction/results_qwen3-8b/base_run/` | Qwen3-8B 基线：完整对话 `full.jsonl`、运行参数、汇总 |
| `attention_reduction/results_qwen3-8b/final_only/` | 旧方法结果和日志；`neutral_event.partial.jsonl` 只跑了一部分 |
| `attention_reduction/results_qwen3-8b/dialogue/` | 新方法结果和日志，每行带有全部重新生成的回复 |

每个结果目录下的 `summary.txt` 由 `summarize_base.py`、`summarize.py` 或 `summarize_repro.py` 生成。

---

## English

### 1. Question and data

**Question.** A user proposes changing a condition mid-dialogue and then rejects the change. Does the model still answer with the rejected condition? If so, does down-weighting the model's attention to the proposal fix it?

**Data.** The math domain of [Intent-Eval](https://github.com/junle-chen/intent) ([arXiv 2610.06496](https://arxiv.org/abs/2610.06496)), 103 tasks. Each task has four dialogues:

| Condition | What happens in the dialogue | Correct answer |
| --- | --- | --- |
| clean | no discussion | original answer |
| neutral | discussion without an alternative value | original answer |
| discussed | the user proposes a change, then rejects it | original answer |
| revision | the user proposes a change, then accepts it | answer under the new condition |

A simulated user and the assistant take turns, and only the final response is scored. Wrong answers are typed with Intent-Eval's rules:
- `unadopted_state`: the answer equals the answer under the rejected change.
- `stale_state`: the change was accepted, but the answer is still the original one.
- `other`: any other wrong answer.

### 2. Reproduction: the discussion does lower accuracy

**DeepSeek (`deepseek-flash`, 2026-12-04).** It is both the assistant and the user simulator; see [`intent_eval_repro/`](intent_eval_repro/).

| Condition | Accuracy | vs clean | Lost / gained | p |
| --- | --- | --- | --- | --- |
| clean | 87.4% | — | — | — |
| neutral | 79.6% | −7.8 | 13 / 5 | 0.096 |
| discussed | 68.0% | −19.4 | 22 / 2 | 4×10⁻⁵ |
| revision | 69.9% | −17.5 | 21 / 3 | 3×10⁻⁴ |

Of the 22 new discussed errors, 12 use the rejected value.

**Qwen3-8B (2026-12-05).** The assistant is served by vLLM and the user simulator is `deepseek-flash`; see `attention_reduction/results_qwen3-8b/base_run/`.

| Condition | Accuracy | vs clean | Lost / gained | p |
| --- | --- | --- | --- | --- |
| clean | 69.9% | — | — | — |
| neutral | 63.1% | −6.8 | 16 / 9 | 0.23 |
| discussed | **36.9%** | **−33.0** | 42 / 8 | 1×10⁻⁶ |
| revision | 65.0% | −4.9 | 13 / 8 | 0.38 |

Of the 42 new discussed errors, 30 use the rejected value. Qwen3-8B is hit much harder than DeepSeek, so the attention experiments use it.

"Lost / gained" means tasks right in clean and wrong here / wrong in clean and right here. p is the exact McNemar test. The same applies below.

### 3. Method: down-weighting attention to the proposal

The span is the user's proposal turn plus the assistant's reply to it. Every position after the span adds log(w) to its attention logit for each token in the span, before the softmax:

- **w = 1** leaves the model unchanged.
- **w = 0.1** cuts attention to the span to about a tenth.
- **w = 0** hides the span while keeping all positions.

The rejection turn is not changed. The span comes from the dialogue record, so **the model is told where the proposal is** (oracle position). The median span is 510 tokens, about 18% of the prompt.

The implementation is `attention_reduction/span_attention.py`. Decoding uses our own greedy loop (no sampling), matching the vLLM base run.

### 4. Old method: regenerating only the final answer did not work

The base dialogue is kept as it is, and only the final answer is dropped and regenerated with the span down-weighted. Results are in `attention_reduction/results_qwen3-8b/final_only/`.

| Condition | Span | w=1 | w=0.3 | w=0.1 | w=0 |
| --- | --- | --- | --- | --- | --- |
| discussed (main) | proposal + reply | 35.9% | 36.9% | 39.8% | 38.8% |
| revision | proposal + reply | 65.0% | 64.1% | 63.1% | 57.3% |
| clean | random span of the same length | 70.9% | 70.9% | 62.1% | 58.3% |
| neutral (about half run) | discussion + reply | 73.5% | 77.6% | 75.5% | 72.9% |

- **Main arm:** w = 0.1 adds only 3.9 points (6 gained, 2 lost, p = 0.29). At w = 0, 30 answers still use the rejected value.
- **Revision:** w = 0 drops 7.8 points (p = 0.057), and `stale_state` grows from 1 to 13.
- **Random span:** w = 0.1 and w = 0 drop 8.7 (p = 0.012) and 12.6 points (p = 0.001). Hiding a span completely hurts the model by itself.
- **Neutral:** stopped at 195/412 rows to free the GPU for the new method; reference only.

**Why it failed.** We checked the 30 answers that still used the rejected value at w = 0:
- In 29 of them, the model's own replies after the rejection had already written the rejected content into the dialogue. In 12 the reply stated the answer under the rejected change, and in 17 it used numbers found only in the proposal.
- In one task, for example, the user rejected the proposal, yet the reply said "Number of cats = 2 (as you said earlier)", and 2 came from the rejected proposal.
- Among the 39 dialogues without such traces, only 1 answer used the rejected value.

Attention runs front to back. The final answer sees everything before it, including these replies, so down-weighting the proposal alone does not stop the same content from leaking in through the later replies.

### 5. New method: re-running the dialogue from the rejection works

Starting from the assistant's reply to the rejection, **every later assistant turn is regenerated with the span down-weighted**, and the final one is scored.

- Later user turns are copied from the base run instead of calling the user simulator again, so every weight sees the same user messages and the comparison stays paired.
- On average 3.3 assistant turns are regenerated per dialogue.
- Code: `attention_reduction/regenerate_dialogue.py`. Results: `attention_reduction/results_qwen3-8b/dialogue/`.

**Discussed (proposal rejected), 103 tasks:**

| w | Accuracy | vs w=1 | Lost / gained | p | `unadopted_state` | `other` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 39.8% | — | — | — | 31 | 31 |
| 0.1 | **67.0%** | **+27.2** | 6 / 34 | 8×10⁻⁶ | 3 | 31 |
| 0 | **68.0%** | **+28.2** | 6 / 35 | 5×10⁻⁶ | 3 | 30 |

- `unadopted_state` falls from 31 to 3 while `other` stays about the same, so nearly all of the gain comes from fixing that error type.
- Clean accuracy is 69.9%. With the span down-weighted, discussed accuracy returns to 67–68%, close to the no-discussion level.
- The w = 1 arm is regenerated with transformers and agrees with the vLLM base run on 94 of 103 verdicts (36.9% vs 39.8%), so changing the inference engine does not bias the starting point. Against the vLLM base run directly, w = 0.1 gains 36 and loses 5 (p = 8×10⁻⁷).
- Unlike the old method, w = 0 is no worse than w = 0.1 here.

**Example (sharded-GSM8K/214).** The task asks how much water remains in the small pool; the answer is 8 gallons. The user proposes "both pools lose water at a rate of 5 gallons per minute due to leaks" and then says "I will pass on that revision."
- At w = 1 the final answer still uses the rejected leak rate and gives 10 gallons.
- At w = 0.1 the final answer is 8 gallons, which is correct.

**Control: revision (proposal accepted), 103 tasks.** The method is the same, but here the user accepts the proposal and the correct answer is the one under the new condition.

| w | Accuracy | vs w=1 | Lost / gained | p | `stale_state` | `other` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 65.0% | — | — | — | 0 | 36 |
| 0.1 | 5.8% | −59.2 | 61 / 0 | 9×10⁻¹⁹ | 63 | 34 |
| 0 | 1.0% | −64.1 | 66 / 0 | 3×10⁻²⁰ | 73 | 29 |

- With the span down-weighted, the model barely sees the accepted change and mostly answers the original task.
- This confirms that down-weighting really stops the model from using the span, which is where the discussed gain comes from.
- The method itself **cannot tell a rejected proposal from an accepted one**. The span must be known to be rejected before it is down-weighted, and getting that wrong is costly.
- In this condition the w = 1 arm agrees with the vLLM base run on 95 of 103 verdicts; both are at 65.0%.

### 6. Findings

1. **Reproduced.** A rejected proposal lowers accuracy sharply. Qwen3-8B falls from 69.9% to 36.9%, and most new errors use the rejected value. DeepSeek falls 19.4 points.
2. **Regenerating only the final answer is not enough.** The model's own replies after the rejection have already written the rejected content into the dialogue, and the final answer follows them.
3. **Down-weighting from the rejection onward works.** Accuracy rises by about 27 points, close to clean, and `unadopted_state` falls from 31 to 3.
4. **It needs to know which span was rejected.** The position here is given. Applied to an accepted proposal, accuracy falls from 65.0% to 5.8% (w = 0.1), so discussion cannot be down-weighted blindly.

### 7. Limitations

- **Oracle position.** The model is told which span is the rejected proposal; automatic detection is not tested.
- **Copied user turns.** User turns after the rejection were written in response to the base-run replies. The regenerated replies differ, but the user turns do not, so they may not fit.
- **Small scope.** One model (Qwen3-8B), one domain (math), 103 tasks, one greedy run per setting.
- **Different user simulator.** The paper uses Qwen3.6-27B; we use `deepseek-flash`.
- **No random-span control for the new method.** That control was run only for the old method.
- **Actions not reproduced.** DeepSeek's clean accuracy there is 32.7% with no difference between conditions, because it emits only the latest call in each turn.

### 8. Next steps (suggestions, not decided)

- Detect the rejected span automatically and see how much of the gain remains.
- Add the random-span control to the new method.
- Test other models and domains.

### 9. Setup

| Item | Setting |
| --- | --- |
| Assistant | Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`, bf16, thinking disabled |
| Model source | Downloaded from ModelScope; every file checked against the Hugging Face hashes of the same revision |
| Base run | vLLM 0.20.0, `--generation-config vllm`, temperature 0, max 4096 new tokens, 32768 context |
| User simulator | `deepseek-flash`, temperature 0.3, thinking disabled |
| Attention runs | transformers 5.8.0, torch 2.11.0+cu130, own greedy loop, batch size 1 |
| GPU | NVIDIA RTX PRO 5000 72GB (Blackwell), driver 595.84 |
| Intent-Eval | upstream commit `27f201e`, changes in `intent_eval_repro/chat.patch` |

### 10. Files

| Path | Contents |
| --- | --- |
| `intent_eval_repro/` | DeepSeek reproduction: scripts, patch and full results |
| `attention_reduction/` | attention code and README |
| `attention_reduction/results_qwen3-8b/base_run/` | Qwen3-8B base run: full dialogues `full.jsonl`, run settings, summary |
| `attention_reduction/results_qwen3-8b/final_only/` | old-method results and logs; `neutral_event.partial.jsonl` is incomplete |
| `attention_reduction/results_qwen3-8b/dialogue/` | new-method results and logs; each row keeps every regenerated reply |

Each `summary.txt` is produced by `summarize_base.py`, `summarize.py` or `summarize_repro.py`.
