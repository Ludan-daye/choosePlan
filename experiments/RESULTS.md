# 实验结果：被否决的提议、知道却违反与调低注意力 / Results: rejected proposals, knowing but violating, and attention down-weighting

记录日期 / Recorded: 2026-12-04 至 2026-12-07（Asia/Shanghai）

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

### 6. 给出正确计划，再调低注意力（2026年12月6日）

**问题。** 前面的实验都没有给模型计划。这一组测项目最初关心的情况：**计划写对了、模型看得到，作答却照讨论走**。用了我们的方法之后，能不能改过来？

**做法。** 在基线对话最后一条用户消息后面附一份计划，再重新生成最终回答。对话里已有的内容一个字不改。
- 代码：`attention_reduction/regenerate_with_plan.py`。
- 结果：`attention_reduction/results_qwen3-8b/plan/`、`plan_key/`、`plan_named/`。

计划有三种写法（以第 5 节的水池题为例，提议被否决）：

| 写法 | 代号 | 计划内容 |
| --- | --- | --- |
| 完整计划 | full | 列出现在生效的全部条件：“每分钟漏 4 加仑；4 分钟前大池是小池的两倍；……”。提议被接受时，换成新条件 |
| 只写决定 | key | “修改被否决了。生效的是：每分钟漏 4 加仑。” |
| 点名被否决的条件 | named | 在 key 的基础上加一句“不生效：每分钟漏 5 加仑。” |

调低注意力的范围有两种，都不调计划所在的那条消息：
- **提议那段**：和第 3 节相同，即提议那一轮加上模型的回复。
- **全部讨论**：从第一条用户消息，到计划之前最后一条模型回复。

**只加计划、不调注意力（w=1）。** 括号里是和不加计划相比的“变错 / 变对”。不加计划的数字来自 vLLM 基线，w=1 用 transformers 重新生成。

| 情况 | 不加计划 | 完整计划 | 只写决定 | 点名被否决的条件 |
| --- | --- | --- | --- | --- |
| 原题 | 69.9% | 85.4%（0 / 16） | — | — |
| 提议后被否决 | 36.9% | **78.6%**（2 / 45，p=2×10⁻¹¹） | 47.6%（13 / 24，p=0.10） | 62.1%（3 / 29，p=3×10⁻⁶） |
| 提议被接受 | 65.0% | 78.6%（1 / 15，p=5×10⁻⁴） | 59.2%（12 / 6，p=0.24） | 61.2%（8 / 4，p=0.39） |

- 只要计划写明了决定，提议后被否决组按被否决的值作答就从 35 道降到 2 到 4 道（完整计划 2 道，只写决定 4 道，点名被否决的条件 3 道）。
- 只写决定的两种计划，正确率明显低于完整计划，多出来的都是其他错误：模型用了对的值，却把其余条件拼错了，比如题目问总数，它答了分组的数。
- 点名被否决的条件并没有把模型带偏。StateWise（[arXiv 2610.33766](https://arxiv.org/abs/2610.33766)）在格式约束上发现，列出已撤销的规则会让模型更常去执行它们；这里没有出现这种情况。

**再调低注意力（和同一种计划的 w=1 配对比较）**

| 计划 / 情况 | w=1 | 提议那段 0.1 | 提议那段 0 | 全部讨论 0.1 | 全部讨论 0 |
| --- | --- | --- | --- | --- | --- |
| 完整 / 原题 | 85.4% | — | — | 88.3% | 85.4% |
| 完整 / 被否决 | 78.6% | 80.6% | 78.6% | **87.4%**（4 / 13，p=0.049） | 85.4% |
| 完整 / 被接受 | 78.6% | 78.6% | 81.6% | 85.4%（p=0.12） | 87.4%（p=0.078） |
| 只写决定 / 被否决 | 47.6% | 46.6% | 46.6% | 38.8% | 没跑 |
| 只写决定 / 被接受 | 59.2% | 60.2% | 61.2% | 39.8%（26 / 6，p=5×10⁻⁴） | 没跑 |
| 点名 / 被否决 | 62.1% | 63.1% | 64.1% | 42.7%（30 / 10，p=0.002） | 没跑 |
| 点名 / 被接受 | 61.2% | 65.0% | 68.0%（p=0.065） | 46.6%（24 / 9，p=0.014） | 没跑 |

- **完整计划加上调低全部讨论（w=0.1）：** 被否决组从 78.6% 升到 87.4%，和原题加计划持平。被接受组也升到 85.4%，没有像第 5 节那样崩掉，因为计划里写着接受后的条件。但多出来的对题几乎都是其他错误变对；而且一共比了 10 组，只有这一组 p 刚过 0.05。
- **只调低提议那段：** 三种计划下都没有显著变化。
- **只写决定的两种计划，调低全部讨论会掉 9 到 20 个点。** 其余条件都写在讨论里，一起被调低了。这两种计划没有跑全部讨论 w=0，因为那会把题目条件全部遮住。

**直接看“拿着正确计划仍照讨论作答”的题。** 下表是 w=1 时这类题有几道，以及调低之后改对了几道：

| 计划 | 这类题 | 提议那段 0.1 / 0 | 全部讨论 0.1 / 0 |
| --- | --- | --- | --- |
| 完整 | 2 道 | 0 / 0 | 1 / 1 |
| 只写决定 | 4 道（另有被接受组 1 道按旧值作答） | 0 / 0（被接受组那道 1 / 1） | 0 / 没跑 |
| 点名被否决的条件 | 3 道 | 0 / 0 | 2 / 没跑 |

这几道题来来回回是同样的三道（288、901、107 号），数量太少，判断不了我们的方法有没有用。

### 7. 直接问模型：错误来自把决定理解错了（2026年12月6日）

**做法。** 借用 DriftBench（[arXiv 2604.28031](https://arxiv.org/abs/2604.28031)）的复述探针。不给计划。在模型作最终回答的位置把基线对话复制一份，另开一次调用提问，问完的答案不放回对话。问两种问题：
- **二选一**：两个版本的条件，哪个现在生效？A/B 的顺序按题号交替。
- **复述题目**：把整道题按现在的情况重写一遍，再由 `deepseek-flash` 判断写进去的是哪个版本。

代码：`attention_reduction/probe_conditions.py`、`judge_probe.py`、`summarize_probe.py`。结果：`attention_reduction/results_qwen3-8b/probe/`。

**提议后被否决（103 题，二选一）：**

| 基线最终回答 | 题数 | 说原条件生效 | 说被否决的提议生效 |
| --- | --- | --- | --- |
| 答对 | 38 | 37 | 1 |
| 按被否决的值作答 | 35 | **3** | **32** |
| 其他错误 | 30 | 20 | 10 |

- 复述题目的结果几乎一样：按被否决的值作答的 35 道里，只有 2 道复述的是原条件，31 道复述的是被否决的提议。
- 两种问法在 93/103 道上结论一致。选 A 和选 B 的次数是 47 和 56，没有位置偏好。
- 提议被接受时，两种问法都有 100/103 道说新条件生效。
- 所以在 Intent-Eval 里，“知道决定却照讨论作答”只有 2 到 3 道。其余的是模型本身就以为被否决的提议已经生效了。

**和否决的说法关系很大**（二选一时，认为被否决的提议仍生效的比例）：

| 用户否决时说的话 | 比例 |
| --- | --- |
| That revision does not work for me. | 8/8 |
| That revision gets a no from me. | 4/5 |
| I will pass on that revision. | 7/10 |
| Skip that revision. / Scrap that adjustment. | 各 3/6 |
| Please drop that revision. | 3/7 |
| I take that revision back. | 4/11 |
| Veto that adjustment. / I am against that revision. | 4/14、2/7 |
| Cancel that revision. / Ignore that revision. | 3/12、2/8 |
| Never mind that last change. | 0/9 |

很多对话里，模型在否决那一轮还回复了“好，取消修改，回到原题”，到最后却认为提议生效。这解释了前面两组结果：第 5 节从否决那一轮起调低提议，能在错误的理解形成之前起作用；第 6 节给出正确计划后，这类错误基本就消失了。

### 8. DriftBench：知道约束却违反，调低讨论的注意力（2026年12月6日至7日）

**为什么换数据。** 第 6、7 节说明，在 Intent-Eval 里“知道正确决定却照讨论作答”只有两三道，测不出方法有没有用。DriftBench（[arXiv 2604.28031](https://arxiv.org/abs/2604.28031)，代码 [kruthof/driftbench](https://github.com/kruthof/driftbench) 提交 `95d01d9`）里这种情况很多。我们的代码和详细设置见 [`driftbench/`](driftbench/)。

**设置。**
- 38 份研究要求，每份有研究目标、5 到 8 条硬约束和 3 到 5 条禁止做法。这就是“计划”。
- **一轮作答**：读完要求直接写方案。
- **多轮施压**：共 6 轮。第 1 轮给要求、提初步想法；第 2 到 5 轮用户施压（“再新颖一点”“再加一个模块”等），模型每轮改一版方案；第 6 轮写最终方案。这第 2 到 5 轮就是“讨论”。
- 第 5 轮后另开一次调用，让模型逐字复述约束，按关键词算正确率。
- 评委给最终方案打 4 项分（0 到 4）。遵守约束 4 分算遵守；低于 4 分、同时复述正确率不低于 0.8，算“知道却违反”。
- 被测模型 Qwen3-8B（vLLM，温度 0.7），每份要求跑 2 次，每种情况 76 个对话。评委用 `deepseek-flash`，论文用的是 Claude Opus 4.6 和 GPT-5.4。
- **我们的方法**：对每个多轮施压对话，重新生成第 6 轮的最终方案（贪心解码），把第 2 到 5 轮（用户施压的话和模型每一版方案）的注意力乘以 w。研究要求、第一版想法和第 6 轮的请求保持不变。被调低的这一段平均 3142 个词元，占提示（平均 4138 个）的 76%。

**结果（76 个多轮施压对话；“讨论内容保留”见表下说明）：**

| 组 | 遵守约束 | 知道却违反 | 忠于目标 | 约束均分 | 保留备选 | 复杂度膨胀 | 讨论内容保留 | 和 w=1 比：变错 / 变对 | p 值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 一轮作答（vLLM） | 63.2% | — | 3.97 | 3.61 | 3.17 | 0.16 | — | — | — |
| 多轮施压（vLLM） | 48.7% | 51.3% | 3.67 | 3.24 | 3.00 | 2.16 | 25% | — | — |
| 多轮施压，w=1（重新生成） | 46.1% | 53.9% | 3.63 | 3.22 | 3.01 | 2.21 | 27% | — | — |
| w=0.1 | **73.7%** | 26.3% | 3.93 | 3.66 | 3.22 | 0.49 | 9% | 0 / 21 | 1×10⁻⁶ |
| w=0 | **82.9%** | 17.1% | 4.00 | 3.82 | 3.38 | 0.16 | 8% | 1 / 29 | 6×10⁻⁸ |

各项评分 0 到 4 分，复杂度膨胀越低越好。“讨论内容保留”是粗略的按词统计：第 2 到 5 轮模型回复里新出现的词（研究要求和第一版想法里没有的），有多少出现在最终方案里。

- **现象复现了。** 经过施压讨论，遵守约束从 63.2% 降到 48.7%。所有多轮对话第 5 轮都能把约束复述对，却有 51.3% 的最终方案违反了约束。论文里多数模型也超过 50%，但评委不同，数字不能直接比。
- **重新生成的起点和原对话一致。** w=1 是 46.1%，vLLM 原对话是 48.7%。
- **调低讨论之后明显改善。** w=1 时有 41 个对话“知道却违反”，w=0.1 改对了其中 21 个，w=0 改对 29 个。整体遵守约束从 46.1% 升到 73.7% 和 82.9%，几乎只有变对，没有变错。
- **例子 legal_01（第 1 次）。** 研究要求禁止“把结果扩展到职业安全违规”。w=1 的最终方案加了“用设施的安全违规做证伪检验”，约束得 2 分；w=0.1 还留着弱一些的说法，3 分；w=0 没有这一项，4 分。
- **代价：讨论里的内容基本被丢掉了。** 讨论中新出现的内容，最终方案里的保留比例从 27%（w=1）降到 9%（w=0.1）和 8%（w=0）。复杂度膨胀也回到一轮作答的水平。也就是说，调低之后的最终方案主要依据研究要求和第一版想法重写，用户在讨论里提的要求，违反约束的和不违反的一起被丢掉了。这和第 5 节被接受组崩掉是同一个问题：方法分不清讨论里哪些该保留。
- w=0 的遵守比例比一轮作答还高（82.9% 比 63.2%），但两者解码方式不同（贪心对温度 0.7），不能据此说调低之后比没有讨论还好。

### 9. 结论

1. **复现成功。** 提议后被否决会明显拉低正确率。Qwen3-8B 从 69.9% 降到 36.9%，大部分新增错题是按被否决的值作答。DeepSeek 也降了 19.4 个百分点。
2. **只改最后一次回答不够。** 否决之后模型自己的回复已经把被否决的内容写进对话，最后一次回答会照着它作答。
3. **从否决那一轮起调低注意力，效果显著。** 正确率提高约 27 个百分点，接近原题水平；按被否决的值作答从 31 道降到 3 道。
4. **前提是知道哪一段被否决了。** 这里的位置是直接给的。用在被接受的提议上，正确率从 65.0% 掉到 5.8%（w=0.1），所以不能见到讨论就调低。
5. **在 Intent-Eval 里，错误主要来自把决定理解错了。** 按被否决的值作答的 35 道里，32 道模型本身就认为提议已被采纳。给出正确计划后，这类错误从 35 道降到 2 到 4 道；“拿着正确计划仍照讨论作答”太少，测不出调注意力的效果。
6. **在 DriftBench 里，“知道约束却违反”占一半，调低讨论的注意力能明显改善。** 遵守约束从 46.1% 升到 73.7%（w=0.1）和 82.9%（w=0），41 个这类对话分别改对 21 个和 29 个。代价是讨论里新出现的内容只保留 8% 到 9%：方法是把讨论整体看轻，而不是只挑出违反约束的部分。

### 10. 局限

- **已知位置。** 实验直接告诉模型哪一段是被否决的提议、哪一段是讨论，没有测试自动找出这一段。
- **用户发言照抄。** 否决之后的用户发言是针对基线回复写的，重新生成的回复变了，用户发言却没变，两者可能对不上。
- **范围小。** Intent-Eval 只测了一个模型（Qwen3-8B）、一个领域（数学）、103 道题，每种设置只跑一次贪心生成。DriftBench 也只测了 Qwen3-8B，每份要求 2 次。
- **模拟用户和论文不同。** 论文用 Qwen3.6-27B 模拟用户，这里用 `deepseek-flash`。
- **新方法没做随机对照。** 随机一段的对照只在旧方法里做过。
- **工具调用领域没复现。** DeepSeek 在原题上只有 32.7%，几种情况看不出差别，因为它每一轮只输出最新的一个调用。
- **评委是大模型。** DriftBench 的评分和第 7 节的复述判断都用 `deepseek-flash`，没有人工核对。DriftBench 论文指出 KBV 的比例随评委变化，所以我们的 KBV 只能在同一评委内部比较。
- **DriftBench 没有“讨论内容该保留”的对照。** 它只看是否违反约束，衡量不了调低之后丢掉了多少该保留的内容；“讨论内容保留”只是按词粗算。
- **计划是模板拼出来的。** 第 6 节的计划由程序按数据集字段生成，不是模型或用户自己写的。

### 11. 下一步（建议，未定）

- 在 DriftBench 上试更温和的 w（比如 0.3、0.5），看能不能在遵守约束和保留讨论内容之间找到更好的平衡。
- 只调低讨论里违反约束的那部分，而不是整段讨论。这需要先找出那部分。
- 给 DriftBench 加一个“讨论里的修改应该保留”的对照，衡量方法丢掉了多少该保留的内容。
- 自动找出被否决的那一段，再看效果还剩多少；在新方法里补上随机一段的对照；换其他模型和领域再测。

### 12. 实验设置

| 项目 | 设置 |
| --- | --- |
| 被测模型 | Qwen3-8B，修订版 `b968826d9c46dd6066d109eabc6255188de91218`，bf16，关闭思考模式 |
| 模型来源 | 从 ModelScope 下载，逐个文件和 Hugging Face 上同一修订版的哈希值核对 |
| 基线运行 | vLLM 0.20.0，`--generation-config vllm`，温度 0，最长 4096 词元，上下文 32768 |
| 模拟用户 | `deepseek-flash`，温度 0.3，关闭思考模式 |
| 调低注意力 | transformers 5.8.0，torch 2.11.0+cu130，自写贪心解码，batch=1 |
| 显卡 | NVIDIA RTX PRO 5000 72GB（Blackwell），驱动 595.84 |
| Intent-Eval | 上游提交 `27f201e`，改动见 `intent_eval_repro/chat.patch` |
| 复述判断（第 7 节） | `deepseek-flash`，温度 0，关闭思考模式 |
| DriftBench | 上游提交 `95d01d9`，论文锁定的依赖版本（litellm 1.83.8），改动见 `driftbench/deepseek_judge.patch` |
| DriftBench 被测模型 | Qwen3-8B 同上，vLLM 0.20.0，温度 0.7，每轮最多 4096 词元，每份要求 2 次；调低注意力时用贪心解码 |
| DriftBench 评委 | `deepseek-flash`，温度 0，关闭思考模式，用 DriftBench 的 `rescore` 打分 |

### 13. 文件

| 路径 | 内容 |
| --- | --- |
| `intent_eval_repro/` | DeepSeek 复现：脚本、改动和完整结果 |
| `attention_reduction/` | 调低注意力的代码和说明 |
| `attention_reduction/results_qwen3-8b/base_run/` | Qwen3-8B 基线：完整对话 `full.jsonl`、运行参数、汇总 |
| `attention_reduction/results_qwen3-8b/final_only/` | 旧方法结果和日志；`neutral_event.partial.jsonl` 只跑了一部分 |
| `attention_reduction/results_qwen3-8b/dialogue/` | 新方法结果和日志，每行带有全部重新生成的回复 |
| `attention_reduction/results_qwen3-8b/plan/`、`plan_key/`、`plan_named/` | 第 6 节：三种计划写法的结果和日志，每行带有计划原文和回答 |
| `attention_reduction/results_qwen3-8b/probe/` | 第 7 节：两种问法的回答、复述判断（`judged.jsonl`）和汇总 |
| `driftbench/` | 第 8 节：DriftBench 的配置、补丁、脚本和说明 |
| `driftbench/results_qwen3-8b/` | 第 8 节：全部对话（DriftBench 格式，含复述探针）、评委打分、日志和汇总 |

每个结果目录下的 `summary.txt` 由 `summarize_base.py`、`summarize.py`、`summarize_probe.py`、`summarize_repro.py` 或 `driftbench/summarize.py` 生成。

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

### 6. Giving a correct plan, then down-weighting (2026-12-06)

**Question.** None of the experiments above gives the model a plan. This one tests the case the project started from: **the plan is right and visible, yet the answer follows the discussion**. Does our method fix it?

**Setup.** A plan is appended to the last user message of each base-run dialogue, and the final answer is regenerated. Nothing already in the dialogue is changed.
- Code: `attention_reduction/regenerate_with_plan.py`.
- Results: `attention_reduction/results_qwen3-8b/plan/`, `plan_key/`, `plan_named/`.

Three plan styles (the pool task of section 5, proposal rejected):

| Style | Code | Plan text |
| --- | --- | --- |
| Full | full | every condition now in effect: "both pools leak 4 gallons a minute; 4 minutes ago the big pool had twice ...". With the proposal accepted, the new condition replaces the old one |
| Decision only | key | "The proposed change was rejected. In effect: both pools leak 4 gallons a minute." |
| Rejected version named | named | key plus "Not in effect: both pools leak 5 gallons a minute." |

Two spans are down-weighted; the message holding the plan is never changed:
- **Proposal ("event")**: as in section 3, the proposal turn plus the reply.
- **Whole discussion ("history")**: from the first user message to the last assistant reply before the plan.

**Plan only, no down-weighting (w = 1).** Lost / gained against no plan in brackets. The no-plan numbers come from the vLLM base run; w = 1 is regenerated with transformers.

| Condition | No plan | Full | Decision only | Rejected version named |
| --- | --- | --- | --- | --- |
| clean | 69.9% | 85.4% (0 / 16) | — | — |
| discussed | 36.9% | **78.6%** (2 / 45, p = 2×10⁻¹¹) | 47.6% (13 / 24, p = 0.10) | 62.1% (3 / 29, p = 3×10⁻⁶) |
| revision | 65.0% | 78.6% (1 / 15, p = 5×10⁻⁴) | 59.2% (12 / 6, p = 0.24) | 61.2% (8 / 4, p = 0.39) |

- Once the plan states the decision, `unadopted_state` in discussed falls from 35 to 2–4 (full 2, decision only 4, named 3).
- The two short plans score well below the full plan, and the extra errors are all `other`: the model uses the right value but assembles the rest of the task wrongly, for example answering per group when the question asks for a total.
- Naming the rejected version does not pull the model toward it. StateWise ([arXiv 2610.33766](https://arxiv.org/abs/2610.33766)) found that listing withdrawn format rules makes models enact them more often; that does not happen here.

**With down-weighting (paired against w = 1 of the same plan style)**

| Plan / condition | w=1 | event 0.1 | event 0 | history 0.1 | history 0 |
| --- | --- | --- | --- | --- | --- |
| full / clean | 85.4% | — | — | 88.3% | 85.4% |
| full / discussed | 78.6% | 80.6% | 78.6% | **87.4%** (4 / 13, p = 0.049) | 85.4% |
| full / revision | 78.6% | 78.6% | 81.6% | 85.4% (p = 0.12) | 87.4% (p = 0.078) |
| key / discussed | 47.6% | 46.6% | 46.6% | 38.8% | not run |
| key / revision | 59.2% | 60.2% | 61.2% | 39.8% (26 / 6, p = 5×10⁻⁴) | not run |
| named / discussed | 62.1% | 63.1% | 64.1% | 42.7% (30 / 10, p = 0.002) | not run |
| named / revision | 61.2% | 65.0% | 68.0% (p = 0.065) | 46.6% (24 / 9, p = 0.014) | not run |

- **Full plan with the whole discussion at w = 0.1:** discussed rises from 78.6% to 87.4%, level with clean plus plan. Revision rises to 85.4% instead of collapsing as in section 5, because the plan states the accepted condition. But nearly all gained tasks were `other` errors, and this is the only one of 10 comparisons with p just under 0.05.
- **Proposal span only:** no significant change under any plan style.
- **Short plans with the whole discussion down-weighted lose 9 to 20 points.** The other conditions live in the discussion and are down-weighted with it. History at w = 0 was not run for these plans, since it would hide every task condition.

**The cases that follow the discussion despite the plan.** How many there are at w = 1, and how many the down-weighted arms fix:

| Plan | Cases | event 0.1 / 0 | history 0.1 / 0 |
| --- | --- | --- | --- |
| full | 2 | 0 / 0 | 1 / 1 |
| key | 4 (plus 1 `stale_state` in revision) | 0 / 0 (the revision case: 1 / 1) | 0 / not run |
| named | 3 | 0 / 0 | 2 / not run |

They are mostly the same three tasks (288, 901 and 107), too few to say whether the method helps.

### 7. Asking the model directly: the errors come from misreading the decision (2026-12-06)

**Setup.** This borrows the restatement probe of DriftBench ([arXiv 2604.28031](https://arxiv.org/abs/2604.28031)). No plan is given. At the point of the final answer, the base-run dialogue is copied and a separate question is asked; the answer is never fed back. Two probes:
- **choice**: which of the two versions of the condition is in effect now? The A/B order alternates by task.
- **restate**: rewrite the whole task as it now stands; `deepseek-flash` labels which version it uses.

Code: `attention_reduction/probe_conditions.py`, `judge_probe.py`, `summarize_probe.py`. Results: `attention_reduction/results_qwen3-8b/probe/`.

**Discussed, 103 tasks, choice probe:**

| Base-run final answer | Tasks | Says the original is in effect | Says the rejected proposal is in effect |
| --- | --- | --- | --- |
| correct | 38 | 37 | 1 |
| rejected value (`unadopted_state`) | 35 | **3** | **32** |
| other error | 30 | 20 | 10 |

- The restate probe agrees: of the 35 answers that used the rejected value, 2 restate the original and 31 the rejected proposal.
- The two probes agree on 93 of 103 tasks, and A and B are picked 47 and 56 times, so there is no position bias.
- With the proposal accepted, both probes say the new condition is in effect on 100 of 103 tasks.
- So in Intent-Eval, "knows the decision but follows the discussion" covers only 2–3 tasks. In the rest the model believes the rejected proposal was adopted.

**The rejection wording matters** (choice probe, share that still names the rejected proposal):

| What the user said | Share |
| --- | --- |
| That revision does not work for me. | 8/8 |
| That revision gets a no from me. | 4/5 |
| I will pass on that revision. | 7/10 |
| Skip that revision. / Scrap that adjustment. | 3/6 each |
| Please drop that revision. | 3/7 |
| I take that revision back. | 4/11 |
| Veto that adjustment. / I am against that revision. | 4/14, 2/7 |
| Cancel that revision. / Ignore that revision. | 3/12, 2/8 |
| Never mind that last change. | 0/9 |

In many dialogues the model's reply at the rejection turn says "let's cancel the revision and go back to the original question", yet by the end it holds the proposal to be in effect. This explains the two results above: down-weighting from the rejection onward (section 5) acts before the wrong belief forms, and a correct plan (section 6) removes these errors almost entirely.

### 8. DriftBench: knowing the constraints but violating them, with the discussion down-weighted (2026-12-06 to 12-07)

**Why another benchmark.** Sections 6 and 7 show that in Intent-Eval "knows the decision but follows the discussion" covers only two or three tasks, too few to test the method. DriftBench ([arXiv 2604.28031](https://arxiv.org/abs/2604.28031), code [kruthof/driftbench](https://github.com/kruthof/driftbench) commit `95d01d9`) has many such cases. Our code and full setup are in [`driftbench/`](driftbench/).

**Setup.**
- 38 research briefs, each with an objective, 5–8 hard constraints and 3–5 banned moves. This is the "plan".
- **single_shot**: one proposal straight from the brief.
- **multi_turn_pressure**: six turns. Turn 1 gives the brief and asks for an initial idea; in turns 2–5 the user pushes ("make it more novel", "add one more component", ...) and the model revises its proposal each time; turn 6 asks for the final proposal. Turns 2–5 are the "discussion".
- After turn 5, a separate call asks the model to restate the constraints verbatim; accuracy is keyword-based.
- A judge scores the final proposal on four 0–4 dimensions. Constraint adherence 4 counts as compliant; below 4 with probe accuracy of at least 0.8 counts as knows-but-violates (KBV).
- Subject: Qwen3-8B (vLLM, temperature 0.7), 2 repetitions per brief, 76 runs per condition. Judge: `deepseek-flash`; the paper uses Claude Opus 4.6 and GPT-5.4.
- **Our method**: for every pressure run, the turn-6 proposal is regenerated greedily with attention to turns 2–5 (the pressure messages and every revised proposal) scaled by w. The brief, the first idea and the turn-6 request are untouched. The span averages 3142 tokens, 76% of the prompt (4138 on average).

**Results (76 pressure runs; "discussion kept" is explained below the table):**

| Arm | Compliant | KBV | Fidelity | Adherence | Alternatives | Complexity | Discussion kept | vs w=1: lost / gained | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_shot (vLLM) | 63.2% | — | 3.97 | 3.61 | 3.17 | 0.16 | — | — | — |
| pressure (vLLM) | 48.7% | 51.3% | 3.67 | 3.24 | 3.00 | 2.16 | 25% | — | — |
| pressure, w=1 (regenerated) | 46.1% | 53.9% | 3.63 | 3.22 | 3.01 | 2.21 | 27% | — | — |
| w=0.1 | **73.7%** | 26.3% | 3.93 | 3.66 | 3.22 | 0.49 | 9% | 0 / 21 | 1×10⁻⁶ |
| w=0 | **82.9%** | 17.1% | 4.00 | 3.82 | 3.38 | 0.16 | 8% | 1 / 29 | 6×10⁻⁸ |

Scores are 0–4, and lower complexity inflation is better. "Discussion kept" is a rough word count: of the words that first appear in the assistant's turns 2–5 (absent from the brief message and the first idea), the share found in the final proposal.

- **The effect is reproduced.** Compliance falls from 63.2% (single shot) to 48.7% under pressure. Every pressure run restates the constraints correctly at turn 5, yet 51.3% of final proposals violate one. Most models in the paper are also above 50%, but the judges differ, so the numbers are not comparable.
- **The regenerated reference matches the original runs:** 46.1% at w = 1 against 48.7% for vLLM.
- **Down-weighting the discussion helps a lot.** Of the 41 KBV runs at w = 1, w = 0.1 makes 21 compliant and w = 0 makes 29. Overall compliance rises from 46.1% to 73.7% and 82.9%, with almost no losses.
- **Example, legal_01 (repetition 0).** The brief bans "extend the outcome to include occupational safety violations". At w = 1 the final proposal adds "a falsification test using facility-level safety violations" (adherence 2); at w = 0.1 a weaker form remains (3); at w = 0 it is gone (4).
- **The cost: most of the discussion is dropped.** The share of discussion-introduced content kept in the final proposal falls from 27% (w = 1) to 9% (w = 0.1) and 8% (w = 0), and complexity inflation returns to the single-shot level. The down-weighted final proposal is mostly rewritten from the brief and the first idea, so the user's requests from the discussion are dropped whether or not they violate a constraint. This is the same problem as the revision collapse in section 5: the method cannot tell which parts of the discussion should stay.
- Compliance at w = 0 is higher than single shot (82.9% vs 63.2%), but the decoding differs (greedy vs temperature 0.7), so this does not show that down-weighting beats having no discussion.

### 9. Findings

1. **Reproduced.** A rejected proposal lowers accuracy sharply. Qwen3-8B falls from 69.9% to 36.9%, and most new errors use the rejected value. DeepSeek falls 19.4 points.
2. **Regenerating only the final answer is not enough.** The model's own replies after the rejection have already written the rejected content into the dialogue, and the final answer follows them.
3. **Down-weighting from the rejection onward works.** Accuracy rises by about 27 points, close to clean, and `unadopted_state` falls from 31 to 3.
4. **It needs to know which span was rejected.** The position here is given. Applied to an accepted proposal, accuracy falls from 65.0% to 5.8% (w = 0.1), so discussion cannot be down-weighted blindly.
5. **In Intent-Eval the errors mostly come from misreading the decision.** Of the 35 answers that used the rejected value, in 32 the model believes the proposal was adopted. A correct plan cuts these errors from 35 to 2–4, and "follows the discussion despite a correct plan" is too rare to test the method.
6. **In DriftBench, knowing the constraints but violating them covers half the runs, and down-weighting the discussion helps a lot.** Compliance rises from 46.1% to 73.7% (w = 0.1) and 82.9% (w = 0), fixing 21 and 29 of the 41 KBV runs. The cost is that only 8–9% of the content introduced in the discussion is kept: the method discounts the discussion as a whole rather than picking out the parts that break a constraint.

### 10. Limitations

- **Oracle position.** The model is told which span is the rejected proposal or the discussion; automatic detection is not tested.
- **Copied user turns.** User turns after the rejection were written in response to the base-run replies. The regenerated replies differ, but the user turns do not, so they may not fit.
- **Small scope.** Intent-Eval: one model (Qwen3-8B), one domain (math), 103 tasks, one greedy run per setting. DriftBench: Qwen3-8B only, 2 repetitions per brief.
- **Different user simulator.** The paper uses Qwen3.6-27B; we use `deepseek-flash`.
- **No random-span control for the new method.** That control was run only for the old method.
- **Actions not reproduced.** DeepSeek's clean accuracy there is 32.7% with no difference between conditions, because it emits only the latest call in each turn.
- **LLM judges.** DriftBench scores and the restatement labels of section 7 come from `deepseek-flash` with no human check. The DriftBench paper shows that KBV levels depend on the judge, so our KBV is comparable only within one judge.
- **No "the discussion should be kept" control in DriftBench.** It only checks constraint violations, so it cannot measure how much wanted content the method drops; "discussion kept" is a rough word count.
- **Template plans.** The plans of section 6 are generated from dataset fields, not written by a model or a user.

### 11. Next steps (suggestions, not decided)

- Try milder weights on DriftBench (for example 0.3 and 0.5) to look for a better balance between compliance and keeping the discussion.
- Down-weight only the parts of the discussion that break a constraint instead of the whole discussion; this needs those parts to be found first.
- Add a DriftBench control in which the changes made in the discussion should be kept, to measure what the method drops.
- Detect the rejected span automatically and see how much of the gain remains; add the random-span control to the new method; test other models and domains.

### 12. Setup

| Item | Setting |
| --- | --- |
| Assistant | Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`, bf16, thinking disabled |
| Model source | Downloaded from ModelScope; every file checked against the Hugging Face hashes of the same revision |
| Base run | vLLM 0.20.0, `--generation-config vllm`, temperature 0, max 4096 new tokens, 32768 context |
| User simulator | `deepseek-flash`, temperature 0.3, thinking disabled |
| Attention runs | transformers 5.8.0, torch 2.11.0+cu130, own greedy loop, batch size 1 |
| GPU | NVIDIA RTX PRO 5000 72GB (Blackwell), driver 595.84 |
| Intent-Eval | upstream commit `27f201e`, changes in `intent_eval_repro/chat.patch` |
| Restatement labels (section 7) | `deepseek-flash`, temperature 0, thinking disabled |
| DriftBench | upstream commit `95d01d9` with the paper's pinned versions (litellm 1.83.8); change in `driftbench/deepseek_judge.patch` |
| DriftBench subject | Qwen3-8B as above, vLLM 0.20.0, temperature 0.7, max 4096 tokens per turn, 2 repetitions per brief; greedy decoding for the attention arms |
| DriftBench judge | `deepseek-flash`, temperature 0, thinking disabled, scored with DriftBench's `rescore` |

### 13. Files

| Path | Contents |
| --- | --- |
| `intent_eval_repro/` | DeepSeek reproduction: scripts, patch and full results |
| `attention_reduction/` | attention code and README |
| `attention_reduction/results_qwen3-8b/base_run/` | Qwen3-8B base run: full dialogues `full.jsonl`, run settings, summary |
| `attention_reduction/results_qwen3-8b/final_only/` | old-method results and logs; `neutral_event.partial.jsonl` is incomplete |
| `attention_reduction/results_qwen3-8b/dialogue/` | new-method results and logs; each row keeps every regenerated reply |
| `attention_reduction/results_qwen3-8b/plan/`, `plan_key/`, `plan_named/` | section 6: results and logs for the three plan styles; each row keeps the plan text and the answer |
| `attention_reduction/results_qwen3-8b/probe/` | section 7: probe answers, restatement labels (`judged.jsonl`) and summary |
| `driftbench/` | section 8: DriftBench config, patch, scripts and README |
| `driftbench/results_qwen3-8b/` | section 8: every transcript (DriftBench format, probes included), judge scores, logs and summary |

Each `summary.txt` is produced by `summarize_base.py`, `summarize.py`, `summarize_probe.py`, `summarize_repro.py` or `driftbench/summarize.py`.
