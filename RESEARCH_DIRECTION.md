# 研究方向：计划写对了，执行却跟着讨论走 / Research direction: the plan is right, but execution follows the discussion

记录日期 / Recorded: 2026-12-01（Asia/Shanghai）

**状态 / Status**

- 中文：本文记录截至 2026年12月1日的讨论结论和文献检索结果。目前仍在讨论阶段，没有定实验计划，也没有新的实验结果。文中的做法都是候选想法，没有实现，也没有验证。
- English: This file records where the discussion and the literature search stood on 2026-12-01. We are still discussing. No experiment plan has been set and there are no new results. Every method described here is a candidate idea that has not been implemented or tested.

**核对程度 / How far each source was checked**

- **F**：2026年11月28日的调研中读过全文。那次的笔记后来已删除，这里的内容来自当时的汇报。/ Full text was read during the 2026-11-28 survey. The notes from that survey were later deleted, so what is written here comes from the summaries reported at the time.
- **A**：只看过摘要、arXiv 记录或搜索片段。引用具体数字前要读原文。/ Only the abstract, the arXiv record or search snippets were seen. Read the paper before citing any number.

---

## 1. 要解决的问题 / The problem

**中文**

用户和模型先讨论、做规划，讨论里会出现各种设想和被否决的方案。讨论结束后有一份定下来的计划。用户想解决的是这种情况：**计划本身写对了，模型也看得到它，执行时却按讨论过的内容去做，而不是按定下来的计划去做。**

例子：正式预算是 5,000 元，讨论中问过"如果有 10,000 元可以怎么买"，但没有同意加预算。计划里写的是 5,000 元，模型最后却按 10,000 元列了采购单。

这和下面两种情况不同，要分开测：

- 模型忘了计划，复述不出来。
- 计划在整理时就写错了，假设被写成了正式要求。

**English**

The user and the model first discuss and plan. The discussion contains what-ifs and rejected options. At the end there is a settled plan. The case the user wants to solve is this: **the plan is written correctly and the model can see it, yet the model executes what was discussed instead of what was decided.**

Example: the official budget is 5,000 yuan. During the discussion the user asked "what could we buy with 10,000 yuan?" but never agreed to raise the budget. The plan says 5,000 yuan, and the model still produces a purchase list for 10,000 yuan.

This differs from two other cases, which must be measured separately:

- The model forgot the plan and cannot restate it.
- The plan was written wrongly when it was summarised, so a what-if became an official requirement.

## 2. 当前工作方向 / Working direction

**中文**

2026年12月1日，用户同意先把下面这个方向记录下来：

> 在"计划正确、执行却跟着讨论走"的情况下，系统比较各类解决办法，其中包括在模型内部调节注意力。

选这个方向，而不是只主张"用调注意力来解决"，是因为讨论中同一个质疑出现了三次：

1. 如果要压低讨论内容的注意力，为什么不直接删掉讨论？
2. 如果已经把计划整理成清单，为什么不直接按清单执行？
3. 如果维护了一张"当前决定表"，为什么不直接按表执行？

三次的原因相同：只要能把决定明确找出来，用文字处理就够了。调注意力只在一种情况下有理由，就是**计划已经给了模型，它还是不照做**。所以要先回答"直接按计划执行够不够"，再谈调注意力。

**English**

On 2026-12-01 the user agreed to record this direction:

> In the case where the plan is correct and execution still follows the discussion, compare the available kinds of fix side by side, including adjusting attention inside the model.

We chose this over the narrower claim "fix it by adjusting attention" because the same objection came up three times in discussion:

1. If we lower attention on the discussion, why not delete the discussion?
2. If the plan has been summarised into a checklist, why not execute the checklist alone?
3. If we keep a table of current decisions, why not execute from the table?

The reason is the same each time: once the decisions can be identified explicitly, handling them in text is enough. Adjusting attention is justified in one case only, which is when **the model has been given the plan and still does not follow it**. So the first question to answer is whether executing from the plan is enough. Attention comes after that.

## 3. 现象存在的证据 / Evidence that the phenomenon exists

**中文**：多个团队报告了"模型知道约束，却不照做"。但没有一篇直接测"讨论里只是假设，计划写对了，执行却跟着讨论走"，这个具体情况要我们自己先测出来。

**English**: Several groups report models that know a constraint and still break it. None of them tests our exact case (a what-if in the discussion, a correct plan, execution following the discussion), so we have to show it ourselves first.

| 论文 / Paper | 发现 / Finding | 场景 / Setting | 核对 / Checked |
| --- | --- | --- | --- |
| [Models Recall What They Violate](https://arxiv.org/abs/2604.28031) (DriftBench) | 7 个模型最后一轮复述约束的正确率 97.3%；复述正确却违反约束的比例为 8% 到 99%，多数模型超过 50%。/ Seven models restate constraints with 97.3% accuracy at the final turn; the share of runs that violate a constraint they restated correctly is 8% to 99%, above 50% for most models. | 多轮科研构思 / Multi-turn research ideation | A |
| [State Integrity Collapse](https://arxiv.org/abs/2610.31314) | 88.6% 的失败是记得约束但没有执行。/ 88.6% of failures are cases where the constraint is remembered but not applied. | 长对话 / Long dialogues | A |
| [StateWise](https://arxiv.org/abs/2610.33766) | 微调后的 Llama-3.1-8B 有 92% 的时候能写对规则状态，执行已撤销规则的比例却是原模型的两倍。/ After fine-tuning, Llama-3.1-8B writes the correct rule state 92% of the time, yet acts on revoked rules at twice the base model's rate. | 多轮对话 / Multi-turn dialogue | F |
| [Intent-Eval](https://arxiv.org/abs/2610.06496) | 提议后被否决比原题低 8.06 个百分点；新增错误里 59.6% 出现了被否决的值。/ A proposed-then-rejected change costs 8.06 points; the rejected value appears in 59.6% of the new errors. | 多轮任务，10 个模型 / Multi-turn tasks, 10 models | F |
| [Residual Drift Dominates Contradiction](https://arxiv.org/abs/2605.23940) | 修复之后剩下的错误里，98.1% 到 100% 是约束记录没问题、答案却违反它。/ After repair, 98.1% to 100% of the remaining errors are answers that violate a consistent constraint state. | 多轮约束推理 / Multi-turn constraint reasoning | A |
| [When Attention Closes](https://arxiv.org/abs/2605.12922) | 目标信息能从模型内部读出来，有些模型仍然做错。/ Goal information can be decoded from hidden states, and some models still fail. | 多轮对话 / Multi-turn dialogue | A |
| [LLMs Know the Constraint But Do Not Use It](https://arxiv.org/pdf/2608.12321) | 14 个模型；约束在模型内部能读出来（88% 以上），却没有传到最终决定。/ 14 models; the constraint is decodable inside the model (above 88%) but does not reach the final decision. | 单轮 / Single turn | A |
| [Do LLM Agents Execute the Plans They Declare?](https://arxiv.org/abs/2609.38108) | 只有 22% 到 45% 的执行过程保持了自己声明的计划结构。/ Only 22% to 45% of trajectories keep the plan structure the agent declared. | 智能体 / Agents | A |
| [Plans They Abandon, Reports They Author](https://arxiv.org/pdf/2609.12205) | 编程智能体平均放弃 27.7% 的已声明计划步骤。/ Coding agents abandon 27.7% of their stated plan steps on average. | 智能体 / Agents | A |
| [LLMs are Greedy Agents](https://arxiv.org/abs/2504.16078) | 87% 的时候能给出正确理由，其中 64% 仍然选了贪心动作。/ Rationales are correct 87% of the time, and in 64% of those cases the model still takes the greedy action. | 决策任务 / Decision tasks | A |

## 4. 已有的解决办法 / Existing kinds of fix

**中文**

1. **用文字反复提醒。** State Integrity Collapse 每轮在前面加一段当前有效状态，最多找回 24.4 分 (A)。DriftBench 报告监控和设检查点都没能消除差距 (A)。StateWise 发现，把撤销的规则列在"不要遵守"下面，重新执行它的比例接近原来的三倍 (F)，所以提醒里只写要做什么。
2. **在模型外面用程序检查。** 例如 [Residual Drift](https://arxiv.org/abs/2605.23940) 的修复方法、[NOMOS](https://arxiv.org/pdf/2610.11030)、让固定程序按声明的计划类型去执行 (A)。预算这类能用程序判断的约束，用这种办法几乎不会错。
3. **训练模型。** StateWise 的微调、Intent-Eval 配套的训练方法 (F)，[Schmied 等](https://arxiv.org/abs/2504.16078)的强化学习微调 (A)。
4. **改模型内部，但不改注意力。** [激活引导](https://proceedings.iclr.cc/paper_files/paper/2025/file/8c3262a4c965ba9888f120d4f9e13478-Paper-Conference.pdf)、替换内部状态、[V-Steer](https://arxiv.org/abs/2607.26228)、[GCAD](https://arxiv.org/abs/2605.10664) (A)。
5. **调注意力。** 见第 5 节。

**English**

1. **Repeat the requirement in text.** State Integrity Collapse prepends the current active state at every turn and recovers up to 24.4 points (A). DriftBench reports that neither monitoring nor checkpointing closes the gap (A). StateWise found that listing revoked rules under a "do not follow" header nearly triples the rate of acting on them (F), so a reminder should state only what to do.
2. **Check outside the model with a program.** Examples are the repair method in [Residual Drift](https://arxiv.org/abs/2605.23940), [NOMOS](https://arxiv.org/pdf/2610.11030), and routing a declared plan type to a fixed executor (A). For a constraint a program can check, such as a budget, this almost never fails.
3. **Train the model.** StateWise fine-tuning and the training method that accompanies Intent-Eval (F); reinforcement-learning fine-tuning in [Schmied et al.](https://arxiv.org/abs/2504.16078) (A).
4. **Change the model's internals without touching attention.** [Activation steering](https://proceedings.iclr.cc/paper_files/paper/2025/file/8c3262a4c965ba9888f120d4f9e13478-Paper-Conference.pdf), replacing internal states, [V-Steer](https://arxiv.org/abs/2607.26228) and [GCAD](https://arxiv.org/abs/2605.10664) (A).
5. **Adjust attention.** See section 5.

## 5. 调注意力：已有工作和空白 / Adjusting attention: prior work and the gap

| 方法 / Method | 做法 / What it does | 和本方向的区别 / Difference from this direction | 核对 / Checked |
| --- | --- | --- | --- |
| split-softmax ([Li et al., COLM 2024](https://arxiv.org/abs/2402.10962)) | 对话变长时，按当前份额调高系统指令的注意力。/ Raises attention on the system prompt according to its current share as the dialogue grows. | 只分系统指令和其他内容，目标固定不变。/ Two classes only (system prompt and the rest); the target never changes. | A |
| [SpotLight](https://aclanthology.org/2026.eacl-long.174.pdf) (EACL 2026) | 指令的注意力份额低于目标时才补上；多轮测试里平均下降从 18.2% 减到 9.3%（二手转述）。/ Tops up attention on instructions only when it falls below a target share; average drop on a multi-turn test falls from 18.2% to 9.3% (secondary summary). | 为指令遵循设计，没有测过"知道却不照做"。/ Built for instruction following; not tested on knowing but not doing. | A |
| [InstABoost](https://arxiv.org/abs/2506.13734) | 给指令位置的注意力打分加固定偏置。/ Adds a constant bias to attention scores on instruction tokens. | 强度固定，不随对话变化。/ Fixed strength; does not change with the dialogue. | A |
| [PASTA](https://arxiv.org/abs/2311.02262) (ICLR 2024) | 在少数注意力头上压低未标出的内容。/ Scales down attention on unmarked tokens in a few heads. | 单轮，由用户标出重点。/ Single turn; the user marks the span. | A |
| [AutoPASTA](https://arxiv.org/abs/2409.10790) | 先让模型找出关键句，再调高它们的注意力。/ The model first picks key sentences, then attention on them is raised. | 单轮开卷问答，只调高。/ Single-turn open-book QA; raises only. | A |
| [V-Steer](https://arxiv.org/abs/2607.26228) (COLM 2026) | 调高高优先级指令、压低与之冲突的内容，改的是缓存里的内容。/ Raises privileged instructions and lowers conflicting spans by editing cached values. | 按来源角色区分优先级；作者把自动找片段列为未来工作。/ Priority comes from the source role; the authors list automatic span identification as future work. | A |

**中文**

空白：没有找到有人在"已确认模型知道正确计划、却仍然不照做"的情况下测过调注意力，也没有人在"计划对、执行跟着讨论走"上测过。这只是几轮搜索的结果，不能说一定没人做过。不能写成"没人用过注意力"。

对调注意力不利的三条线索（都是 A）：

- When Attention Closes：有的模型几乎不看目标也能做对，有的信息还在却做错，说明注意力不是唯一的通道。
- LLMs Know the Constraint But Do Not Use It：有一种失败出在模型内部决定用哪条信息的那一步，提示词和替换内部状态都修不好。
- [Knowing Before Answering](https://arxiv.org/pdf/2608.27661)：在检索增强任务里，调注意力比其他内部干预更弱、更不稳定。

**English**

The gap: we found no work that tests attention adjustment in the case where the model demonstrably knows the correct plan and still does not follow it, and none on "plan right, execution follows the discussion". This comes from a few rounds of search, so we cannot say nobody has done it. It must not be written as "nobody has used attention".

Three findings that count against attention as the fix (all A):

- When Attention Closes: some models behave correctly with almost no attention on the goal, and some fail while the information is still present. Attention is not the only channel.
- LLMs Know the Constraint But Do Not Use It: one failure mode sits at the step where the model decides which information to use, and neither prompts nor replacing internal states repairs it.
- [Knowing Before Answering](https://arxiv.org/pdf/2608.27661): in a retrieval-augmented setting, attention steering was weaker and less consistent than other internal interventions.

## 6. 讨论过的候选做法（未采纳、未实现）/ Candidate methods discussed (not adopted, not implemented)

**中文**

- **增强最新决定。** 用户每说出一个决定，就给这句话的位置的注意力打分加一个正数（让权重变成原来的若干倍）。用户改了主意，就换成增强新的那句。只在生成新回复时生效，可以沿用之前的缓存。
- **压低讨论内容。** 给讨论段的注意力打分加一个负数。讨论段之后的所有位置都要生效，所以要把整段对话重新算一遍。
- **两种做法都不动的地方：** 对话最开头的几个标记，以及聊天格式本身的标记。

如果做实验，讨论中提到过的对照和题目类型：

- 对照：什么都不做；执行前用文字重说一遍决定；只按计划执行、删掉讨论；用程序检查；增强一段无关的等长文字；同一个数字出现在无关内容里；用等长无关文字替换讨论段。
- 题目：假设从未被采纳；提议后被否决；用户中途改了主意；用户只回了"好的"、决定的内容在模型上一轮的话里。
- 两个方向的错误分开记：不该多花却多花，不该缩减却缩减。

**English**

- **Boost the latest decision.** Each time the user states a decision, add a positive number to the attention scores on that sentence (so its weight becomes several times larger). When the user changes their mind, move the boost to the new sentence. It applies only while a new reply is generated, so the existing cache can be reused.
- **Lower the discussion.** Add a negative number to the attention scores on the discussion span. It must apply at every position after the span, so the whole dialogue has to be recomputed.
- **Left untouched in both:** the first few tokens of the dialogue and the chat-format tokens.

Controls and item types mentioned in discussion, should we run experiments:

- Controls: no intervention; restating the decision in text before execution; executing from the plan with the discussion deleted; a program check; boosting an unrelated span of equal length; the same number appearing in unrelated text; replacing the discussion span with unrelated text of equal length.
- Items: a what-if that was never adopted; a proposal that was rejected; the user changing their mind midway; the user replying only "OK" when the decision content sits in the model's previous turn.
- Score the two error directions separately: spending more than allowed, and cutting back when not asked to.

## 7. 风险和未决事项 / Risks and open items

**中文**

- **调注意力可能不是最有效的办法。** 见第 5 节的三条线索。所以主张定为比较各类办法，而不是只押注意力。
- **程序检查是很强的对手。** 预算题可以用程序检查。需要另外一类程序检查不了的任务（例如自由文本的计划），才能说明在模型内部干预是必要的。
- **先要在我们的场景里测出现象。** 还没有任何结果表明模型在计划正确时会跟着讨论走。
- **模型规模。** Qwen2.5-0.5B 没通过基础题（见 README 第 6 节）。调研显示，区分不同设想的能力大约在 3B 到 7B 之间才出现 (A)。在模型内部干预需要用 transformers 加载原始精度的权重，超过之前定的 600MB 下载上限。换模型和用哪台机器都要用户决定。
- **要读原文的论文。** V-Steer、AutoPASTA、DriftBench、State Integrity Collapse、When Attention Closes、LLMs Know the Constraint But Do Not Use It。

**English**

- **Attention may not be the most effective fix.** See the three findings in section 5. This is why the claim is a comparison of fixes and not a bet on attention alone.
- **A program check is a strong competitor.** A budget can be checked by a program. We need a second kind of task that a program cannot check, such as a free-text plan, to show that intervening inside the model is needed.
- **The phenomenon must first be shown in our setting.** No result yet shows a model following the discussion when the plan is correct.
- **Model size.** Qwen2.5-0.5B failed the baseline items (README section 6). The survey suggests the ability to keep different scenarios apart appears somewhere between 3B and 7B (A). Intervening inside the model needs full-precision weights loaded with transformers, which exceeds the 600MB download cap set earlier. Changing the model and choosing the machine are the user's decisions.
- **Papers to read in full.** V-Steer, AutoPASTA, DriftBench, State Integrity Collapse, When Attention Closes, LLMs Know the Constraint But Do Not Use It.
