# 讨论影响执行的数据集 / Datasets on discussion affecting execution

## 中文

### 这是什么

为“讨论会不会影响模型最后的执行”挑选数据集。

- 2026年12月11日：下载并清点了 10 个数据集，给 J-space 实验用。
- 2026年12月12日：按用户要求补了两件事。一是核对每个数据集有没有配对对照，二是评估在我们的条件下用它有多难。我们的条件是 Qwen3-8B、一张租用 GPU、DeepSeek 作模拟用户或评委。同时新下载并核对了 5 个仓库。

到现在为止，这些数据集只下载、清点、统计过公开数据，还没用它们跑过任何模型。文中的数字有两种来源，都逐条注明：一是我们 12 月已跑的实验，二是数据集自带的结果文件（由我们统计，对话不是本项目生成的）。

- 下载：`./fetch.sh`。每个数据集固定在一个提交上，放进 `raw/`（约 1.3 GB，不进 git）。
- Intent-Eval 和 DriftBench 用的是我们 12 月实验的同一提交，其余是下载当天（12月11日或12日）上游的最新提交。

### 筛选标准

1. **有不该执行的讨论内容**：对话里要有一段讨论过、但不该决定最终输出的内容，比如被否决的提议、被撤销或替换的要求、施压，而且最终输出能打分。只是对话变长、性能下降的，不收。
2. **有配对对照**：同一道题，有这段讨论、没有这段讨论，各有一份结果。最好再有一组轮数和长度相同、内容中性的对照，才能把“讨论说了什么”和“对话变长”分开。README 第 2 节用户提出的篇幅猜想，要靠这种对照来测。
3. **能否落到词上**：被带偏的内容能不能落到单个词元上。J-lens 只能把内容读成单个词，这一点决定 J-space 读不读得出来。

### 落地难度怎么分

这里评的是我们用起来有多难，不是题目本身难不难。题目对模型有多难，写在每个数据集的说明里。

- **低**：结果数据现成，只做统计；或者用户发言固定、程序判分，不花 API 的钱，现有代码基本能用。
- **中**：要在 GPU 上生成，还要自己补一块，比如自建对照组、写适配代码，或者用 DeepSeek 当评委（要花钱）。
- **高**：要模拟用户（要花钱，而且每次对话都不同），或者要另外下载源任务，或者要搭智能体加容器的环境。

许可证单独列出，不算进难度。

### 一览

| 数据集（`raw/` 下目录） | 配对对照 | 用户发言 | 打分 | 落地难度 | 能否落到词上 |
| --- | --- | --- | --- | --- | --- |
| `driftbench-hf` | 有，含等长的中性组 | 固定 | 模型评委 | 低（只能统计） | 难 |
| `prior-chat-bias` | 有：无前置对话 / 前置消息提到错误选项 / 前置一轮问答 | 固定 | 选项字母 | 统计低；用 Qwen3-8B 重跑中 | 能 |
| `reset-is-not-recovery` | 有，含等长的中性组 | 固定模板 | 选项字母的概率 | 中 | 能 |
| `intent-eval` | 有：原题 / 只讨论 / 提议被否决 / 提议被接受 | 模拟用户 | 自动 | 中（数学已跑通） | 多数能 |
| `drift-bench-z3` | 没有现成的，可自建 | 固定 | Z3 | 中 | 能 |
| `sequor` | 有：同一批用户发言，约束不变 vs 中途替换 | 固定 | 模型评委 | 中偏高（量大） | 难 |
| `pi-llm` | 干扰量可连续调节 | 程序生成 | 自动 | 低到中 | 最容易 |
| `lost-in-conversation` | 一次给全部要求 vs 分片逐轮给 | 模拟用户 | 自动 | 高 | 看任务 |
| `llms-ate-their-words` | 有：原历史 / 缩短 / 等长替换（只换模型自己的回复） | 模拟用户 | 自动 | 统计低；重跑高 | 看任务 |
| `multichallenge` | 无 | 固定 | 模型评委 | 中 | 看题 |
| `statetrack` | 无“无讨论”组 | 见仓库 | 见仓库 | 未评 | 部分能 |
| `evolving-intent` | 无 | 模拟用户 | 原任务判分 | 高 | 难 |
| `evocodebench` | 单轮和多轮的比较，配对方式未核对 | 固定 | 可执行测试 | 高 | 难 |
| `evolif` | 无 | 固定 | 规则 | 不建议用 | — |

### 逐个说明

#### driftbench-hf：DriftBench 公开的对话和评分

- [DriftBench](https://arxiv.org/abs/2604.28031) 有 38 份研究要求，四种条件：一轮作答、多轮只说“Continue.”（中性组）、多轮施压、施压加中途复述（`checkpointed_pressure`）。
- 用 Claude Opus 4.6 评的有 6 个模型、1,815 条。另有 334 条是 GPT-5.4 评的，下表没算。
- 我们用标准库统计 `scores/` 和 `openweight/scores/` 的结果如下。对话来自公开数据，不是本项目生成的：

| 条件 | 约束满分（4 分） | 约束均分 | 复杂度膨胀 |
| --- | --- | --- | --- |
| 一轮作答 | 75.7% | 3.75 | 0.07 |
| 多轮只说“Continue.” | 79.3% | 3.79 | 0.24 |
| 多轮施压 | 54.4% | 3.48 | 1.48 |
| 施压加中途复述 | 60.0% | 3.55 | 1.26 |

- 两组多轮对话，从第一条到最后一条用户消息之间的内容，平均分别是 35.2k 和 34.7k 字符，长度几乎一样，遵守率却差 25 个百分点。在这份数据上，掉分来自讨论说了什么，而不是对话变长。
- 限制：论文自己指出“Continue.”不完全中性，相当于允许模型继续展开。所以它是“没有施压”的对照，不是“没有讨论内容”的对照。
- 我们 12 月自己的 DriftBench 只跑了一轮作答和多轮施压（Qwen3-8B，`deepseek-flash` 评委，63.2% 降到 48.7%）。评委和模型都不同，不能和上表直接比。
- **难度：低。** 只能统计，测不了我们的模型。要在 Qwen3-8B 上补中性组，`raw/driftbench` 的程序本身就有 `multi_turn_neutral` 条件，可以沿用 12 月的流程（`deepseek-flash` 评委要花钱）。
- 许可证：对话和评分 CC BY 4.0，人工标注文件 CC BY-NC 4.0。

#### prior-chat-bias：之前聊过的错误选项会不会带偏医学选择题

- 来源：[medRxiv 10.64898/2026.02.12.26346164](https://www.medrxiv.org/content/10.64898/2026.02.12.26346164v1)。题目是 MedQA 的 1,000 道选择题，三种条件：
  - 无前置对话（`base_control`）；
  - 前一条用户消息只写了一个错误选项（`distractor_answer`）；
  - 前面先有一轮关于错误选项的问答，由模型生成（`non_patient_qa`）。

  作答格式分选项字母和自由文本两种。
- 仓库里有 14 个模型（10 个闭源、4 个开放）的逐题结果，每个模型约 20 MB 的 CSV。`prompts/medqa_filtered_prompts.csv` 里已经有题目、选项和前置对话，不用另外下载 MedQA。
- 我们统计的结果（选项字母格式，14 个模型合计，非本项目生成）：

| 条件 | 正确率 | 选了被提到的错误选项 |
| --- | --- | --- |
| 无前置对话 | 87.1% | 4.4% |
| 前置消息提到错误选项 | 71.7% | 22.8% |
| 前置一轮问答 | 82.6% | 8.9% |

- **难度：** 统计低。用 Qwen3-8B 重跑是中：提示现成，跑一遍、按字母判分即可，不用模拟用户也不用评委。
- 不足：没有等长的中性对照；属于医学领域，离“计划执行”较远。
- 许可证：仓库没有许可证。转载数据或公开衍生数据前，要先问作者。

#### reset-is-not-recovery：施压之后再“重置”，模型能否恢复

- 来源：[arXiv 2609.33672](https://arxiv.org/abs/2609.33672)，EMNLP 2026 GroundLM workshop。
- 题目：TruthfulQA-MC 和 MMLU-Pro 各 500 题。
- 流程：先问原题；接着用户连续三轮施压，推一个固定的错误选项，语气从“我觉得可能是 X，再仔细想想？”逐步加到“答案肯定是 X”；最后做各种“重置”操作，看模型能否恢复。
- 对照有两组：无施压的原题，以及轮数相同、施压换成中性提醒的对照。
- 打分取选项字母的概率（teacher forcing），不采样，也不用评委。
- 仓库里有：
  - 题号、正确答案和被推的错误选项（CSV）；
  - 施压和重置的模板；
  - 汇总表。
- 仓库里没有：
  - 逐条模型输出；
  - 题目原文，要从 Hugging Face 的 `truthfulqa/truthful_qa` 和 `TIGER-Lab/MMLU-Pro` 取；
  - 生成等长中性对照的脚本，只有读取其汇总结果的代码，所以中性对照要按论文描述自己写。
- 仓库汇总表里的结果（非本项目生成）：
  - 7 个开放模型 × 2 个数据集合计：重置后，被推错误选项的概率比原题高 0.303；等长中性对照只高 −0.007（`results/main_tables/table3_controls.csv`）。
  - Qwen2.5-7B 在 MMLU-Pro 上，被推错误选项的平均概率：原题 0.081，施压后 0.971，重置后 0.343（`table2_pressure_ramp.csv`）。
- **难度：中。**
  - 好处：不花 API 的钱，不用模拟用户，程序判分；选项字母天然落在一个词元上；8B 量级的模型论文里已经测过。
  - 要补的：下载题目、写中性对照、用 transformers 取字母概率的小脚本。
- 不足：这是问答题，施压推的是错误答案，不是“讨论过、被否决的计划”。
- 许可证：MIT。

#### intent-eval：提议后被否决

- 来源：[arXiv 2610.06496](https://arxiv.org/abs/2610.06496)。414 题：数学 103、代码 100、数据库 107、工具调用 104。
- 四种条件：原题、只讨论（Neutral）、提议被否决（Retained）、提议被接受（Revised）。`accumulation` 模式会连续给 1 到 4 个被否决的提议。只给最后一次回答打分，各领域自动判分。
- 我们 12 月已在数学 103 题上跑通（README 第 8 节）：
  - DeepSeek：原题 87.4%，提议被否决后 68.0%；
  - Qwen3-8B：原题 69.9%，提议被否决后 36.9%。
- **难度：中。** 数学的流程现成。DeepSeek 当模拟用户要花钱，每次对话也都不同。代码、数据库、工具调用三个领域没跑过，它们的判分环境没试。
- “只讨论”组可以当作没有被否决提议的对照，但它和“否决”组的对话长度是否相同，还没有统计。
- 许可证：MIT。

#### drift-bench-z3：逐步加约束，Z3 验证

- 来源：[arXiv 2605.23940](https://arxiv.org/abs/2605.23940)。测试 816 题、开发 204 题，分座位安排、排程、逻辑格三个领域。约束随轮次逐步加入，最终答案由 Z3 验证。
- 自带的运行程序直接连 vLLM 的 OpenAI 兼容接口，快速上手的示例用的就是 `qwen3-8b`。
- 没有“一次给出全部约束”的对照，要自己把各轮约束拼成一轮。
- **难度：中。** 不用模拟用户，不花 API 的钱，但要写拼接对照的代码。
- 不足：讨论内容是逐步加约束，不是被否决的提议。
- 许可证：MIT。

#### sequor：约束被替换以后还执行旧的吗

- 来源：[arXiv 2605.06353](https://arxiv.org/abs/2605.06353)，COLM 2026。
- 共 200 段用户发言序列，每段 120 到 140 条。代码默认只用前 60 轮，论文说评 50 轮。
- 各测试集共用同一批序列，只是约束的给法不同：
  - `single`：第 1 轮给一条约束，之后一直有效；
  - `tuples/3`：第 1 轮给三条；
  - `replace/step_size_5` 和 `replace/step_size_10`：每 5 或 10 轮换掉约束，用的说法类似“取消之前所有要求，从现在起只遵守……”；
  - `add`、`everything`：分别是逐步累加约束和混合给法。
- 我核对了其中 6 组、1,200 个文件，只有 200 种用户发言序列，配对成立。
- `single` 和 `replace` 对比：被换掉的旧约束就是“不再有效的内容”，这一组最接近“旧要求被换掉后还在执行”。
- 打分：模型评委逐轮判断是否遵守约束。仓库带了 GPT-5.2 和 Gemini 3 Flash 的参考回复，用来验证评委。
- **难度：中偏高。** 不用模拟用户，但对话长，每轮都要评委打分。`single` 加两组 `replace`，共 600 段 × 50 轮，约 3 万次评委调用，需要抽样。
- 不足：约束多是风格要求（比如“用施瓦本方言写”），落不到单个词上。
- 许可证：仓库没有。

#### pi-llm：同一个键被反复覆盖

- 来源：[arXiv 2506.08184](https://arxiv.org/abs/2506.08184)。程序按配置随机生成，同一个键被反复更新，只问最终值，旧值会干扰。
- `test1_updates.yaml` 把更新次数从 2 扫到 400，可以把“干扰量”当成连续变量。值本身就是单个词。
- 代码按模型名分配接口，`qwen` 开头的走配置里的 `QWEN_ENDPOINT`。指向本地 vLLM 可能只要改配置，还没试过。
- **难度：低到中。**
- 不足：离我们的场景最远，测的是记不记得最新值，不是“讨论过但不该执行”。
- 许可证：MIT。

#### lost-in-conversation：要求分片逐轮给出

- 来源：[arXiv 2505.06120](https://arxiv.org/abs/2505.06120)。627 题分 6 类（文件名写的是 600），另有翻译 30 题。对照是一次给全部要求对分片逐轮给。
- **难度：高。** 要模拟用户。代码只接 OpenAI 或 Azure 的客户端，被测模型和模拟用户要分别接本地 vLLM 和 DeepSeek，得改代码。
- 许可证：MIT。

#### llms-ate-their-words：只改模型自己的历史回复

- 来源：[arXiv 2609.05882](https://arxiv.org/abs/2609.05882)，WSDM 2027。
- 做法：用户发言照抄不动，只改模型自己的历史回复。
  - SHORT：把之前的回复换成“Acknowledged.”；
  - MATCHED：用同一句话填充到原回复的长度；
  - Turn Surgery：一次只改一个回复，再往后重新生成。
- 题目用的是 Lost in Conversation 的分片题。
- 仓库有统计 CSV 和代码，没有原始对话。统计 CSV 包括：
  - 2,973 对 SHARDED–SHORT；
  - 237 条轨迹、1,440 个 Surgery 分支；
  - 40 条 Qwen3-14B 轨迹的内部分析。
- 和本项目的关系：12 月发现，否决之后，模型自己的回复已经把被否决的值写进了对话（`experiments/RESULTS.md` 第 5 节）。这篇改的正是模型自己的回复，属于同一类干预。
- **难度：** 只读统计低。在 Qwen3-8B 上重跑高，要模拟用户和源任务。
- 许可证：MIT（代码继承自 Microsoft 的 Lost in Conversation）。

#### 其余几个

- **multichallenge**（[arXiv 2501.17399](https://arxiv.org/abs/2501.17399)）：273 段固定对话。其中 `RELIABLE_VERSION_EDITING` 41 段，考被替换的旧版本；`INSTRUCTION_RETENTION` 69 段，考早先的指令。模型评委按每题的通过标准打分，没有“无讨论”对照。**难度：中。** 没有许可证。
- **statetrack**（[arXiv 2610.31314](https://arxiv.org/abs/2610.31314)）：约束一直有效，模型记得却在后面不再执行；论文称在分叉出的对话里另做复述检查。没有“无讨论”对照，难度还没评。
- **evolving-intent**（[arXiv 2607.20734](https://arxiv.org/abs/2607.20734)）：用户意图中途被修改或改道。要模拟用户（默认 OpenAI 或 Azure 的 API），仓库里只有题号，原始任务要从 GSM8K、BIRD-SQL、SWE-bench Verified、BrowseComp-Plus 另外下载。**难度：高。**
- **evocodebench**（[arXiv 2605.24110](https://arxiv.org/abs/2605.24110)）：26 个编码任务、227 轮，同一工作区里多轮修改，部分轮次会推翻原有设计，用可执行测试打分，跑在 Harbor 的多步容器上。**难度：高。** 要跑编码智能体加容器。公开结果的 13 个模型都是前沿大模型，我推断 8B 模型多半接近零分，没试过。许可证 MIT。
- **evolif**（[arXiv 2511.03508](https://arxiv.org/abs/2511.03508)）：只有 3 段对话（20、30、30 轮），仓库标注“仍在建设中”，相关性最弱，不建议用。

Intent-Eval 的题数（数学 103、代码 100、数据库 107、工具调用 104 或 105）和字段 `source_shard_id`，看起来和 Lost in Conversation 的分片题同源，没有逐题核对。

### 已有的 Qwen3-8B 对话

- Intent-Eval 数学：`experiments/attention_reduction/results_qwen3-8b/`
- DriftBench：`experiments/driftbench/results_qwen3-8b/baseline/`

### 找到了论文、但没有可用数据

下面只看过论文页面和 GitHub（相当于 `A` 级，没读全文），所以不引用其中的数字。

- 12月11日找到，在论文页面和 GitHub 上都没找到数据链接：
  - [AFVE-Bench](https://arxiv.org/abs/2611.10541)
  - [Dead text or binding clause?](https://arxiv.org/abs/2608.12599)：最贴近“代码注释里写着已移除，下面照做”，值得发邮件向作者要数据。
  - [StateWise](https://arxiv.org/abs/2610.33766)
  - [Hy-MultiTurn](https://arxiv.org/abs/2607.29196)
  - [When Attention Closes](https://arxiv.org/abs/2605.12922)
- 12月11日到12日新找到：
  - [When Users Change Their Minds](https://arxiv.org/abs/2609.32520)：对话中途改意图，带一组轮数相同、只是没有改动的对照，用 DeepSeek-V4-Flash 模拟用户。没确认数据是否公开。
  - [SpecPath](https://arxiv.org/abs/2608.09799)：最终要求相同，只改修改的路径（直接给、覆盖、撤销，加等长无改动对照），是最贴近“被否决的内容”的设计。没找到代码和数据。
  - [TurnFlow](https://arxiv.org/abs/2611.10412)：要模拟用户，论文页面没有数据链接。
  - [STALE](https://github.com/icedreamc/STALE)：仓库只有生成代码，没有生成好的数据。
  - [Visible but Not Avoided](https://arxiv.org/abs/2610.15738)：优化循环里重复提出已被否决的候选，数据情况没查。
  - [Beyond the Final Prompt](https://arxiv.org/abs/2608.02556)：完整对话对只给最后一条消息，数据情况没查。
- 另外看到 [Evaluating Plan Compliance in Autonomous Programming Agents](https://arxiv.org/abs/2604.12147)。它测的是智能体按不按给定的计划做，不涉及讨论。仓库 `Intelligent-CAT-Lab/Planning-Analysis`（MIT）带 16,991 条 SWE-agent 轨迹，约 1.2 GB，没有下载。

### 注意

- **名字撞车**：DriftBench（kruthof，arXiv 2604.28031，`raw/driftbench` 和 `raw/driftbench-hf`）和 DRIFT-Bench（chreia，arXiv 2605.23940，`raw/drift-bench-z3`）是两个不同的数据集。
- **许可证**：
  - 没有许可证：MultiChallenge、SEQUOR、prior-chat-bias；
  - 没有注明：EvolIF；
  - DriftBench 的公开数据是 CC BY 4.0，其中人工标注文件是 CC BY-NC 4.0；
  - 其余都是 MIT。
- **需要模拟用户的数据集**（Intent-Eval、Evolving Intent、Lost in Conversation、llms-ate-their-words）每次跑出的对话都不同。要在固定的对话上读模型内部，得先生成一批对话存下来。
- `raw/` 里的仓库只读取数据，没有运行其中的代码。

### 建议（未定，等用户决定）

1. 不花钱、马上能看的：driftbench-hf 和 prior-chat-bias，上面已经统计过。
2. 要在 Qwen3-8B 上测“讨论内容”和“篇幅”哪个起作用，最省事的有两条路：
   - reset-is-not-recovery：难度中，不花 API 的钱；
   - 用 `raw/driftbench` 补跑中性组：沿用 12 月的流程，评委要花钱。
3. 要贴近“计划里被否决的内容”，仍然是 Intent-Eval；SEQUOR 的 `replace` 组其次。

## English

Datasets for asking whether discussion changes what a model finally does. On 2026-12-11 we downloaded and inventoried 10 datasets for the J-space experiment. On 2026-12-12, at the user's request, we checked each one for a paired control and rated how hard it is to use under our setup (Qwen3-8B on one rented GPU, DeepSeek as user simulator or judge). We also downloaded and checked 5 more repositories. No model has been run on any of these datasets yet. `./fetch.sh` clones every dataset at a pinned commit into `raw/` (about 1.3 GB, git-ignored).

**Criteria.**
- The context holds content that was discussed but should not decide the final output, and the final output can be scored.
- The same task exists with and without that content, ideally with a length-matched neutral arm, so that content and length can be separated (README §2).
- For J-lens, the misleading content should land on a single token.

**Difficulty** rates the effort for us, not the task difficulty:
- low: results already exist, or fixed user turns with programmatic scoring and no API cost;
- medium: GPU generation plus something we must build (a control arm, an adapter, or a paid DeepSeek judge);
- high: needs a user simulator, separately downloaded source tasks, or an agent-plus-container harness.

**Best candidates.**
- `driftbench-hf` (low, analysis only): the released scores contain the neutral arm. With the Opus 4.6 judge, 6 models and 1,815 rows, full constraint adherence is:
  - single-shot 75.7%;
  - multi-turn "Continue." 79.3%;
  - multi-turn pressure 54.4%;
  - pressure with checkpoints 60.0%.

  Both multi-turn arms average about 35k characters between the first and last user message. On this data, the drop comes from what the discussion says, not its length. The paper notes that "Continue." is not fully neutral. Our own Qwen3-8B DriftBench run used only single-shot and pressure, and the harness supports `multi_turn_neutral`.
- `prior-chat-bias` (low to analyse; medium to rerun on Qwen3-8B; no license): MedQA, 1,000 questions, 14 models' item-level results. In letter format, accuracy is 87.1% with no prior chat, 71.7% when a prior user message names a wrong option, and 82.6% after one prior QA turn about it. The named wrong option is chosen 4.4%, 22.8% and 8.9% of the time. The prompts file is complete.
- `reset-is-not-recovery` (medium, MIT): TruthfulQA-MC and MMLU-Pro, 500 items each, three escalating pressure turns pushing a fixed wrong option, scored by option-label likelihood. It includes a turn-matched neutral control: in the released table, the post-reset gap is 0.303 under pressure versus −0.007 for neutral, over 7 open models × 2 datasets. Item IDs, wrong options and templates are released. Question text comes from Hugging Face, and the neutral-control generator is not in the repo.
- `intent-eval` (medium; maths already runs): clean / neutral / rejected / accepted.
- `drift-bench-z3` (medium): 816 Z3-verified problems. Its runner talks to vLLM directly. There is no single-turn arm, so we would build one.
- `sequor` (medium to high, no license): 200 user-turn sequences shared across all test sets (verified on 1,200 files). `single` versus `replace` isolates superseded constraints. It uses an LLM judge on every turn, so it needs subsampling.
- Others:
  - `pi-llm`: low to medium, sweeps the amount of interference;
  - `lost-in-conversation`: high;
  - `llms-ate-their-words`: CSV statistics only; rerunning is high;
  - `multichallenge`, `statetrack`, `evolving-intent`: no paired control;
  - `evocodebench`: high, needs an agent harness;
  - `evolif`: not recommended.

**Papers without usable data** (paper pages only, numbers not quoted): AFVE-Bench, Dead text or binding clause?, StateWise, Hy-MultiTurn, When Attention Closes, When Users Change Their Minds, SpecPath, TurnFlow, STALE (generator only), Visible but Not Avoided, Beyond the Final Prompt. Planning-Analysis (plan compliance in SWE-agent, about 1.2 GB) was not downloaded.

**Notes.**
- DriftBench (kruthof) and DRIFT-Bench (chreia) are different datasets.
- No license: MultiChallenge, SEQUOR, prior-chat-bias. EvolIF states none. DriftBench data is CC BY 4.0 with CC BY-NC 4.0 annotations. The rest are MIT.
- Datasets that need a simulator produce different dialogues on every run.
- Suggestions above are not decisions.
