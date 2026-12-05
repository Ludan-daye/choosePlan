# Intent-Eval reproduction with the DeepSeek API / 用 DeepSeek API 复现 Intent-Eval

## 中文

### 做了什么

2026年12月4日，用 DeepSeek API 复现 [Intent-Eval](https://github.com/junle-chen/intent)（[arXiv 2610.06496](https://arxiv.org/abs/2610.06496)）里“提议后被否决”会拉低正确率的现象。

- 代码基于上游提交 `27f201e`，只改了 `src/chat.py`，改动见 `chat.patch`。
- 被测模型和模拟用户都是 `deepseek-flash`，关闭思考模式。
- 模拟用户温度 0.3，被测模型温度 0。
- 每题四种情况：原题（clean）、只讨论不给替代值（neutral）、提议后被否决（discussed）、提议被接受（revision）。
- 只给最后一次回答打分。
- 两个领域：数学 103 题，工具调用（actions）104 题。

### 对 `src/chat.py` 的两处修改

1. 新增环境变量 `INTENT_OPENAI_EXTRA_BODY`，用来给 DeepSeek 传 `{"thinking": {"type": "disabled"}}`。
2. DeepSeek 没有 vLLM 的 `/tokenize` 接口，调用会返回 401。API 模式下改为按“3 个字符约等于 1 个 token”估算剩余长度，上限仍是论文用的 32768。

### 结果

数学（`results_deepseek-flash/math/summary.txt`）：

| 情况 | 正确率 | 比原题 | 变错 | 变对 |
| --- | --- | --- | --- | --- |
| 原题 | 87.4% | — | — | — |
| 只讨论 | 79.6% | −7.8 | 13 | 5 |
| 提议后被否决 | 68.0% | −19.4 | 22 | 2 |
| 提议被接受 | 69.9% | −17.5 | 21 | 3 |

- 提议后被否决时，原题做对、这里做错的 22 道题中，有 12 道是按被否决的值作答。
- 22 对 2 的配对检验（McNemar 精确检验）p≈4×10⁻⁵。

工具调用领域没有复现：原题正确率只有 32.7%，几种情况之间看不出差别。原因是模型每一轮只输出最新的一个调用，不符合评分要求。

### 文件

| 文件 | 内容 |
| --- | --- |
| `run_deepseek.sh` | 启动脚本。从 `~/.config/intent_eval/deepseek_key` 读取密钥，仓库里没有密钥 |
| `summarize_repro.py` | 按情况汇总正确率，以及和原题逐题比较的变错、变对数 |
| `chat.patch` | 对上游 `src/chat.py` 的改动 |
| `results_deepseek-flash/{math,actions}/full.jsonl` | 每段对话的完整记录和评分 |
| `results_deepseek-flash/{math,actions}/manifest.json`、`commands.json` | 运行参数 |
| `results_deepseek-flash/{math,actions}/*_1204_*.json` | Intent-Eval 自己的汇总 |
| `results_deepseek-flash/{math,actions}/summary.txt` | `summarize_repro.py` 的输出 |

### 复现

1. 下载上游代码，切到提交 `27f201e`，在仓库根目录运行 `git apply chat.patch`。
2. 把 `run_deepseek.sh` 和 `summarize_repro.py` 放进上游代码的根目录。
3. 运行 `./run_deepseek.sh multi runs/deepseek-flash_math --domains math`。

费用约 17 元人民币（两个领域合计）。

## English

### What was done

On 2026-12-04 we reproduced, with the DeepSeek API, the [Intent-Eval](https://github.com/junle-chen/intent) ([arXiv 2610.06496](https://arxiv.org/abs/2610.06496)) finding that a proposal rejected mid-dialogue lowers accuracy.

- The code is upstream commit `27f201e`; only `src/chat.py` is changed (see `chat.patch`).
- The assistant and the simulated user are both `deepseek-flash` with thinking disabled.
- The user simulator runs at temperature 0.3 and the assistant at temperature 0.
- Each task has four conditions: clean, neutral (discussion without an alternative value), discussed (proposal rejected) and revision (proposal accepted).
- Only the final response is scored.
- Domains: math (103 tasks) and actions (104 tasks).

### Patch to `src/chat.py`

1. A new environment variable, `INTENT_OPENAI_EXTRA_BODY`, sends `{"thinking": {"type": "disabled"}}` to DeepSeek.
2. DeepSeek has no vLLM `/tokenize` endpoint (it returns 401). In API mode the remaining context is estimated at 3 characters per token against the paper's 32768-token limit.

### Results

Math (`results_deepseek-flash/math/summary.txt`):

| Condition | Accuracy | vs clean | Lost | Gained |
| --- | --- | --- | --- | --- |
| clean | 87.4% | — | — | — |
| neutral | 79.6% | −7.8 | 13 | 5 |
| discussed | 68.0% | −19.4 | 22 | 2 |
| revision | 69.9% | −17.5 | 21 | 3 |

- Of the 22 discussed tasks that clean got right and discussed got wrong, 12 were answered with the rejected value.
- The exact McNemar p-value for 22 lost vs 2 gained is about 4×10⁻⁵.

Actions was not reproduced. Clean accuracy is only 32.7% and the conditions do not differ, because the model emits only the latest call in each turn, which the scorer does not accept.

### Files

| File | Contents |
| --- | --- |
| `run_deepseek.sh` | Launcher. Reads the key from `~/.config/intent_eval/deepseek_key`; no key is in the repo |
| `summarize_repro.py` | Accuracy per condition, plus lost and gained counts against clean |
| `chat.patch` | Change to upstream `src/chat.py` |
| `results_deepseek-flash/{math,actions}/full.jsonl` | Every dialogue with its score |
| `results_deepseek-flash/{math,actions}/manifest.json`, `commands.json` | Run settings |
| `results_deepseek-flash/{math,actions}/*_1204_*.json` | Intent-Eval's own summaries |
| `results_deepseek-flash/{math,actions}/summary.txt` | Output of `summarize_repro.py` |

### Reproducing

1. Clone upstream, check out commit `27f201e` and run `git apply chat.patch` in its root.
2. Copy `run_deepseek.sh` and `summarize_repro.py` into the upstream root.
3. Run `./run_deepseek.sh multi runs/deepseek-flash_math --domains math`.

Both domains together cost about 17 CNY.
