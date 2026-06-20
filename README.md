# Speculative Tool Agent

面向 LLM Agent 的投机式工具调用与并行调度研究原型。系统在 authoritative normal 分支继续推理的同时，提前生成并异步执行可能的 `Search` / `Lookup` 动作；当 normal 分支随后选择相同动作时，直接复用已完成的工具结果，从而尝试缩短端到端关键路径。

> Status: research prototype. 当前结果用于验证调度机制，不代表已经在大规模 benchmark 上获得稳定加速。

## Motivation

工具增强 Agent 的延迟不仅来自 LLM 推理，还来自搜索、网页访问、数据库或代码环境的启动与执行。传统 ReAct 风格流程通常严格串行：

```text
reasoning -> tool call -> wait -> observation -> next reasoning
```

本项目尝试将其改造成：

```text
normal reasoning ---------------------------> authoritative action
       \-> speculative candidates -> async tool execution -> promotion/reuse
```

核心问题不是“尽可能多地提前调用工具”，而是：

1. 哪些候选值得提前执行？
2. 候选能否在 normal 分支提交动作前完成？
3. 命中带来的关键路径收益是否大于误投机产生的资源浪费？
4. 如何让调度器从历史命中与失败中自适应？

## Main Contributions

- **双分支并行执行**：normal 分支保持 authoritative，speculative 分支异步执行候选工具调用。
- **Promotion hits**：候选与 normal action 一致时，复用已完成的 observation，而不是重复调用工具。
- **多源候选**：统一融合 LLM-generated candidates 与 pattern-rule candidates，并记录 `pattern`、`llm`、`pattern+llm` 来源。
- **结构化 observation**：将 Wikipedia Search/Lookup 结果转为更稳定的结构化上下文，同时保留兼容路径。
- **分层筛选与排序**：启发式安全过滤、可学习 selector、成本感知 scheduler 共同决定实际执行的候选。
- **轻量策略学习**：支持 supervised、PPO 和 GPPO 风格的单步候选排序。
- **B-PASTE-style scoring**：综合 ready probability、critical-path reduction、unlock value、interference 与 safety penalty。
- **自适应控制**：根据在线命中、ready、浪费时间等统计动态调整候选数量、阈值和工具类型。
- **可观测性**：记录 candidate、monitor、promotion、saved/wasted tool time 和 run summary。

## Architecture

```text
Question + History + Structured Observation
                    |
          +---------+----------+
          |                    |
   LLM candidates       Pattern candidates
          |                    |
          +------ merge/dedupe-+
                    |
          heuristic safety gates
                    |
       selector + cost-aware scheduler
                    |
          async Search / Lookup workers
                    |
     ready result cache + promotion matcher
                    |
          authoritative normal action
```

### Candidate score

调度器在命中概率之外，还估计候选是否真正缩短关键路径。当前轻量评分包含：

```text
score =
  expected hit value
  + critical path reduction
  + downstream unlock value
  - resource interference
  - state/safety penalty
```

这不是完整的多步 branch search，而是一个可解释、低成本的浅层 future-branch estimator。

## Repository Layout

```text
.
├── run.py                  # CLI entry point
├── prompts/                # prompt templates
├── src/
│   ├── runner.py           # normal/speculative orchestration
│   ├── scheduler.py        # cost-aware and B-PASTE-style scoring
│   ├── pattern_store.py    # mined pattern storage and matching
│   ├── pattern_miner.py    # trajectory pattern mining
│   ├── pattern_selector.py # supervised/PPO/GPPO selector
│   ├── adaptive_controller.py
│   ├── environment.py      # Wikipedia Search/Lookup environment
│   ├── llm_client.py       # model-provider clients
│   └── metrics.py          # latency, hit and reward metrics
└── requirements.txt
```

Large datasets, trajectories, run logs and model outputs are intentionally excluded.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## API Configuration

At least one supported provider key is required. Keys are read from environment variables:

```bash
export OPENAI_API_KEY="..."
export OPENROUTER_API_KEY="..."
export GEMINI_API_KEY="..."
export DEEPSEEK_API_KEY="..."
```

Do not put real keys in `src/constants.py`.

## Dataset

The original experiments used HotpotQA-style JSON files. Dataset files are not redistributed in this repository. Prepare the required split locally under `data/`, or modify the loader in `src/environment.py`.

```text
data/
├── hotpot_dev_v1_simplified.json
├── hotpot_train_v1.1_simplified.json
└── hotpot_test_v1_simplified.json
```

Check the HotpotQA license and terms before redistributing derived files.

## Running

Inspect all flags:

```bash
python run.py --help
```

Run a small normal/speculative experiment:

```bash
python run.py \
  --modelname deepseek-chat \
  --guessmodelname deepseek-chat \
  --hotpotsplit dev \
  --usepatterns
```

Train a selector from mined patterns:

```bash
python run.py \
  --minepatterns \
  --trainselector \
  --selectoralgorithm supervised
```

Alternative selector objectives:

```bash
python run.py --trainselector --selectoralgorithm ppo
python run.py --trainselector --selectoralgorithm gppo
```

The CLI contains additional switches for preset comparison, draft-data collection, adaptive tuning, metric aggregation and plotting.

## Stage Result

One small 20-sample diagnostic run produced:

| Metric | Value |
|---|---:|
| Executed speculative candidates | 6 |
| Candidate hits | 2 |
| Candidate hit rate | 33.3% |
| Candidate ready rate | 100% |
| Search hit rate | 66.7% |
| Estimated saved tool time | 2.50 s |
| Estimated wasted tool time | 1.91 s |
| Estimated net tool-time saving | 0.59 s |

Interpretation: the scheduler became conservative and improved candidate precision, but recall remained low. A high-scoring Search miss also showed that topic consistency and unlock-value estimation require further work.

## Limitations

- Current reported result uses a very small diagnostic sample.
- No statistically significant end-to-end latency claim is made.
- Tool latency depends on network and provider conditions.
- The selector reward is primarily local/action-level rather than full episode return.
- Search/Lookup are mostly read-only; stateful tools require stronger safety and rollback mechanisms.
- Unit tests and a provider-free mock environment are planned.

## Roadmap

- Add deterministic mock tools and unit tests.
- Evaluate on larger HotpotQA subsets with fixed provider/model settings.
- Compare serial, naive speculation, selector-only and cost-aware scheduling.
- Improve topic-consistency features for Search.
- Add resource budgets and cancellation policies.
- Replace local imitation-style reward with measured end-to-end efficiency reward.

## Upstream and License

This repository is a cleaned research extraction based on the Apache-2.0 project:

- `naimengye/speculative-action`
- upstream commit: `dc938b9ef7474caf07fe4ad16549c1fa8c7d268c`

The original Apache-2.0 license is preserved in [LICENSE](LICENSE). Please retain upstream attribution when redistributing modified code.

