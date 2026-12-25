# Speculative Tool Agent

A research prototype for speculative tool execution and parallel scheduling in LLM agents.

While the authoritative **normal branch** continues reasoning, a **speculative branch** predicts and asynchronously executes likely `Search` or `Lookup` actions. If the normal branch later selects the same action, the agent reuses the completed tool result instead of executing the tool again.

> **Status:** Research prototype. The current results validate parts of the scheduling mechanism, but they do not establish a statistically significant end-to-end speedup.

## Docker environment lifecycle

[ToolCallSpec](toolcallspec/README.md) combines first-use prewarming with learned
PostgreSQL retirement. It includes the trained model, seven fixed tool schedules
and two experiments covering 84 Docker runs. Inspect the archived measurements
without Docker, API keys or third-party packages.

```bash
python -m toolcallspec summary
```

## Motivation

The latency of a tool-augmented agent comes from both LLM inference and external operations such as search, web access, database queries, or environment startup. A conventional ReAct-style loop is mostly serial:

```text
reasoning -> tool call -> wait -> observation -> next reasoning
```

This project explores a pipelined alternative:

```text
normal reasoning -----------------------------> authoritative action
       \-> candidate prediction
             \-> asynchronous tool execution
                    \-> promotion and result reuse
```

The objective is not to execute as many tools as possible. The scheduler must determine:

1. which candidate actions are worth executing early;
2. whether the result will be ready before the normal branch commits;
3. whether the saved critical-path time exceeds the cost of incorrect speculation;
4. how the policy should adapt to previous hits, misses, and tool latency.

## Main Contributions

- **Dual-branch execution:** preserves an authoritative normal branch while running speculative tool calls concurrently.
- **Promotion hits:** reuses a completed speculative observation when it matches the normal action.
- **Multi-source candidates:** combines LLM-generated actions with pattern-rule proposals and records `pattern`, `llm`, or `pattern+llm` provenance.
- **Structured observations:** converts Wikipedia search and lookup responses into more stable structured context while retaining compatibility paths.
- **Layered candidate selection:** combines heuristic safety filters, a learnable selector, and a cost-aware scheduler.
- **Lightweight policy learning:** supports supervised, PPO-style, and GPPO-style single-step candidate ranking.
- **B-PASTE-inspired scoring:** estimates readiness, critical-path reduction, downstream unlock value, resource interference, and safety risk.
- **Adaptive control:** adjusts candidate count, thresholds, and enabled tool types using online hit and latency statistics.
- **Observability:** records candidate decisions, promotions, ready/wait states, saved tool time, wasted tool time, and run summaries.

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
     ready-result cache + promotion matcher
                    |
          authoritative normal action
```

### Candidate Value

The scheduler estimates more than action similarity:

```text
candidate value =
    expected hit value
  + critical-path reduction
  + downstream unlock value
  - resource interference
  - state and safety penalties
```

This is a lightweight shallow future-branch estimator rather than a complete multi-step branch search.

## Repository Layout

```text
.
├── run.py
├── prompts/
├── src/
│   ├── runner.py
│   ├── scheduler.py
│   ├── adaptive_controller.py
│   ├── pattern_store.py
│   ├── pattern_miner.py
│   ├── pattern_selector.py
│   ├── environment.py
│   ├── llm_client.py
│   └── metrics.py
└── requirements.txt
```

Datasets, trajectories, model outputs, profiles, and experiment logs are intentionally excluded.

## Installation

Python 3.10 or later is recommended.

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

Configure at least one supported provider through environment variables:

```bash
export OPENAI_API_KEY="..."
export OPENROUTER_API_KEY="..."
export GEMINI_API_KEY="..."
export DEEPSEEK_API_KEY="..."
```

Never place real credentials in `src/constants.py`.

## Dataset

The original experiments used HotpotQA-style JSON files. The dataset is not redistributed in this repository. Prepare the required files locally under `data/`, or adapt the loader in `src/environment.py`.

```text
data/
├── hotpot_dev_v1_simplified.json
├── hotpot_train_v1.1_simplified.json
└── hotpot_test_v1_simplified.json
```

Review the original dataset license and redistribution terms before sharing derived files.

## Usage

List all available options:

```bash
python run.py --help
```

Run a small experiment with pattern scheduling:

```bash
python run.py \
  --modelname deepseek-chat \
  --guessmodelname deepseek-chat \
  --hotpotsplit dev \
  --usepatterns
```

Mine patterns and train a supervised selector:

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

The CLI also supports preset comparison, draft-data collection, adaptive tuning, metric aggregation, and plotting.

## Preliminary Result

One 20-sample diagnostic run produced:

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

The scheduler became conservative and improved candidate precision, but candidate recall remained low. A high-scoring Search miss also showed that topic consistency and unlock-value estimation require further work.

## Limitations

- The reported result uses a small diagnostic sample.
- No statistically significant end-to-end latency claim is made.
- Tool latency depends on network and model-provider conditions.
- The current selector reward is primarily local and action-level rather than a full episode return.
- Search and Lookup are mostly read-only; stateful tools require stronger safety, cancellation, and rollback mechanisms.
- A provider-free mock environment and dedicated unit tests are not yet included.

## Roadmap

- Add deterministic mock tools and unit tests.
- Evaluate on larger fixed subsets with controlled provider and model settings.
- Compare serial execution, naive speculation, selector-only scheduling, and cost-aware scheduling.
- Improve topic-consistency features for Search.
- Add explicit resource budgets and cancellation policies.
- Replace imitation-style local rewards with measured end-to-end efficiency rewards.

## Earlier Docker Heavy-Toolcall Extension

This repository also includes a standalone Docker-heavy extension under
[`docker_toolcall/`](docker_toolcall/). It explores a related but more practical
speculation target: predicting future heavy-tool environments/images and
prewarming Docker containers before the authoritative tool call arrives.

The motivation is that exact next-action prediction is often difficult, while
heavy-gate and image/environment prediction can still be useful. If the system
predicts that a future step will need `python-build`, `node-build`, or another
heavy Docker environment, the scheduler can start container initialization early
and reduce future critical-path latency.

Key components:

- `docker_toolcall/generate_stateful_docker_toolcall_data.py`: stateful
  synthetic traces with route-code binding difficulty.
- `docker_toolcall/docker_toolcall_learning.py`: BOW, Transformer, and RL
  predictors for next heavy tool/image.
- `docker_toolcall/docker_toolcall_experiments.py`: preset and scheduler
  comparisons with compact summaries.
- `docker_toolcall/speculative_tool_mvp.py`: Docker scheduler benchmark with
  baseline, single-head, top-k staged, expected-gain, and adaptive-budget
  policies.
- `docker_toolcall/heavy_init_images.json`: pure-Docker heavy-initialization
  workload where speculative warmup can move setup work off the critical path.
- `docker_toolcall/HEAVY_TOOLCALL_EXPERIMENT_SUMMARY.md`: current experiment
  summary, results, and recommended next runs.

Example predictor comparison:

```bash
cd docker_toolcall
python docker_toolcall_experiments.py compare-presets \
  --trace run_metrics/docker_toolcall_runtime_trace_10k_stateful.jsonl \
  --presets bow_mlp_action,transformer_action,rl_action \
  --output-tag stateful10k_route_fix \
  --no-posterior-features \
  --preset-workers 1 \
  --device auto
```

Example Docker heavy-init scheduler comparison:

```bash
cd docker_toolcall
python docker_toolcall_experiments.py compare-schedulers \
  --trace-file run_metrics/docker_toolcall_comparison/transformer_action/transformer_action.benchmark_traces.jsonl \
  --images-file heavy_init_images.json \
  --output-tag transformer_heavy_init_serial_v01 \
  --prepare-images \
  --benchmark-repeats 5 \
  --benchmark-sample-size 300 \
  --benchmark-policy-workers 1
```

Current diagnostic results suggest that Transformer/RL predictors outperform BOW
on heavy-late action prediction in the route-code setting, while image-level
prediction is more useful than exact action prediction for Docker prewarming.
On the pure Docker heavy-init workload, preliminary parallel sweeps showed
hundreds of milliseconds of mean/p95 latency reduction for `expected_gain` and
`single_head` policies. See
[`docker_toolcall/HEAVY_TOOLCALL_EXPERIMENT_SUMMARY.md`](docker_toolcall/HEAVY_TOOLCALL_EXPERIMENT_SUMMARY.md)
for the exact numbers and caveats.

## Upstream and License

This repository is a cleaned research extraction based on the Apache-2.0 project:

- [naimengye/speculative-action](https://github.com/naimengye/speculative-action)
- upstream commit: `dc938b9ef7474caf07fe4ad16549c1fa8c7d268c`

The original Apache-2.0 license is preserved in [LICENSE](LICENSE). Retain upstream attribution when redistributing modified code.

