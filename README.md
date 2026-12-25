# ToolCallSpec

**ToolCallSpec prepares Docker environments while a coding agent is still generating tool arguments.** It predicts which environment the agent will need, then learns how long to keep it ready between calls.

A Python script and a test suite can share the same interpreter and dependencies. The agent may still be choosing a test file when the project’s README already tells us which environment to prepare. ToolCallSpec uses that head start to move container startup off the critical path.

[Core implementation](toolcallspec/) · [Results](#results) · [Quick start](#quick-start) · [Replay a task](#replay-a-task)

## Two queries, 56 seconds apart

In a [`ts-pattern` task](toolcallspec/fixtures/ts-pattern/ticket.md), an agent investigates why a report includes paid transactions but drops declined ones. Its first fix brings back declined transactions and accidentally includes unknown outcomes. The agent checks the page, narrows the SQL filter, and runs the export again.

| Time | Agent action | What the scheduler can learn |
| ---: | --- | --- |
| 8 s | Reads the project instructions | The export check uses PostgreSQL. Setup can begin. |
| 41 s | Runs the SQL export | The database has served its first request. |
| 57 s | Opens the report in Chromium | The agent is checking the output and may revise the query. |
| 91 s | Restricts `report.sql` to `paid` and `declined` | Another export is likely. |
| 97 s | Reruns the SQL export | A warm database can serve the request immediately. |

With a 30-second timeout, the database shut down while the agent was inspecting the report. In the [first replay round](toolcallspec/results/retention.csv), the second request took **5.79 s** including the rebuild. The learned policy kept PostgreSQL warm and served the same request in **90 ms**.

## How the scheduler works

1. **Predict the environment.** The replay scheduler scores Python, Node.js, and PostgreSQL from the task and recent tool outputs. A mention of `pytest` or a SQL export can trigger preparation before the agent finishes writing the command.
2. **Prepare it in parallel.** A background worker starts Docker and loads dependencies. Each session has two reusable slots. The agent supplies the actual command, which runs in a ready container or a temporary one if preparation is still in progress.
3. **Estimate reuse.** After a database call, a model combines recent edits and check results with 22 execution features. It estimates the probability that another query arrives within **120 seconds** and before the task ends.
4. **Release idle containers.** The scheduler releases a database when predicted reuse falls to **20% or less**, it has been idle for at least **5 seconds**, and no call is active or queued. Each database reads from workspace files, so the runtime can recreate it on demand.

## Results

### How much startup time can prediction save?

| Experiment | Evaluation | Result |
| --- | --- | --- |
| Environment prediction | Transformer on calibration tasks from real codebases | **92.5% accuracy** |
| Mean launch latency | On-demand startup → prewarming | **2.64 s → 2.12 s** (19.5% lower) |
| p95 launch latency | On-demand startup → prewarming | **5.40 s → 4.48 s** (17.1% lower) |

The [launch benchmark](https://github.com/candyx1/speculative-tool-agent/blob/efcf189c354c7cbe3ae5174f937281352be20613/docker_toolcall/speculative_tool_mvp.py) ran 1,000 synthetic sessions with real Docker containers.

### When is a warm container worth the memory?

The replay engine runs [seven recorded traces](toolcallspec/assets/schedules.json) from `packaging` and `ts-pattern`. Each policy receives the same calls at the same scheduled times in a fresh workspace. The runner checks the exported rows and the page rendered in Chromium.

| Retention policy · first round | Memory (MiB·s) | Mean follow-up SQL response | Rebuilds | Passed |
| --- | ---: | ---: | ---: | ---: |
| Keep until completion | 4,830 | 0.092 s | 0 | 7/7 |
| Release after 5 s idle | 1,496 | 3.724 s | 10 | 7/7 |
| Release after 30 s idle | 3,685 | 2.054 s | 6 | 7/7 |
| **Learned retention** | **3,526** | **0.276 s** | **1** | **7/7** |

Memory measures container usage over time. Releasing a 100 MiB container 10 seconds earlier saves 1,000 MiB·s. Memory and latency averages give each task equal weight.

- **Lower memory use.** Learned retention saved **27%** of cumulative container memory compared with keeping every container alive until completion.
- **Faster follow-up queries.** Mean response time fell by **92.60%** versus the 5-second timeout and **86.58%** versus the 30-second timeout. Across [both rounds](toolcallspec/results/retention.csv), learned retention passed **14/14** runs with only **two rebuilds**.
- **Faster first queries.** With learned retention enabled, prewarming cut mean time to the first PostgreSQL response from **6.32 s to 0.10 s**. With prewarming enabled, the learned policy saved **20.72%** of memory versus keeping containers alive. All [28 combined runs](toolcallspec/results/fusion.csv) passed.

## Quick start

From the repository root, use Python 3.11 or later to summarize all 84 archived Docker runs. The summary uses the standard library. Install NumPy to evaluate the included reuse model or train a new one.

```bash
python -m toolcallspec summary
python -m pip install -r requirements.txt
python -m toolcallspec evaluate
python -m toolcallspec train --output outputs/model.json.gz
```

## Replay a task

Use a Linux Docker host with cgroup v2. Build the three dependency images once, then replay the `ts-pattern` example with the intervals between requests shortened by a factor of four.

```bash
for target in python-build node-build browser-playwright; do
  docker build --target "$target" -t "toolcallspec/$target" - < toolcallspec/Dockerfile
done
docker pull postgres:16-alpine
python -m toolcallspec replay --speed 4
```

To compare all four retention policies at the original request times, choose a fresh output directory.

```bash
python -m toolcallspec replay --trace all --policy retain ttl5 ttl30 learned20 \
  --output outputs/retention
```

## Core modules

| Module | Role |
| --- | --- |
| [Context](toolcallspec/context.py) | Extracts evidence from task instructions, edits, and tool results |
| [Runtime](toolcallspec/runtime.py) and [container pool](toolcallspec/pool.py) | Schedule background preparation, assign containers, and protect active calls |
| [State](toolcallspec/state.py) and [reuse model](toolcallspec/model.py) | Estimate when the next query or task completion will occur |
| [Training](toolcallspec/train.py) | Fits the reuse model and calibrates its probabilities |
| [Replay](toolcallspec/replay.py) and [results](toolcallspec/results.py) | Run fixed schedules, check outputs, and aggregate measurements by task |

Based on [speculative-action](https://github.com/naimengye/speculative-action/tree/dc938b9ef7474caf07fe4ad16549c1fa8c7d268c) · [Apache License 2.0](LICENSE)
