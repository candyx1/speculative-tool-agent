# ToolCallSpec

**ToolCallSpec overlaps Docker startup with LLM inference and learns when to release idle containers.** An agent running a Python script and its tests can use the same environment for both calls. Even before the agent has chosen a test file or finished writing the command, it can start Python and load the dependencies.

The scheduler makes two decisions. **Which environment will the agent need next?** After the call, **how long should it stay warm?**

## How it works

```text
               ┌─ Agent ─────── Generate tool arguments ──┐
Task + history ┤                                          ├─ Execute tool
               └─ Scheduler ─── Prepare environment ───────┘       │
                                                                  ▼
               Keep warm or release ◀──── Estimate reuse ◀── Tool result
```

### 1. Predict the environment and prepare it in parallel

The scheduler uses the task, recent observations and available environments to choose what to start. For example, reading a project's SQL export instructions can trigger PostgreSQL initialization while the agent works out the query. The [replay runtime](toolcallspec/runtime.py) uses context rules for this first preparation.

The [container pool](toolcallspec/pool.py) manages two reusable slots per session. A ready container serves the request immediately. If preparation is still underway, the request can start a temporary container without waiting for the background job. Only the agent's actual request executes the tool.

### 2. Predict reuse after a call

The [reuse model](toolcallspec/model.py) combines task context, call history and [22 execution features](toolcallspec/state.py), including idle time, recent edits and check results. It estimates the probability of another PostgreSQL request within **120 seconds**, accounting for the possibility that the task finishes first.

The runtime keeps the database warm when another query is likely. It releases a container after at least **5 idle seconds** when predicted reuse is **20% or lower** and no request is active or queued. The database in these tasks is a read-only projection of workspace files, so the pool can rebuild it on demand.

## Experiments

### Environment prediction and launch latency

| Experiment | Result |
|---|---|
| Transformer environment prediction on calibration tasks from real codebases | **92.5% accuracy** |
| Controlled Docker benchmark with 1,000 synthetic sessions | **19.5% lower mean** and **17.1% lower p95** launch latency versus on-demand startup |

In the [launch benchmark](https://github.com/candyx1/speculative-tool-agent/blob/efcf189c354c7cbe3ae5174f937281352be20613/docker_toolcall/speculative_tool_mvp.py), prewarming brought mean startup time from **2.64 s to 2.12 s** and p95 from **5.40 s to 4.48 s**.

### Container retention on recorded tool calls

The [replay engine](toolcallspec/replay.py) runs seven recorded traces from two projects, `packaging` and `ts-pattern`. Each policy receives the same tool arguments and request schedule in a fresh workspace. The runner checks the exported rows and the final page rendered in Chromium.

In the first round, learned retention reduced cumulative container memory use by **27%** compared with keeping containers alive. Mean response time for follow-up PostgreSQL requests fell by **92.60%** versus a 5-second timeout and **86.58%** versus a 30-second timeout.

| First round · 28 Docker runs | Memory (MiB·s) | Mean follow-up response | Rebuilds | Passed |
|---|---:|---:|---:|---:|
| Keep until task completion | 4,830 | 0.092 s | 0 | 7/7 |
| Release after 5 s idle | 1,496 | 3.724 s | 10 | 7/7 |
| Release after 30 s idle | 3,685 | 2.054 s | 6 | 7/7 |
| **Learned retention** | **3,526** | **0.276 s** | **1** | **7/7** |

Memory and latency are averages with equal weight per task. Memory is measured in MiB·s, so releasing a 100 MiB container 10 seconds earlier saves 1,000 MiB·s. Across [both rounds](toolcallspec/results/retention.csv), learned retention passed **14/14** runs with only **two rebuilds**.

### Combining prewarming and retention

The [combined experiment](toolcallspec/results/fusion.csv) tested how the two decisions work together. With learned retention enabled, rule-based prewarming cut mean time to the first PostgreSQL response from **6.32 s to 0.10 s**. With prewarming enabled, learned retention reduced memory by **20.72%** compared with keeping containers alive. All 28 runs passed.

## Quick start

From the repository root, use Python 3.11+ to summarize all 84 recorded runs and evaluate the included reuse model. No API key is required.

```bash
python -m toolcallspec summary
python -m pip install -r requirements.txt
python -m toolcallspec evaluate
```

To [train the reuse model](toolcallspec/train.py) on the included development data, run `python -m toolcallspec train --output outputs/model.json.gz`.

### Run a Docker replay

Use a local Linux Docker daemon with cgroup v2 for resource measurements. Build the three dependency images once, then run one trace with compressed request intervals.

```bash
for target in python-build node-build browser-playwright; do
  docker build --target "$target" -t "toolcallspec/$target" - < toolcallspec/Dockerfile
done
docker pull postgres:16-alpine
python -m toolcallspec replay --speed 4
```

Omit `--speed` to preserve the recorded timing. To compare the retention policies on all seven traces and save per-run measurements, use a fresh output directory.

```bash
python -m toolcallspec replay --trace all --policy retain ttl5 ttl30 learned20 --output outputs/retention
```

Based on [speculative-action](https://github.com/naimengye/speculative-action/tree/dc938b9ef7474caf07fe4ad16549c1fa8c7d268c) · [Apache 2.0 license](LICENSE)
