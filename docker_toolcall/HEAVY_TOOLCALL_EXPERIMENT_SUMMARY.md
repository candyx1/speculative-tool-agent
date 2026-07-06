# Docker Heavy-Toolcall Speculation: Current Summary

## Core Shift

The project has shifted from exact action prediction/cache reuse to heavy-tool
environment prediction and Docker environment prewarming.

The current framing is:

```text
agent context -> predict future heavy-tool image/environment
              -> scheduler prewarms Docker environment
              -> reduce future toolcall critical-path latency
```

This is a better fit than exact action caching because exact heavy action
prediction remains difficult, while heavy-gate and image/environment prediction
are substantially more useful for Docker prewarming.

## New Contributions

### 1. Environment/Image-Level Speculation

Instead of requiring an exact next action match, the system predicts whether a
future step will need a heavy tool and which Docker image/environment it will
need.

Even when the exact action is wrong, prewarming can still help if the Docker
image is correct. For example, several different actions may share
`python-build`.

### 2. Stateful Docker Toolcall Dataset

The synthetic Docker data was redesigned to be stateful. The next tool is no
longer directly implied by a simple task template; it depends on previous tool
observations.

Important fixes:

- train/dev split is grouped by `session_id`
- BOW history is tokenized, making BOW vs Transformer comparison fairer
- metrics include heavy/late decision subsets instead of only all-step accuracy

### 3. Route-Code Binding Difficulty

The strict stateful dataset now uses random per-session route codes. Each
observation contains several candidate routes, and only the selected code points
to the true next tool.

This prevents models from memorizing fixed mappings such as:

```text
visual_state -> browser_screenshot
relation_check -> sql_query
```

The model must instead bind:

```text
selected code -> current route entry -> tool/image
```

### 4. Scheduler-Centric Evaluation

The scheduler is evaluated separately from the predictor. Predictor metrics show
whether the model can identify heavy environments; scheduler metrics show whether
that imperfect prediction reduces latency.

Current scheduler strategies:

- `baseline`: no speculation
- `single_head`: prewarm only the highest-probability image if above threshold
- `topk_staged`: prefetch/full-warm top-k candidates with staged thresholds
- `expected_gain`: prewarm when expected latency gain exceeds expected warm cost
- `adaptive_budget`: allocate a per-trace speculative warmup budget

### 5. Pure Docker Heavy-Init Workload

The original Docker smoke workload was too light. Baseline latency was already
around 89 ms, leaving little room for speculation to help.

A new `heavy_init_images.json` workload was added. It keeps the same image aliases
but changes Docker behavior:

```text
baseline:
docker run image baseline_command
# initialization + final check happen on the critical path

speculative:
docker create/start long-lived container
docker exec warmup_command
# initialization happens before the real toolcall

actual toolcall:
docker exec actual_command
# only final check remains on the critical path
```

This is still pure Docker. It does not require real browser, database, or torch
dependencies.

## Predictor Results

Dataset: `stateful10k_route_fix`

Primary metric for exact heavy action quality:

```text
heavy_late_tool_top1
```

Results:

| Model | heavy_late_tool_top1 | CI |
|---|---:|---|
| BOW MLP | 0.121 | [0.107, 0.135] |
| RL | 0.324 | [0.305, 0.344] |
| Transformer | 0.349 | [0.329, 0.371] |

Interpretation:

- Transformer/RL are clearly better than BOW on route-code binding.
- The improvement is about +20 to +23 percentage points.
- Exact heavy action prediction is still far from solved.
- This supports environment-level prewarming rather than exact action caching.

Image-level prediction:

| Model | heavy_image_top1 |
|---|---:|
| BOW MLP | 0.470 |
| RL | 0.637 |
| Transformer | 0.628 |

Heavy gate:

| Model | precision | recall |
|---|---:|---:|
| RL | 1.0 | 1.0 |
| Transformer | 1.0 | 1.0 |

Interpretation:

The model is good at deciding whether a future heavy tool is needed. The harder
part is choosing the exact action/image. This is why the scheduler should use
image-level or top-k prewarming.

## Light Docker Smoke Latency

The original lightweight Docker workload had a very fast baseline:

```text
baseline mean = 88.98 ms
baseline p95  = 457.98 ms
```

Scheduler deltas relative to baseline:

| Policy | mean delta | p95 delta | warm hit | wasted cost |
|---|---:|---:|---:|---:|
| single_head | +1.30 ms | +1.78 ms | 0.150 | 0.013 |
| adaptive_budget | +1.71 ms | +2.43 ms | 0.180 | 0.040 |
| expected_gain | +1.58 ms | +3.47 ms | 0.197 | 0.074 |
| topk_staged | +1.58 ms | +3.70 ms | 0.193 | 0.066 |

Interpretation:

The workload is too light. Baseline is already fast, so Docker prewarming cannot
recover enough latency to overcome scheduler/warmup overhead. This workload is
useful as a correctness harness, not as the final latency demonstration.

## Pure Docker Heavy-Init Latency

With `heavy_init_images.json`, baseline becomes meaningfully expensive:

```text
baseline mean = 523.23 ms
baseline p95  = 2657.63 ms
```

Fast parallel sweep result with `policy_workers=20`:

| Policy | mean delta | p95 delta | warm hit | total cost | wasted cost |
|---|---:|---:|---:|---:|---:|
| expected_gain | -123.64 ms | -406.65 ms | 0.190 | 0.577 | 0.163 |
| single_head | -102.97 ms | -424.33 ms | 0.117 | 0.327 | 0.093 |
| topk_staged | -37.05 ms | -193.03 ms | 0.217 | 0.638 | 0.207 |
| adaptive_budget | -8.32 ms | -15.60 ms | 0.173 | 0.195 | 0.056 |

Interpretation:

Once Docker actions include meaningful initialization, speculative warmup starts
to produce visible latency gains. The best current policies are `expected_gain`
and `single_head`.

Important caveat:

This was a parallel sweep with `policy_workers=20`, so CPU/Docker contention is
high. It is good for trend discovery but not final reporting.

## Recommended Final Serial Run

Run the same heavy-init benchmark with low interference:

```bash
python docker_toolcall_experiments.py compare-schedulers \
  --trace-file run_metrics/docker_toolcall_comparison/transformer_action/transformer_action.benchmark_traces.jsonl \
  --images-file heavy_init_images.json \
  --output-tag transformer_heavy_init_serial_v01 \
  --prepare-images \
  --benchmark-repeats 5 \
  --benchmark-sample-size 300 \
  --benchmark-policy-workers 1
```

If the serial run still shows approximately:

```text
mean delta <= -80 ms
p95 delta  <= -300 ms
```

then the heavy Docker speculation direction is strong enough to become the main
experimental result.

## Current Best Story

The strongest narrative is:

```text
Exact future action prediction is difficult, but future heavy environment
prediction is useful. By predicting the likely Docker image/environment and
prewarming it before the actual toolcall, the system can reduce critical-path
latency on heavy Docker workloads. The benefit appears when the workload includes
real initialization cost; lightweight smoke commands are too cheap to show the
effect.
```

## Next Steps

1. Run the serial heavy-init latency benchmark.
2. Tune `single_head` and `expected_gain` thresholds.
3. Add heavy-only and all-trace scheduler summaries side by side.
4. Treat exact action top1 as diagnostic, not the main objective.
5. Present the system as image/environment-level speculative prewarming.

