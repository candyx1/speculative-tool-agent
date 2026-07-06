# Docker Heavy-Tool Interface

All commands below assume:

```bash
cd docker_toolcall
```

This repo now has two Docker paths.

## Online Agent Path

`minimal_act_loop.py` exposes Docker-backed tools:

- `run_pytest`
- `run_python`
- `run_shell_in_docker`

The runtime receives `tool_posterior` at each thinking step. If a predicted tool maps to a Docker image, `pattern_aware_runtime.py` starts a container-level warmup:

1. `docker pull` if needed
2. `docker create` an idle container
3. `docker start` the idle container
4. real tool call uses `docker exec` when the warm container is ready
5. fallback uses `docker run --rm`

Run a minimal Docker smoke check:

```bash
python minimal_act_loop.py --task "docker smoke" --model-backend keyword --json
```

Inspect:

```bash
cat runtime_trace.jsonl
```

Important fields:

- `warmup_level`
- `container_status`
- `container_ready`
- `used_prewarmed_container`
- `duration_ms`

Run focused checks for the Docker MVP code:

```bash
python minimal_act_loop.py --task "run tests in this repo" --model-backend keyword --json
```

In the keyword demo this compiles the root Docker MVP files inside the warm Python
container. It intentionally does not run `pytest .`, because this repository
contains several unrelated experiment projects with their own missing optional
dependencies. To run full pytest collection anyway, ask explicitly:

```bash
python minimal_act_loop.py --task "pytest ." --model-backend keyword --json
```

## Offline Benchmark Path

Generate synthetic posterior traces:

```bash
python generate_docker_traces.py --n 100 --output docker_traces.generated.jsonl
```

Run the benchmark:

```bash
python speculative_tool_mvp.py \
  --images-file example_images.json \
  --trace-file docker_traces.generated.jsonl \
  --prepare-images
```

The key metrics are:

- `mean_launch_ms`
- `p95_launch_ms`
- `warm_hit`
- `full_ready`
- `wasted_cost`
- `total_cost`

## Data -> Training -> Evaluation Path

Collect runtime traces from task prompts:

```bash
python collect_docker_toolcall_data.py \
  --tasks-file docker_toolcall_tasks.example.jsonl \
  --trace-output run_metrics/docker_toolcall_runtime_trace.jsonl \
  --model-backend keyword
```

Build supervised next-tool/image examples:

```bash
python docker_toolcall_learning.py build-dataset \
  --trace run_metrics/docker_toolcall_runtime_trace.jsonl \
  --runtime-config example_runtime_config.json \
  --output run_metrics/docker_toolcall_dataset.jsonl \
  --include-none
```

Train the next-action predictor. The default target is `tool`, so the model
learns `P(next_action)` first; image probabilities are derived afterward through
`tool_to_image`. The current implementation is a `bow_mlp` baseline. For the
main context-to-action setting, use `--no-posterior-features` so the model only
sees task text, thought text, and tool history instead of planner posterior
shortcuts.

```bash
python docker_toolcall_learning.py train \
  --dataset run_metrics/docker_toolcall_dataset.jsonl \
  --runtime-config example_runtime_config.json \
  --target-label tool \
  --no-posterior-features \
  --model-output run_metrics/docker_toolcall_mlp.json \
  --metrics-output run_metrics/docker_toolcall_mlp.metrics.json
```

Evaluate classification quality:

```bash
python docker_toolcall_learning.py evaluate \
  --dataset run_metrics/docker_toolcall_dataset.jsonl \
  --model run_metrics/docker_toolcall_mlp.json \
  --runtime-config example_runtime_config.json
```

Export predicted image posterior traces for the real Docker benchmark. This
aggregates action probabilities into Docker image probabilities without
renormalizing away `__none__`, so low heavy-tool confidence stays low.

```bash
python docker_toolcall_learning.py export-benchmark-traces \
  --dataset run_metrics/docker_toolcall_dataset.jsonl \
  --model run_metrics/docker_toolcall_mlp.json \
  --runtime-config example_runtime_config.json \
  --images-file example_images.json \
  --output run_metrics/docker_toolcall_predicted_traces.jsonl \
  --launch-step 4 \
  --posterior-repeat 4
```

Then measure actual Docker latency/cost:

```bash
python speculative_tool_mvp.py \
  --images-file example_images.json \
  --trace-file run_metrics/docker_toolcall_predicted_traces.jsonl \
  --prepare-images
```

The primary training label is `label_tool`: heavy actions such as `run_pytest`
and `run_node` are predicted directly, while ordinary/non-Docker actions are
collapsed to `__none__`. `label_image` is a derived execution target for Docker
prewarm, such as `python-build` or `node-build`.

Report metrics in three layers:

- Action prediction: `tool_top1_accuracy`, `tool_topk_accuracy`
- Heavy gate: `heavy_gate_precision`, `heavy_gate_recall`, `heavy_gate_confusion`
- Docker image on heavy examples only: `heavy_image_top1_accuracy`,
  `heavy_image_topk_accuracy`

For a final paper-quality predictor, keep the same dataset schema but replace the
`bow_mlp` baseline with a sequence/hidden-state model, e.g. an LLM hidden-state
probe, a small Transformer over recent thoughts/tool history, or a LoRA adapter
trained to output next-action logits.

The built-in deep-learning presets are:

```bash
python docker_toolcall_experiments.py compare-presets \
  --trace run_metrics/docker_toolcall_runtime_trace_10k_hard.jsonl \
  --presets transformer_action,rl_action \
  --output-tag deep10k_hard_context \
  --preset-workers 1 \
  --bootstrap 200 \
  --no-posterior-features \
  --device auto
```

`transformer_action` trains a Transformer sequence classifier over
task/thought/history. `rl_action` first does supervised warm start, then applies
a policy-gradient reward fine-tuning stage for next-action correctness. These
presets require PyTorch.

Training device behavior:

- `--device auto`: use CUDA if available, otherwise CPU.
- `--device cuda`: require CUDA.
- `--device cpu`: force CPU.
- `--data-parallel`: wrap the Transformer/RL model with `torch.nn.DataParallel`
  when multiple CUDA devices are visible.

For GPU models, keep `--preset-workers 1` unless you deliberately want multiple
training jobs to compete for the same GPU. For CPU BOW baselines, preset-level
parallelism with `--preset-workers 2` or `--preset-workers 3` is usually fine.

The same learning-side steps can be run as one command:

```bash
python docker_toolcall_learning.py pipeline \
  --trace run_metrics/docker_toolcall_runtime_trace.jsonl \
  --runtime-config example_runtime_config.json \
  --images-file example_images.json \
  --output-dir run_metrics/docker_toolcall_pipeline \
  --include-none \
  --target-label tool \
  --launch-step 4 \
  --posterior-repeat 4
```

## Stateful Mock Data Generation

For predictor experiments, prefer the stateful generator. It makes the next
action depend on prior observations in `thinking_step.history` instead of
placing the answer directly in the task template.

```bash
python generate_stateful_docker_toolcall_data.py \
  --n 10000 \
  --difficulty strict \
  --tasks-output data/docker_toolcall_tasks_10k_stateful.jsonl \
  --trace-output run_metrics/docker_toolcall_runtime_trace_10k_stateful.jsonl
```

The default `--posterior-mode empty` removes planner posterior features, so the
predictor must learn from task, thought, and observation history:

```bash
python docker_toolcall_experiments.py compare-presets \
  --trace run_metrics/docker_toolcall_runtime_trace_10k_stateful.jsonl \
  --presets bow_mlp_action,transformer_action,rl_action \
  --output-tag stateful10k_context \
  --no-posterior-features
```

The generated scenarios mix Python, Node, browser, SQL, and non-heavy negative
cases. A typical trace first lists files, then reads or navigates based on that
observation, and only then reaches the heavy action. This is closer to real
agent data than the old hard mock set because the decisive signal is in the
state history.

`--difficulty strict` is the default. It uses mixed-workspace examples, generic
thought text, random per-session route codes, grouped train/dev splitting by
`session_id`, and summary metrics for heavy/late decision steps. The random
route-code format prevents models from memorizing a fixed token such as
`visual_state -> browser_screenshot`; the model must bind the selected code to
the matching route entry in the current observation.

For model-quality claims, prefer `heavy_tool_top1`, `late_tool_top1`, and
`heavy_late_tool_top1` over the all-step `tool_top1`, because the all-step score
includes easy setup actions such as `list_files` and `read_file`.

## Large Template Mock Data Generation

For fast predictor development, generate a large synthetic task file plus a
mock runtime trace:

```bash
python generate_docker_toolcall_data.py \
  --n 10000 \
  --difficulty hard \
  --tasks-output data/docker_toolcall_tasks_10k_hard.jsonl \
  --trace-output run_metrics/docker_toolcall_runtime_trace_10k_hard.jsonl
```

The generated trace has the same event schema consumed by
`docker_toolcall_learning.py` and `docker_toolcall_experiments.py`, so it can be
used immediately:

```bash
python docker_toolcall_experiments.py compare-presets \
  --trace run_metrics/docker_toolcall_runtime_trace_10k_hard.jsonl \
  --output-tag mock10k_hard \
  --no-posterior-features
```

`--difficulty hard` removes direct action/image words from the heavy-tool
context and defaults to an empty planner posterior, but it is still a template
dataset. Use it for scaling checks, classifier debugging, action/image label
metrics, and heavy-gate false-positive analysis. Use the stateful generator
above for serious BOW-vs-DL comparisons. Neither synthetic set should be
reported as a real latency result by itself. For latency, export benchmark
traces from the trained predictor and run Docker on a sampled subset:

```bash
python docker_toolcall_experiments.py compare-presets \
  --trace run_metrics/docker_toolcall_runtime_trace_10k_hard.jsonl \
  --output-tag mock10k_hard_docker_sample \
  --no-posterior-features \
  --run-docker-benchmark \
  --prepare-images \
  --benchmark-repeats 5
```

## HotpotQAv2-Style Preset Comparison

Run the bundled preset comparison:

```bash
python docker_toolcall_experiments.py compare-presets \
  --trace run_metrics/docker_toolcall_runtime_trace.jsonl \
  --runtime-config example_runtime_config.json \
  --images-file example_images.json \
  --output-dir run_metrics/docker_toolcall_comparison \
  --output-tag v01 \
  --no-posterior-features
```

This writes:

- `docker_preset_comparison__v01.json`: preset metrics and artifact paths
- `docker_preset_comparison__v01__debug.json`: dataset split, predictions,
  wrong/gate cases, and per-preset artifact pointers
- one subdirectory per preset containing model, prediction records, and benchmark
  traces

Benchmark traces include both true heavy-tool examples and `__none__` examples.
For `__none__`, no real Docker tool is launched; any predicted prewarm is charged
as wasted speculative cost. This makes heavy-gate false positives visible in the
Docker cost metrics instead of only in classification metrics.

To also run the real Docker latency benchmark for every preset, add:

```bash
--run-docker-benchmark --prepare-images --benchmark-repeats 5 --benchmark-policy-workers 5
```

`benchmark-repeats` repeats the Docker benchmark and reports latency deltas
relative to that preset's baseline, which is much less misleading than reading a
single noisy six-trace run.

There are two independent parallelism knobs:

- `--preset-workers`: parallelizes model presets in `compare-presets`.
- `--benchmark-policy-workers`: parallelizes scheduler strategies inside each
  Docker benchmark, e.g. `baseline`, `single_head`, `topk_staged`,
  `expected_gain`, and `adaptive_budget`.

For GPU predictor training, keep `--preset-workers 1` unless you want multiple
models to compete for the same GPU. For scheduler latency sweeps, use
`--benchmark-policy-workers 3` or `--benchmark-policy-workers 5` after the Docker
images are already prepared.

Scheduler-only comparison can be run on any exported benchmark trace:

```bash
python docker_toolcall_experiments.py compare-schedulers \
  --trace-file run_metrics/docker_toolcall_comparison/bow_mlp_action/bow_mlp_action.benchmark_traces.jsonl \
  --images-file example_images.json \
  --output-tag bow_mlp_action_sched_v01 \
  --prepare-images \
  --benchmark-repeats 5 \
  --benchmark-sample-size 100 \
  --benchmark-policy-workers 5
```

This compares `baseline`, `single_head`, `topk_staged`, `expected_gain`, and
`adaptive_budget`, and reports paired deltas against baseline.

For a pure-Docker heavy-initialization latency benchmark, use
`heavy_init_images.json` instead of `example_images.json`:

```bash
python docker_toolcall_experiments.py compare-schedulers \
  --trace-file run_metrics/docker_toolcall_comparison/transformer_action/transformer_action.benchmark_traces.jsonl \
  --images-file heavy_init_images.json \
  --output-tag transformer_heavy_init_v01 \
  --prepare-images \
  --benchmark-repeats 5 \
  --benchmark-sample-size 300 \
  --benchmark-policy-workers 1
```

`heavy_init_images.json` keeps the same image aliases (`python-build`,
`node-build`, `browser-playwright`, and `postgres-client`) but changes their
Docker behavior:

- baseline path: `docker run` performs initialization and the final check
- speculative path: warmup starts a long-lived container, runs initialization
  with `docker exec`, and the real toolcall only runs the final check

This is a pure Docker workload designed to measure whether prewarming can move
environment setup off the critical path. It should show a larger latency window
than the lightweight smoke commands in `example_images.json`.

For real-agent validation, collect real traces and compare BOW/DL predictors in
one command:

```bash
python real_agent_validation.py \
  --tasks-file docker_toolcall_tasks.example.jsonl \
  --trace-output run_metrics/real_agent_runtime_trace_v01.jsonl \
  --output-dir run_metrics/real_agent_validation_v01 \
  --output-tag real_agent_v01 \
  --model-backend keyword \
  --presets bow_mlp_action,transformer_action,rl_action \
  --no-posterior-features
```

To use DeepSeek instead of the keyword planner, set `DEEPSEEK_API_KEY` and use:

```bash
--model-backend deepseek_chat --llm-model deepseek-chat
```

`rl_action` uses a scheduler-aware reward: exact action correctness, image hit,
heavy gate hit, false-positive warmup cost, false-negative misses, and wrong
image penalties all contribute to the policy-gradient objective.

Build a compact table-like summary:

```bash
python docker_toolcall_experiments.py core-summary \
  --comparison run_metrics/docker_toolcall_comparison/docker_preset_comparison__v01.json \
  --output run_metrics/docker_toolcall_comparison/core_summary__v01.json
```

## Linux Docker Permission Check

```bash
docker version
docker ps
```

If Docker reports permission denied, the user usually needs to be added to the `docker` group by an administrator and then log in again.
