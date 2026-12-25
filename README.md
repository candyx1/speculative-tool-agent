# ToolCallSpec

ToolCallSpec overlaps Docker startup with LLM inference. Running a Python script
and running its tests can share one container, even when the commands differ.
The agent can start preparing that environment before it finishes generating
the tool arguments.

## How it works

1. **Predict and prewarm.** The replay runner uses rules over the task and recent
   tool results to select a Docker image. It starts the container and loads
   dependencies in the background. If the container is still starting when the
   request arrives, the agent launches a temporary one without waiting.
2. **Estimate reuse.** After a PostgreSQL call, a model uses task context, call
   history and execution state to predict reuse within 120 seconds. The runtime
   releases a rebuildable container only when it has been idle for at least
   5 seconds, reuse probability is **20% or lower**, and no requests are active or queued.

## Results

| Experiment | Metric | Result |
|---|---|---|
| Transformer environment prediction | Accuracy on calibration tasks derived from real repositories | **92.5%** |
| Docker prewarming over 1,000 synthetic sessions | Launch latency vs. on-demand startup | **19.5%** lower mean, **17.1%** lower p95 |
| Learned retention vs. always keeping containers alive | Time-integrated container memory (MiB·s) | **27%** lower |
| Learned retention vs. 5 s and 30 s idle timeouts | Mean response time for follow-up PostgreSQL requests | **92.60%** and **86.58%** lower, respectively |

The retention results use the [first round of 28 Docker runs](toolcallspec/results/retention.csv)
across seven recorded traces, weighting both tasks equally. Keeping containers
alive gave the fastest responses. The 5-second timeout used the least memory.
See [both rounds and the combined experiment](toolcallspec/README.md#archived-results)
for the full trade-off. Fixed traces cannot establish end-to-end speedup for a live agent.

## Quick start

Run from the repository root with Python 3.11+. The first command summarizes
the archived replays. The next two install NumPy and evaluate the reuse model.

```bash
python -m toolcallspec summary
python -m pip install -r toolcallspec/requirements.txt
python -m toolcallspec evaluate
```

After [setting up the Docker images](toolcallspec/README.md#docker-replay),
run `python -m toolcallspec replay --speed 4` for a short replay. No API key is required.

Based on [speculative-action](https://github.com/naimengye/speculative-action/tree/dc938b9ef7474caf07fe4ad16549c1fa8c7d268c) · [Apache 2.0 license](LICENSE)
