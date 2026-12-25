# ToolCallSpec

**ToolCallSpec prepares Docker environments while an LLM agent generates tool arguments.**
Running a Python script and testing it with pytest can share the same container.
By predicting the environment these calls share, the agent can start loading
dependencies before it knows the exact command.

## How it works

- **Predict and prewarm.** The scheduler uses task context and recent tool results
  to anticipate the next environment. It starts the container asynchronously
  so the agent can reuse it as soon as the tool call is ready.
- **Keep or release.** A model combines task context, call history and execution
  state to predict PostgreSQL reuse over the next 120 seconds. The runtime keeps
  containers warm for likely follow-up calls. It releases idle containers at
  **20% reuse probability or below** once active and queued requests have cleared.

## Key results

| Experiment | Result |
|---|---|
| Environment prediction | **92.5% accuracy** on calibration tasks based on real codebases |
| Controlled Docker benchmark | **19.5% lower mean** and **17.1% lower p95** launch latency versus on-demand startup |
| Container retention | **27% less** time-integrated memory usage (MiB·s) versus keeping containers alive |
| Follow-up PostgreSQL requests | **92.60% lower** mean response time versus a 5-second idle timeout and **86.58% lower** versus a 30-second timeout |

In the [first replay round](toolcallspec/results/retention.csv), the learned
policy passed all seven task checks with **just one PostgreSQL rebuild**.
The 5-second and 30-second timeout policies triggered 10 and 6 rebuilds, respectively.

[Full experiment results](toolcallspec/README.md#archived-results) · [Implementation](toolcallspec/README.md#how-it-works)

## Quick start

Summarize the recorded runs and evaluate the reuse model with Python 3.11+.

```bash
python -m toolcallspec summary
python -m pip install -r toolcallspec/requirements.txt
python -m toolcallspec evaluate
```

After [setting up the Docker images](toolcallspec/README.md#docker-replay),
run `python -m toolcallspec replay --speed 4` for a short replay. No API key is required.

Based on [speculative-action](https://github.com/naimengye/speculative-action/tree/dc938b9ef7474caf07fe4ad16549c1fa8c7d268c) · [Apache 2.0 license](LICENSE)
