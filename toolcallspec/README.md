# ToolCallSpec

When should an agent prepare a Docker environment, and when can it release one?
ToolCallSpec replays recorded tool requests against fresh workspaces. It measures
container memory over time, CPU use and the response time of each request. All
commands below run from the repository root. No API credentials are needed.

## Quick start

Python 3.11+ can summarize the archived CSV files with the standard library alone.

```bash
python -m toolcallspec summary
python -m toolcallspec summary --by-trace
```

Model evaluation, training and the offline tests use NumPy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r toolcallspec/requirements.txt
python -m toolcallspec evaluate
python -m unittest discover -s toolcallspec/tests
```

The included checkpoint scores about **1.9280** weighted negative log likelihood
on 49 calibration snapshots. This split was used for temperature selection.
To exercise training and reload a new checkpoint, run the following commands.
Omit `--steps 2` for the original 800 updates. Use a fresh output path each time.

```bash
python -m toolcallspec train --steps 2 --output outputs/demo.json.gz
python -m toolcallspec evaluate --checkpoint outputs/demo.json.gz
```

## Docker replay

Use a local Linux Docker daemon. The runner mounts a temporary workspace, disables
container networking and sets a 1 GiB limit per container. Build the dependency
images once and pull PostgreSQL before running the experiment.

```bash
for target in python-build node-build browser-playwright; do
  docker build --target "$target" -t "toolcallspec/$target" - < toolcallspec/Dockerfile
done
docker pull postgres:16-alpine

python -m toolcallspec replay --speed 4 --output outputs/smoke
```

The smoke run compresses request intervals on one `rule_learned` trace. The
idle timer and Docker work still use wall time. Use the default speed of 1 to
keep recorded offsets. Specify `--images path.json` for custom local tags or
IDs. [The archived image map](assets/original-images.json) only works on hosts
that already have those four image IDs. Newly built images can differ.

```bash
python -m toolcallspec replay --trace packaging-storage-baseline-r1 --policy rule_retain rule_learned
python -m toolcallspec replay --trace all --policy demand_retain rule_retain demand_learned rule_learned --output outputs/fusion
python -m toolcallspec replay --trace all --policy retain learned20 ttl5 ttl30 --output outputs/retention
```

Each run prints a JSON record. An optional new output directory receives calls,
prediction events, resolved image IDs and resource totals per container. The
runner exits nonzero on a failed tool, background error or failed final check.
Memory and CPU are sampled from cgroup v2 between container start and removal.
Missing measurements appear as `null`. Host and Docker daemon costs are excluded.

## How it works

- [replay.py](replay.py) queues requests independently of the serial tool worker.
  [workload.py](workload.py) handles local files, PostgreSQL export, pytest and
  Chromium. Each trace uses a fresh copy of its [fixtures](fixtures).
- [runtime.py](runtime.py) combines two independent decisions. The first-use
  rule ranks Python, Node and PostgreSQL from the task and recent results. At
  most one new preparation starts per decision. After actual use, only demand
  can rebuild that environment. The learned policy retires used PostgreSQL
  containers after at least 5 idle seconds if reuse probability is at most 0.20.
- [pool.py](pool.py) owns two logical slots. Pending requests and active leases
  block retirement. A request can use a temporary container while preparation or
  deletion is in progress. Retired environments keep their logical slot. This
  policy relies on reconstructible file-backed projections. Do not apply it to
  databases holding mutable application state.
- [model.py](model.py) combines [bounded text history](context.py) and
  [22 execution features](state.py). Nine intervals model survival, reuse and
  normal completion as competing events over 120 seconds. Forecasts expire at
  120 seconds. [train.py](train.py) weights tasks, repeats and snapshots in turn.
  The training file contains 91 training and 49 calibration rows with disjoint
  projects. Both training and evaluation accept `--data` in the same gzip JSONL
  format as [development.jsonl.gz](assets/development.jsonl.gz).

## Archived results

Both experiments used seven fixed traces from two projects. Means below give
each task equal weight. Rebuilds and passes are totals. The archived runs
used up to two concurrent sessions and independent acceptance checks.

### First-use preparation × retention

[28 Docker runs](results/fusion.csv) used current tool results and current
environment state at each decision.

| Policy | Memory (MiB·s) | CPU (s) | Prep wait (s) | First PG (s) | Later PG (s) | Rebuilds | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| demand_retain | 5019.03 | 2.847 | 6.372 | 5.693 | 0.097 | 0 | 7/7 |
| rule_retain | 11564.83 | 3.087 | 0.946 | 0.102 | 0.106 | 0 | 7/7 |
| demand_learned | 3486.20 | 3.053 | 8.157 | 6.320 | 0.468 | 2 | 7/7 |
| rule_learned | 9168.25 | 3.281 | 2.048 | 0.101 | 0.474 | 2 | 7/7 |

With the same prewarming rules, learned retirement reduced memory by **20.72%**
and increased CPU by **6.28%**. Later PostgreSQL requests took 0.368 s longer on
average. Both rebuilds came from the same trace. Preparing early was expensive
in memory, and on-demand preparation with learned retirement used the least.

### Retention only

[56 Docker runs](results/retention.csv) covered two rounds. The learned arm
used frozen source features from [reference.json.gz](assets/reference.json.gz).
The TTL arms release idle PostgreSQL after 5 or 30 seconds.

| Policy | Memory (MiB·s) | CPU (s) | Prep wait (s) | Later PG (s) | Rebuilds | Passed |
|---|---:|---:|---:|---:|---:|---:|
| retain | 4825.62 | 2.501 | 6.702 | 0.091 | 0 | 14/14 |
| learned20 | 3535.23 | 2.571 | 7.193 | 0.278 | 2 | 14/14 |
| ttl5 | 1490.59 | 3.322 | 12.775 | 3.735 | 20 | 14/14 |
| ttl30 | 3686.33 | 2.936 | 10.033 | 2.053 | 12 | 14/14 |

Compare policies within each table. The two experiments use different sources of
prediction features. Fixed arrivals on two projects cannot establish end-to-end
speedup for a live agent or generalization to new projects.

The compact runner executes sessions sequentially. It checks actual tool status,
the exported rows and the rendered page. It omits the original independent
rebuild and answer audit. Fixtures include only the inputs needed by the
[recorded calls](assets/schedules.json). The Python check uses installed
`packaging`. No trace executes the TypeScript producer. Full upstream source
trees, LLM transcripts and host logs are omitted.
