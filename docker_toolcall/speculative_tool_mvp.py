from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class DockerImageSpec:
    alias: str
    image: str
    command: List[str]
    warm_cost_unit: float = 1.0
    idle_command: Optional[List[str]] = None
    warmup_command: Optional[List[str]] = None
    actual_command: Optional[List[str]] = None
    baseline_command: Optional[List[str]] = None

    @property
    def uses_exec_warmup(self) -> bool:
        return self.idle_command is not None or self.warmup_command is not None or self.actual_command is not None


@dataclass
class Trace:
    trace_id: str
    step_ms: int
    launch_step: int
    true_image: str
    posteriors: List[Dict[str, float]]

    @property
    def reasoning_steps(self) -> int:
        return len(self.posteriors)

    @property
    def launch_time_ms(self) -> int:
        return self.launch_step * self.step_ms


@dataclass
class WarmPlan:
    prefetch_start_ms: Optional[int] = None
    full_start_ms: Optional[int] = None


@dataclass
class WarmState:
    prefetch_started: bool = False
    prefetch_done: threading.Event = field(default_factory=threading.Event)
    full_started: bool = False
    full_done: threading.Event = field(default_factory=threading.Event)
    container_name: Optional[str] = None
    error: Optional[str] = None
    cleanup_needed: bool = False


@dataclass
class TraceMetrics:
    launch_latency_ms: float
    warm_hit: float
    full_ready: float
    wasted_warm_cost: float
    total_warm_cost: float


@dataclass
class BenchmarkResult:
    policy_name: str
    traces: int
    mean_launch_latency_ms: float
    p95_launch_latency_ms: float
    warm_hit_rate: float
    full_ready_rate: float
    mean_wasted_warm_cost: float
    mean_total_warm_cost: float
    notes: str = ""


class Policy:
    name = "policy"

    def build_plan(self, trace: Trace, image_map: Dict[str, DockerImageSpec]) -> Dict[str, WarmPlan]:
        raise NotImplementedError


class BaselinePolicy(Policy):
    name = "baseline"

    def build_plan(self, trace: Trace, image_map: Dict[str, DockerImageSpec]) -> Dict[str, WarmPlan]:
        return {}


@dataclass
class SingleHeadPolicy(Policy):
    threshold: float = 0.55
    min_step: int = 1
    name: str = "single_head"

    def build_plan(self, trace: Trace, image_map: Dict[str, DockerImageSpec]) -> Dict[str, WarmPlan]:
        plans: Dict[str, WarmPlan] = {}
        for step, posterior in enumerate(trace.posteriors, start=1):
            if step < self.min_step:
                continue
            image_name, prob = max(posterior.items(), key=lambda item: item[1])
            if prob < self.threshold:
                continue
            plans[image_name] = WarmPlan(full_start_ms=step * trace.step_ms)
            return plans
        return plans


@dataclass
class TopKStagedPolicy(Policy):
    top_k: int = 3
    prefetch_threshold: float = 0.18
    full_threshold: float = 0.52
    full_after_fraction: float = 0.35
    name: str = "topk_staged"

    def build_plan(self, trace: Trace, image_map: Dict[str, DockerImageSpec]) -> Dict[str, WarmPlan]:
        plans: Dict[str, WarmPlan] = {}
        full_started = False
        min_full_step = max(1, math.ceil(trace.reasoning_steps * self.full_after_fraction))

        for step, posterior in enumerate(trace.posteriors, start=1):
            ranked = sorted(posterior.items(), key=lambda item: item[1], reverse=True)

            for image_name, prob in ranked[: self.top_k]:
                if prob < self.prefetch_threshold:
                    continue
                plan = plans.setdefault(image_name, WarmPlan())
                if plan.prefetch_start_ms is None:
                    plan.prefetch_start_ms = step * trace.step_ms

            if full_started or step < min_full_step:
                continue

            image_name, prob = ranked[0]
            if prob < self.full_threshold:
                continue

            plan = plans.setdefault(image_name, WarmPlan())
            if plan.full_start_ms is None:
                plan.full_start_ms = step * trace.step_ms
                full_started = True

        return plans


@dataclass
class ExpectedGainPolicy(Policy):
    prefetch_gain_threshold: float = 0.0
    full_gain_threshold: float = 0.0
    expected_latency_ms: float = 700.0
    prefetch_cost_ms: float = 90.0
    full_cost_ms: float = 180.0
    top_k: int = 3
    min_full_step: int = 1
    name: str = "expected_gain"

    def build_plan(self, trace: Trace, image_map: Dict[str, DockerImageSpec]) -> Dict[str, WarmPlan]:
        plans: Dict[str, WarmPlan] = {}
        full_started = False
        for step, posterior in enumerate(trace.posteriors, start=1):
            ranked = sorted(posterior.items(), key=lambda item: item[1], reverse=True)[: self.top_k]
            for image_name, prob in ranked:
                if image_name not in image_map:
                    continue
                unit = image_map[image_name].warm_cost_unit
                prefetch_gain = prob * self.expected_latency_ms - self.prefetch_cost_ms * unit
                if prefetch_gain >= self.prefetch_gain_threshold:
                    plan = plans.setdefault(image_name, WarmPlan())
                    if plan.prefetch_start_ms is None:
                        plan.prefetch_start_ms = step * trace.step_ms

            if full_started or step < self.min_full_step or not ranked:
                continue

            image_name, prob = ranked[0]
            if image_name not in image_map:
                continue
            unit = image_map[image_name].warm_cost_unit
            full_gain = prob * self.expected_latency_ms - self.full_cost_ms * unit
            if full_gain >= self.full_gain_threshold:
                plan = plans.setdefault(image_name, WarmPlan())
                if plan.full_start_ms is None:
                    plan.full_start_ms = step * trace.step_ms
                    full_started = True
        return plans


@dataclass
class AdaptiveBudgetPolicy(Policy):
    budget_per_trace: float = 1.4
    prefetch_threshold: float = 0.18
    full_threshold: float = 0.58
    top_k: int = 3
    expected_latency_ms: float = 700.0
    prefetch_cost_unit: float = 0.4
    name: str = "adaptive_budget"

    def build_plan(self, trace: Trace, image_map: Dict[str, DockerImageSpec]) -> Dict[str, WarmPlan]:
        plans: Dict[str, WarmPlan] = {}
        spent = 0.0
        full_started = False
        for step, posterior in enumerate(trace.posteriors, start=1):
            ranked = sorted(posterior.items(), key=lambda item: item[1], reverse=True)
            candidates = []
            for image_name, prob in ranked[: self.top_k]:
                if image_name not in image_map or prob < self.prefetch_threshold:
                    continue
                unit = image_map[image_name].warm_cost_unit
                score = prob * self.expected_latency_ms / max(1e-6, unit)
                candidates.append((score, image_name, prob, unit))
            for _, image_name, prob, unit in sorted(candidates, reverse=True):
                plan = plans.setdefault(image_name, WarmPlan())
                if plan.prefetch_start_ms is None:
                    cost = self.prefetch_cost_unit * unit
                    if spent + cost <= self.budget_per_trace:
                        plan.prefetch_start_ms = step * trace.step_ms
                        spent += cost
                if not full_started and prob >= self.full_threshold:
                    cost = 1.0 * unit
                    if spent + cost <= self.budget_per_trace:
                        plan.full_start_ms = step * trace.step_ms
                        spent += cost
                        full_started = True
        return plans


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(ordered[low])
    fraction = rank - low
    return float(ordered[low] * (1 - fraction) + ordered[high] * fraction)


def docker_cmd(*parts: str) -> List[str]:
    return ["docker", *parts]


def run_command(parts: List[str], capture_output: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        parts,
        text=True,
        capture_output=capture_output,
        check=True,
    )


def run_shell_command(command: str) -> None:
    subprocess.run(command, shell=True, check=True)


def docker_available() -> bool:
    try:
        run_command(docker_cmd("version", "--format", "{{.Server.Version}}"))
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def docker_image_present(image: str) -> bool:
    try:
        run_command(docker_cmd("image", "inspect", image))
        return True
    except subprocess.CalledProcessError:
        return False


def docker_pull(image: str) -> None:
    run_command(docker_cmd("pull", image), capture_output=False)


def docker_prepare_images(image_map: Dict[str, DockerImageSpec]) -> None:
    seen = set()
    for spec in image_map.values():
        if spec.image in seen:
            continue
        docker_pull(spec.image)
        seen.add(spec.image)


def docker_create(spec: DockerImageSpec, container_name: str) -> None:
    command = spec.idle_command if spec.uses_exec_warmup else spec.command
    run_command(
        [*docker_cmd("create", "--name", container_name, spec.image), *command],
        capture_output=False,
    )


def docker_start(container_name: str) -> None:
    run_command(docker_cmd("start", "-a", container_name), capture_output=False)


def docker_start_detached(container_name: str) -> None:
    run_command(docker_cmd("start", container_name), capture_output=False)


def docker_exec(container_name: str, command: Sequence[str]) -> None:
    run_command([*docker_cmd("exec", container_name), *command], capture_output=False)


def docker_run(spec: DockerImageSpec) -> None:
    command = spec.baseline_command or spec.command
    run_command([*docker_cmd("run", "--rm", spec.image), *command], capture_output=False)


def docker_rm(container_name: str) -> None:
    try:
        run_command(docker_cmd("rm", "-f", container_name), capture_output=False)
    except subprocess.CalledProcessError:
        pass


def load_image_specs(path: Path) -> Dict[str, DockerImageSpec]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    image_map: Dict[str, DockerImageSpec] = {}
    for item in payload["images"]:
        spec = DockerImageSpec(
            alias=item["alias"],
            image=item["image"],
            command=item["command"],
            warm_cost_unit=float(item.get("warm_cost_unit", 1.0)),
            idle_command=item.get("idle_command"),
            warmup_command=item.get("warmup_command"),
            actual_command=item.get("actual_command"),
            baseline_command=item.get("baseline_command"),
        )
        image_map[spec.alias] = spec
    return image_map


def load_traces(path: Path) -> List[Trace]:
    traces: List[Trace] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        traces.append(
            Trace(
                trace_id=payload["trace_id"],
                step_ms=int(payload["step_ms"]),
                launch_step=int(payload["launch_step"]),
                true_image=payload["true_image"],
                posteriors=payload["posteriors"],
            )
        )
    return traces


def sleep_until(target_monotonic: float) -> None:
    while True:
        remaining = target_monotonic - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.05))


def run_optional_hook(command: Optional[str]) -> None:
    if command:
        run_shell_command(command)


def worker_for_plan(
    spec: DockerImageSpec,
    plan: WarmPlan,
    state: WarmState,
    start_time: float,
    prefix: str,
) -> threading.Thread:
    def runner() -> None:
        try:
            if plan.prefetch_start_ms is not None:
                sleep_until(start_time + plan.prefetch_start_ms / 1000.0)
                state.prefetch_started = True
                if not docker_image_present(spec.image):
                    docker_pull(spec.image)
                state.prefetch_done.set()
            else:
                state.prefetch_done.set()

            if plan.full_start_ms is not None:
                sleep_until(start_time + plan.full_start_ms / 1000.0)
                state.full_started = True
                state.prefetch_done.wait()
                container_name = f"{prefix}-{spec.alias}-{uuid.uuid4().hex[:10]}"
                docker_create(spec, container_name)
                state.container_name = container_name
                state.cleanup_needed = True
                if spec.uses_exec_warmup:
                    docker_start_detached(container_name)
                    if spec.warmup_command:
                        docker_exec(container_name, spec.warmup_command)
                state.full_done.set()
        except Exception as exc:  # pragma: no cover
            state.error = str(exc)
            state.prefetch_done.set()
            state.full_done.set()

    thread = threading.Thread(target=runner, name=f"warm-{spec.alias}", daemon=True)
    thread.start()
    return thread


def cleanup_states(states: Dict[str, WarmState]) -> None:
    for state in states.values():
        if state.container_name and state.cleanup_needed:
            docker_rm(state.container_name)


def execute_trace(
    trace: Trace,
    image_map: Dict[str, DockerImageSpec],
    plans: Dict[str, WarmPlan],
    run_prefix: str,
    before_trace_command: Optional[str] = None,
) -> TraceMetrics:
    run_optional_hook(before_trace_command)
    states: Dict[str, WarmState] = {}
    threads: List[threading.Thread] = []
    start_time = time.monotonic()

    for image_name, plan in plans.items():
        spec = image_map[image_name]
        state = WarmState()
        states[image_name] = state
        threads.append(worker_for_plan(spec, plan, state, start_time, run_prefix))

    sleep_until(start_time + trace.launch_time_ms / 1000.0)
    launch_request_time = time.monotonic()

    state = states.get(trace.true_image)

    warm_hit = 0.0
    full_ready = 0.0
    if trace.true_image not in image_map:
        # No real heavy tool was launched. Any speculative warmup is wasted cost
        # and should still be charged below.
        pass
    elif state is not None:
        spec = image_map[trace.true_image]
        if state.prefetch_started or state.full_started:
            warm_hit = 1.0
        if state.prefetch_started and not state.prefetch_done.is_set():
            state.prefetch_done.wait()

        if state.full_started and state.full_done.is_set() and state.container_name:
            full_ready = 1.0
            if spec.uses_exec_warmup:
                docker_exec(state.container_name, spec.actual_command or spec.command)
            else:
                docker_start(state.container_name)
            state.cleanup_needed = False
            docker_rm(state.container_name)
        elif state.full_started:
            state.full_done.wait()
            if state.error:
                raise RuntimeError(state.error)
            if state.container_name:
                if spec.uses_exec_warmup:
                    docker_exec(state.container_name, spec.actual_command or spec.command)
                else:
                    docker_start(state.container_name)
                state.cleanup_needed = False
                docker_rm(state.container_name)
        else:
            docker_run(spec)
    else:
        spec = image_map[trace.true_image]
        docker_run(spec)

    launch_latency_ms = (time.monotonic() - launch_request_time) * 1000.0

    for thread in threads:
        thread.join()
    for warm_state in states.values():
        if warm_state.error:
            raise RuntimeError(warm_state.error)

    total_warm_cost = 0.0
    wasted_warm_cost = 0.0
    for image_name, warm_state in states.items():
        spec_item = image_map[image_name]
        cost = 0.0
        if warm_state.prefetch_started:
            cost += 0.4 * spec_item.warm_cost_unit
        if warm_state.full_started:
            cost += 1.0 * spec_item.warm_cost_unit
        total_warm_cost += cost
        if image_name != trace.true_image:
            wasted_warm_cost += cost

    cleanup_states(states)
    return TraceMetrics(
        launch_latency_ms=launch_latency_ms,
        warm_hit=warm_hit,
        full_ready=full_ready,
        wasted_warm_cost=wasted_warm_cost,
        total_warm_cost=total_warm_cost,
    )


def simulate(
    traces: Sequence[Trace],
    image_map: Dict[str, DockerImageSpec],
    policy: Policy,
    run_prefix: str,
    before_policy_command: Optional[str],
    before_trace_command: Optional[str],
    prepare_images: bool,
) -> BenchmarkResult:
    if before_policy_command:
        run_optional_hook(before_policy_command)
    if prepare_images:
        docker_prepare_images(image_map)

    launch_latencies: List[float] = []
    warm_hits: List[float] = []
    full_ready_hits: List[float] = []
    wasted_costs: List[float] = []
    total_costs: List[float] = []

    for index, trace in enumerate(traces, start=1):
        prefix = f"{run_prefix}-{policy.name}-{index}"
        plans = policy.build_plan(trace, image_map)
        metrics = execute_trace(
            trace,
            image_map,
            plans,
            prefix,
            before_trace_command=before_trace_command,
        )
        launch_latencies.append(metrics.launch_latency_ms)
        warm_hits.append(metrics.warm_hit)
        full_ready_hits.append(metrics.full_ready)
        wasted_costs.append(metrics.wasted_warm_cost)
        total_costs.append(metrics.total_warm_cost)

    return BenchmarkResult(
        policy_name=policy.name,
        traces=len(traces),
        mean_launch_latency_ms=statistics.fmean(launch_latencies),
        p95_launch_latency_ms=percentile(launch_latencies, 95),
        warm_hit_rate=statistics.fmean(warm_hits),
        full_ready_rate=statistics.fmean(full_ready_hits),
        mean_wasted_warm_cost=statistics.fmean(wasted_costs),
        mean_total_warm_cost=statistics.fmean(total_costs),
        notes="prepared_images" if prepare_images else "",
    )


def format_results(results: Sequence[BenchmarkResult]) -> str:
    headers = [
        "policy",
        "mean_launch_ms",
        "p95_launch_ms",
        "warm_hit",
        "full_ready",
        "wasted_cost",
        "total_cost",
        "notes",
    ]
    rows = [headers]
    for result in results:
        rows.append(
            [
                result.policy_name,
                f"{result.mean_launch_latency_ms:.1f}",
                f"{result.p95_launch_latency_ms:.1f}",
                f"{result.warm_hit_rate:.3f}",
                f"{result.full_ready_rate:.3f}",
                f"{result.mean_wasted_warm_cost:.3f}",
                f"{result.mean_total_warm_cost:.3f}",
                result.notes,
            ]
        )

    widths = [max(len(row[col]) for row in rows) for col in range(len(headers))]
    lines = []
    for idx, row in enumerate(rows):
        padded = [value.ljust(widths[col]) for col, value in enumerate(row)]
        lines.append(" | ".join(padded))
        if idx == 0:
            lines.append("-+-".join("-" * width for width in widths))
    return "\n".join(lines)


def build_policies(args: argparse.Namespace) -> List[Policy]:
    return [
        BaselinePolicy(),
        SingleHeadPolicy(threshold=args.single_threshold),
        TopKStagedPolicy(
            top_k=args.top_k,
            prefetch_threshold=args.prefetch_threshold,
            full_threshold=args.full_threshold,
            full_after_fraction=args.full_after_fraction,
        ),
        ExpectedGainPolicy(
            prefetch_gain_threshold=args.prefetch_gain_threshold,
            full_gain_threshold=args.full_gain_threshold,
            expected_latency_ms=args.expected_latency_ms,
            prefetch_cost_ms=args.prefetch_cost_ms,
            full_cost_ms=args.full_cost_ms,
            top_k=args.top_k,
            min_full_step=args.expected_gain_min_full_step,
        ),
        AdaptiveBudgetPolicy(
            budget_per_trace=args.adaptive_budget,
            prefetch_threshold=args.prefetch_threshold,
            full_threshold=args.full_threshold,
            top_k=args.top_k,
            expected_latency_ms=args.expected_latency_ms,
        ),
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a real Docker image prewarm benchmark from posterior traces.",
    )
    parser.add_argument("--images-file", type=Path, required=True, help="JSON file with image alias -> image + command.")
    parser.add_argument("--trace-file", type=Path, required=True, help="JSONL file with posterior traces.")
    parser.add_argument("--single-threshold", type=float, default=0.55)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--prefetch-threshold", type=float, default=0.18)
    parser.add_argument("--full-threshold", type=float, default=0.52)
    parser.add_argument("--full-after-fraction", type=float, default=0.35)
    parser.add_argument("--expected-latency-ms", type=float, default=700.0)
    parser.add_argument("--prefetch-cost-ms", type=float, default=90.0)
    parser.add_argument("--full-cost-ms", type=float, default=180.0)
    parser.add_argument("--prefetch-gain-threshold", type=float, default=0.0)
    parser.add_argument("--full-gain-threshold", type=float, default=0.0)
    parser.add_argument("--expected-gain-min-full-step", type=int, default=1)
    parser.add_argument("--adaptive-budget", type=float, default=1.4)
    parser.add_argument("--run-prefix", default="prewarm-bench", help="Prefix for temporary container names.")
    parser.add_argument(
        "--prepare-images",
        action="store_true",
        help="Pull all referenced images before each policy to reduce cross-policy cache bias.",
    )
    parser.add_argument(
        "--before-policy-command",
        default=None,
        help="Optional shell command to run before each policy, e.g. a docker cache reset script.",
    )
    parser.add_argument(
        "--before-trace-command",
        default=None,
        help="Optional shell command to run before each trace.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    image_map = load_image_specs(args.images_file)
    traces = load_traces(args.trace_file)

    if not docker_available():
        raise SystemExit("Docker CLI is not available in PATH. Install Docker or add docker.exe to PATH.")

    policies = build_policies(args)
    results = [
        simulate(
            traces,
            image_map,
            policy,
            args.run_prefix,
            before_policy_command=args.before_policy_command,
            before_trace_command=args.before_trace_command,
            prepare_images=args.prepare_images,
        )
        for policy in policies
    ]

    print(f"trace_count={len(traces)}")
    print(format_results(results))


if __name__ == "__main__":
    main()
