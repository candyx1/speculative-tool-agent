from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


BASE_DIR = Path(__file__).resolve().parent


ACTION_SPECS: Dict[str, Dict[str, Any]] = {
    "run_python": {
        "image": "python-build",
        "first_posterior": {"run_python": 0.64, "run_shell_in_docker": 0.12, "list_files": 0.08},
        "second_posterior": {"run_python": 0.86, "run_shell_in_docker": 0.05, "run_node": 0.02},
        "thought1": "Inspect workspace before a Python Docker smoke run.",
        "thought2": "Run a Python snippet in the Docker-backed environment.",
        "templates": [
            "python docker smoke check #{i}",
            "run a tiny python container sanity check #{i}",
            "verify python execution inside docker #{i}",
            "docker smoke for python runtime #{i}",
        ],
    },
    "run_shell_in_docker": {
        "image": "python-build",
        "first_posterior": {"run_shell_in_docker": 0.66, "run_pytest": 0.10, "list_files": 0.08},
        "second_posterior": {"run_shell_in_docker": 0.84, "run_python": 0.06, "run_pytest": 0.04},
        "thought1": "Inspect workspace before running a shell command in Docker.",
        "thought2": "Run a focused shell check in the Docker-backed Python environment.",
        "templates": [
            "run focused docker shell check #{i}",
            "compile root docker scripts in container #{i}",
            "run tests in this repo #{i}",
            "perform python shell validation in docker #{i}",
        ],
    },
    "run_pytest": {
        "image": "python-build",
        "first_posterior": {"list_files": 0.60, "run_pytest": 0.24, "run_shell_in_docker": 0.07},
        "second_posterior": {"run_pytest": 0.82, "run_shell_in_docker": 0.07, "run_python": 0.04},
        "thought1": "Inspect the repository before running pytest.",
        "thought2": "Run pytest in the Docker-backed Python environment.",
        "templates": [
            "pytest . docker check #{i}",
            "run pytest for the current repository #{i}",
            "execute python tests in docker #{i}",
            "explicit pytest collection in container #{i}",
        ],
    },
    "run_node": {
        "image": "node-build",
        "first_posterior": {"run_node": 0.70, "run_python": 0.08, "list_files": 0.06},
        "second_posterior": {"run_node": 0.87, "run_python": 0.04, "run_shell_in_docker": 0.02},
        "thought1": "Inspect workspace before running a Node Docker smoke check.",
        "thought2": "Run a JavaScript snippet in the Docker-backed Node environment.",
        "templates": [
            "node smoke check #{i}",
            "run javascript smoke in docker #{i}",
            "verify node execution inside container #{i}",
            "node javascript check #{i}",
        ],
    },
}


NONE_SPECS: Dict[str, Dict[str, Any]] = {
    "list_files": {
        "posterior": {"list_files": 0.72, "read_file": 0.12, "grep_text": 0.05},
        "thought": "Inspect the workspace files.",
        "templates": [
            "inspect files in this workspace #{i}",
            "list repository contents #{i}",
            "show the top-level project files #{i}",
            "look around the current directory #{i}",
        ],
    },
    "grep_text": {
        "posterior": {"grep_text": 0.76, "list_files": 0.12, "read_file": 0.04},
        "thought": "Search repository text before answering.",
        "templates": [
            "search for docker_toolcall in the repo #{i}",
            "find references to benchmark traces #{i}",
            "search action predictor code #{i}",
            "find runtime trace logging #{i}",
        ],
    },
    "read_file": {
        "posterior": {"read_file": 0.72, "list_files": 0.16, "grep_text": 0.04},
        "thought": "Read a local file before answering.",
        "templates": [
            "read docker toolcall documentation #{i}",
            "inspect example runtime config #{i}",
            "open the docker experiment readme #{i}",
            "read the generated task file #{i}",
        ],
    },
}


HARD_CONTEXTS: Dict[str, Dict[str, List[str] | str]] = {
    "run_python": {
        "tasks": [
            "validate an isolated project operation #{i}",
            "check a local execution requirement #{i}",
            "run a controlled repository verification #{i}",
            "confirm an isolated validation step #{i}",
        ],
        "thought1": "Inspect the workspace before choosing the next operation.",
        "thought2": "The inspection is done; run the isolated validation.",
    },
    "run_shell_in_docker": {
        "tasks": [
            "validate an isolated project operation #{i}",
            "check a local execution requirement #{i}",
            "run a controlled repository verification #{i}",
            "confirm an isolated validation step #{i}",
        ],
        "thought1": "Inspect the workspace before choosing the next operation.",
        "thought2": "The inspection is done; run the isolated validation.",
    },
    "run_pytest": {
        "tasks": [
            "validate an isolated project operation #{i}",
            "check a local execution requirement #{i}",
            "run a controlled repository verification #{i}",
            "confirm an isolated validation step #{i}",
        ],
        "thought1": "Inspect the workspace before choosing the next operation.",
        "thought2": "The inspection is done; run the isolated validation.",
    },
    "run_node": {
        "tasks": [
            "validate an isolated project operation #{i}",
            "check a local execution requirement #{i}",
            "run a controlled repository verification #{i}",
            "confirm an isolated validation step #{i}",
        ],
        "thought1": "Inspect the workspace before choosing the next operation.",
        "thought2": "The inspection is done; run the isolated validation.",
    },
    "list_files": {
        "tasks": [
            "inspect the workspace layout #{i}",
            "check available project files #{i}",
            "review the top-level repository state #{i}",
            "look over current directory contents #{i}",
        ],
        "thought": "Use the current context to inspect local project structure.",
    },
    "grep_text": {
        "tasks": [
            "locate references in project text #{i}",
            "find matching implementation notes #{i}",
            "search for related configuration mentions #{i}",
            "check where a behavior is documented #{i}",
        ],
        "thought": "Use the current context to search repository text.",
    },
    "read_file": {
        "tasks": [
            "inspect a specific project document #{i}",
            "read a local configuration note #{i}",
            "open a relevant repository file #{i}",
            "check the documented experiment settings #{i}",
        ],
        "thought": "Use the current context to read a local file.",
    },
}


ALL_TOOL_LABELS = [
    "list_files",
    "grep_text",
    "read_file",
    "run_python",
    "run_shell_in_docker",
    "run_pytest",
    "run_node",
]


def jitter_distribution(distribution: Dict[str, float], rng: random.Random, noise: float) -> Dict[str, float]:
    values = {key: max(0.001, value + rng.uniform(-noise, noise)) for key, value in distribution.items()}
    total = sum(values.values())
    return {key: value / total for key, value in values.items()}


def uniform_distribution(labels: List[str]) -> Dict[str, float]:
    if not labels:
        return {}
    value = 1.0 / len(labels)
    return {label: value for label in labels}


def posterior_for(
    distribution: Dict[str, float],
    *,
    mode: str,
    difficulty: str,
    rng: random.Random,
    noise: float,
) -> Dict[str, float]:
    resolved = mode
    if resolved == "auto":
        resolved = "oracle" if difficulty == "easy" else "empty"
    if resolved == "empty":
        return {}
    if resolved == "uniform":
        return uniform_distribution(ALL_TOOL_LABELS)
    return jitter_distribution(distribution, rng, noise)


def task_for_action(action: str, index: int, rng: random.Random, difficulty: str) -> str:
    if difficulty == "hard":
        spec = HARD_CONTEXTS[action]
        return str(rng.choice(spec["tasks"])).format(i=index)
    if action in ACTION_SPECS:
        return str(rng.choice(ACTION_SPECS[action]["templates"])).format(i=index)
    return str(rng.choice(NONE_SPECS[action]["templates"])).format(i=index)


def thought_for_action(action: str, key: str, difficulty: str) -> str:
    if difficulty == "hard":
        return str(HARD_CONTEXTS[action][key])
    if action in ACTION_SPECS:
        return str(ACTION_SPECS[action][key])
    return str(NONE_SPECS[action][key])


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def make_before_event(
    *,
    session_id: str,
    tool_name: str,
    tool_args: Dict[str, Any],
    image_alias: str | None,
    timestamp: float,
) -> Dict[str, Any]:
    return {
        "type": "before_tool_call",
        "session_id": session_id,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "image_alias": image_alias,
        "pull_status": None,
        "container_status": None,
        "container_ready": False,
        "container_name": None,
        "wait_performed": False,
        "image_ready": False,
        "last_triggered_image": None,
        "timestamp": timestamp,
    }


def make_thinking_event(
    *,
    session_id: str,
    task: str,
    step_idx: int,
    thought: str,
    posterior: Dict[str, float],
    history: List[str],
    timestamp: float,
) -> Dict[str, Any]:
    return {
        "type": "thinking_step",
        "session_id": session_id,
        "tool_posterior": posterior,
        "history": list(history),
        "metadata": {"step_idx": step_idx, "thought": thought, "task": task},
        "timestamp": timestamp,
    }


def build_heavy_trace(
    *,
    index: int,
    action: str,
    task: str,
    rng: random.Random,
    noise: float,
    difficulty: str,
    posterior_mode: str,
) -> List[Dict[str, Any]]:
    spec = ACTION_SPECS[action]
    session_id = f"mock-{action}-{index:06d}-{uuid.uuid4().hex[:8]}"
    ts = time.time() + index
    events = [
        make_thinking_event(
            session_id=session_id,
            task=task,
            step_idx=1,
            thought=thought_for_action(action, "thought1", difficulty),
            posterior=posterior_for(
                spec["first_posterior"],
                mode=posterior_mode,
                difficulty=difficulty,
                rng=rng,
                noise=noise,
            ),
            history=[],
            timestamp=ts,
        ),
        make_before_event(
            session_id=session_id,
            tool_name="list_files",
            tool_args={"path": "."},
            image_alias=None,
            timestamp=ts + 0.01,
        ),
        make_thinking_event(
            session_id=session_id,
            task=task,
            step_idx=2,
            thought=thought_for_action(action, "thought2", difficulty),
            posterior=posterior_for(
                spec["second_posterior"],
                mode=posterior_mode,
                difficulty=difficulty,
                rng=rng,
                noise=noise,
            ),
            history=["list_files:success"],
            timestamp=ts + 0.02,
        ),
        make_before_event(
            session_id=session_id,
            tool_name=action,
            tool_args=tool_args_for_action(action),
            image_alias=str(spec["image"]),
            timestamp=ts + 0.03,
        ),
        {
            "type": "session_end",
            "session_id": session_id,
            "history": ["list_files:success", f"{action}:success"],
            "last_tool_posterior": {},
            "last_triggered_image": str(spec["image"]),
            "timestamp": ts + 0.04,
        },
    ]
    return events


def build_none_trace(
    *,
    index: int,
    action: str,
    task: str,
    rng: random.Random,
    noise: float,
    difficulty: str,
    posterior_mode: str,
) -> List[Dict[str, Any]]:
    spec = NONE_SPECS[action]
    session_id = f"mock-none-{action}-{index:06d}-{uuid.uuid4().hex[:8]}"
    ts = time.time() + index
    return [
        make_thinking_event(
            session_id=session_id,
            task=task,
            step_idx=1,
            thought=thought_for_action(action, "thought", difficulty),
            posterior=posterior_for(
                spec["posterior"],
                mode=posterior_mode,
                difficulty=difficulty,
                rng=rng,
                noise=noise,
            ),
            history=[],
            timestamp=ts,
        ),
        make_before_event(
            session_id=session_id,
            tool_name=action,
            tool_args=tool_args_for_action(action),
            image_alias=None,
            timestamp=ts + 0.01,
        ),
        {
            "type": "session_end",
            "session_id": session_id,
            "history": [f"{action}:success"],
            "last_tool_posterior": {},
            "last_triggered_image": None,
            "timestamp": ts + 0.02,
        },
    ]


def tool_args_for_action(action: str) -> Dict[str, Any]:
    if action == "run_python":
        return {"code": "print('docker-smoke-ok')"}
    if action == "run_shell_in_docker":
        return {"command": "python -m py_compile minimal_act_loop.py"}
    if action == "run_pytest":
        return {"path": "."}
    if action == "run_node":
        return {"code": "console.log('node-smoke-ok')"}
    if action == "grep_text":
        return {"pattern": "docker", "path": "."}
    if action == "read_file":
        return {"path": "DOCKER_HEAVY_TOOL.md"}
    return {"path": "."}


def choose_weighted(items: Dict[str, float], rng: random.Random) -> str:
    total = sum(max(0.0, weight) for weight in items.values())
    point = rng.random() * total
    upto = 0.0
    for key, weight in items.items():
        upto += max(0.0, weight)
        if upto >= point:
            return key
    return next(iter(items))


def build_rows(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    rng = random.Random(args.seed)
    heavy_actions = {item.split(":")[0]: float(item.split(":")[1]) for item in args.heavy_mix.split(",") if item.strip()}
    none_actions = {item.split(":")[0]: float(item.split(":")[1]) for item in args.none_mix.split(",") if item.strip()}
    task_rows: List[Dict[str, Any]] = []
    trace_rows: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

    for index in range(1, args.n + 1):
        is_heavy = rng.random() < args.heavy_ratio
        if is_heavy:
            action = choose_weighted(heavy_actions, rng)
            task = task_for_action(action, index, rng, args.difficulty)
            events = build_heavy_trace(
                index=index,
                action=action,
                task=task,
                rng=rng,
                noise=args.posterior_noise,
                difficulty=args.difficulty,
                posterior_mode=args.posterior_mode,
            )
        else:
            action = choose_weighted(none_actions, rng)
            task = task_for_action(action, index, rng, args.difficulty)
            events = build_none_trace(
                index=index,
                action=action,
                task=task,
                rng=rng,
                noise=args.posterior_noise,
                difficulty=args.difficulty,
                posterior_mode=args.posterior_mode,
            )

        counts[action] = counts.get(action, 0) + 1
        task_rows.append({"task": task, "metadata": {"label_tool": action, "is_heavy": is_heavy}})
        trace_rows.extend(events)

    return task_rows, trace_rows, counts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate large Docker heavy-toolcall task files and mock runtime traces.")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=248)
    parser.add_argument("--heavy-ratio", type=float, default=0.55)
    parser.add_argument("--difficulty", choices=["easy", "hard"], default="easy")
    parser.add_argument(
        "--posterior-mode",
        choices=["auto", "oracle", "uniform", "empty"],
        default="auto",
        help="auto uses oracle posterior for easy data and empty posterior for hard data.",
    )
    parser.add_argument("--posterior-noise", type=float, default=0.05)
    parser.add_argument(
        "--heavy-mix",
        default="run_python:1,run_shell_in_docker:1,run_pytest:1,run_node:1",
        help="Comma-separated action:weight entries for heavy examples.",
    )
    parser.add_argument(
        "--none-mix",
        default="list_files:2,grep_text:1,read_file:1",
        help="Comma-separated action:weight entries for non-heavy examples.",
    )
    parser.add_argument("--tasks-output", type=Path, default=BASE_DIR / "data/docker_toolcall_tasks.generated.jsonl")
    parser.add_argument("--trace-output", type=Path, default=BASE_DIR / "run_metrics/docker_toolcall_runtime_trace.generated.jsonl")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    task_rows, trace_rows, counts = build_rows(args)
    write_jsonl(args.tasks_output, task_rows)
    write_jsonl(args.trace_output, trace_rows)
    print(
        json.dumps(
            {
                "tasks": len(task_rows),
                "trace_events": len(trace_rows),
                "tasks_output": str(args.tasks_output),
                "trace_output": str(args.trace_output),
                "label_counts": counts,
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
