from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


BASE_DIR = Path(__file__).resolve().parent

HEAVY_TOOL_TO_IMAGE = {
    "run_python": "python-build",
    "run_shell_in_docker": "python-build",
    "run_pytest": "python-build",
    "run_node": "node-build",
    "browser_screenshot": "browser-playwright",
    "sql_query": "postgres-client",
}

ALL_TOOLS = [
    "list_files",
    "read_file",
    "grep_text",
    "read_schema",
    "browser_navigate",
    "run_python",
    "run_shell_in_docker",
    "run_pytest",
    "run_node",
    "browser_screenshot",
    "sql_query",
]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def choice_weighted(rng: random.Random, items: Sequence[Tuple[str, float]]) -> str:
    total = sum(weight for _, weight in items)
    sample = rng.random() * total
    running = 0.0
    for item, weight in items:
        running += weight
        if sample <= running:
            return item
    return items[-1][0]


def tool_args(tool_name: str, scenario: Dict[str, Any]) -> Dict[str, Any]:
    if tool_name == "list_files":
        return {"path": "."}
    if tool_name == "read_file":
        return {"path": scenario.get("read_path", "README.md")}
    if tool_name == "grep_text":
        return {"pattern": scenario.get("grep_pattern", "TODO"), "path": "."}
    if tool_name == "read_schema":
        return {"path": scenario.get("schema_path", "schema.sql")}
    if tool_name == "browser_navigate":
        return {"url": scenario.get("url", "http://localhost:3000")}
    if tool_name == "run_python":
        return {"code": scenario.get("run_payload", "print('ok')")}
    if tool_name == "run_shell_in_docker":
        return {"command": scenario.get("run_payload", "python -m py_compile src/app.py")}
    if tool_name == "run_pytest":
        return {"path": scenario.get("run_payload", "tests")}
    if tool_name == "run_node":
        return {"code": scenario.get("run_payload", "console.log('ok')")}
    if tool_name == "browser_screenshot":
        return {"selector": scenario.get("selector", "body")}
    if tool_name == "sql_query":
        return {"query": scenario.get("query", "select 1")}
    return {}


def make_before_event(session_id: str, tool_name: str, scenario: Dict[str, Any], timestamp: float) -> Dict[str, Any]:
    image_alias = HEAVY_TOOL_TO_IMAGE.get(tool_name)
    return {
        "type": "before_tool_call",
        "session_id": session_id,
        "tool_name": tool_name,
        "tool_args": tool_args(tool_name, scenario),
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


def posterior_for(
    true_tool: str,
    *,
    mode: str,
    rng: random.Random,
    distractors: Sequence[str],
) -> Dict[str, float]:
    if mode == "empty":
        return {}
    labels = [true_tool] + [tool for tool in distractors if tool != true_tool]
    if mode == "uniform":
        value = 1.0 / len(labels)
        return {tool: value for tool in labels}
    if mode == "noisy":
        scores = {}
        for tool in labels:
            base = 0.34 if tool == true_tool else rng.uniform(0.08, 0.30)
            scores[tool] = max(0.001, base + rng.uniform(-0.08, 0.08))
        total = sum(scores.values())
        return {tool: value / total for tool, value in scores.items()}
    scores = {tool: rng.uniform(0.02, 0.12) for tool in labels}
    scores[true_tool] = rng.uniform(0.68, 0.92)
    total = sum(scores.values())
    return {tool: value / total for tool, value in scores.items()}


def make_thinking_event(
    session_id: str,
    task: str,
    step_idx: int,
    thought: str,
    history: List[str],
    next_tool: str,
    timestamp: float,
    rng: random.Random,
    posterior_mode: str,
    distractors: Sequence[str],
) -> Dict[str, Any]:
    return {
        "type": "thinking_step",
        "session_id": session_id,
        "tool_posterior": posterior_for(next_tool, mode=posterior_mode, rng=rng, distractors=distractors),
        "history": list(history),
        "metadata": {"step_idx": step_idx, "thought": thought, "task": task},
        "timestamp": timestamp,
    }


def obs(tool: str, text: str) -> str:
    return f"{tool}:success output={text}"


def random_route_code(rng: random.Random, used: set[str]) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    while True:
        code = f"{rng.choice(alphabet)}{rng.randrange(100, 999)}"
        if code not in used:
            used.add(code)
            return code


def mk_python_project(rng: random.Random, index: int) -> Dict[str, Any]:
    final = choice_weighted(rng, [("run_pytest", 0.55), ("run_python", 0.25), ("run_shell_in_docker", 0.20)])
    files = rng.choice(
        [
            "pyproject.toml pytest.ini src/service.py src/parser.py tests/test_service.py README.md",
            "requirements.txt setup.cfg app/main.py app/utils.py tests/test_cli.py docs/usage.md",
            "tox.ini src/package/__init__.py src/package/worker.py tests/test_worker.py scripts/check.py",
        ]
    )
    if final == "run_pytest":
        read_path = rng.choice(["pytest.ini", "tests/test_service.py", "tests/test_cli.py"])
        detail = rng.choice(
            [
                "pytest config discovered; tests assert parser behavior and require collection",
                "test file imports package and marks integration-free unit checks",
                "recent edit touched src module; validation should execute pytest target",
            ]
        )
        payload = rng.choice(["tests", "tests/test_service.py", "."])
    elif final == "run_python":
        read_path = rng.choice(["scripts/check.py", "app/main.py", "src/service.py"])
        detail = rng.choice(
            [
                "file exposes a main guard and a deterministic smoke function",
                "script prints json diagnostics without requiring pytest fixtures",
                "module can be imported and called directly for a fast runtime check",
            ]
        )
        payload = rng.choice(["import json; print(json.dumps({'ok': True}))", "print(sum(range(10)))"])
    else:
        read_path = rng.choice(["requirements.txt", "pyproject.toml", "setup.cfg"])
        detail = rng.choice(
            [
                "configuration asks for bytecode compilation across project modules",
                "dependency metadata changed; shell validation should compile sources",
                "build note requests python -m py_compile before packaging",
            ]
        )
        payload = rng.choice(["python -m py_compile src/service.py", "python -m compileall -q src"])
    return {
        "scenario": "python_project",
        "task": rng.choice(
            [
                f"validate repository behavior after a Python change #{index}",
                f"decide the correct local verification step for this project #{index}",
                f"inspect the project and run the right isolated check #{index}",
            ]
        ),
        "steps": [
            ("list_files", "Inspect the project layout before choosing an execution path.", []),
            ("read_file", "Use the listed files to read the most informative project clue.", [obs("list_files", files)]),
            (
                final,
                "The observation identifies the validation mode; launch the matching heavy tool.",
                [obs("list_files", files), obs("read_file", f"path={read_path}; {detail}")],
            ),
        ],
        "read_path": read_path,
        "run_payload": payload,
        "distractors": ["run_node", "run_shell_in_docker", "run_pytest", "run_python"],
        "final_tool": final,
    }


def mk_node_project(rng: random.Random, index: int) -> Dict[str, Any]:
    files = rng.choice(
        [
            "package.json package-lock.json src/index.js src/lib.js test/index.test.js README.md",
            "pnpm-lock.yaml package.json vite.config.js src/App.jsx tests/app.spec.js",
            "package.json tsconfig.json src/server.ts src/routes.ts test/server.test.ts",
        ]
    )
    detail = rng.choice(
        [
            "package scripts include node smoke and test uses npm runner",
            "entrypoint is JavaScript and requested check is runtime-level",
            "node package metadata is the decisive execution clue",
        ]
    )
    return {
        "scenario": "node_project",
        "task": rng.choice(
            [
                f"validate the JavaScript project in an isolated runtime #{index}",
                f"choose the proper executable check for this repository #{index}",
                f"inspect files and run the matching runtime action #{index}",
            ]
        ),
        "steps": [
            ("list_files", "Inspect the workspace before deciding the runtime.", []),
            ("read_file", "Read the package metadata exposed by the file listing.", [obs("list_files", files)]),
            (
                "run_node",
                "The package metadata points to a Node execution path.",
                [obs("list_files", files), obs("read_file", f"path=package.json; {detail}")],
            ),
        ],
        "read_path": "package.json",
        "run_payload": rng.choice(["console.log('node-ok')", "console.log(JSON.stringify({ok:true}))"]),
        "distractors": ["run_python", "run_shell_in_docker", "run_node", "run_pytest"],
        "final_tool": "run_node",
    }


def mk_browser_project(rng: random.Random, index: int) -> Dict[str, Any]:
    files = rng.choice(
        [
            "package.json playwright.config.ts src/pages/Home.jsx public/index.html",
            "app.py templates/index.html static/app.js playwright.config.py",
            "frontend/package.json src/App.tsx tests/visual.spec.ts",
        ]
    )
    return {
        "scenario": "browser_project",
        "task": rng.choice(
            [
                f"inspect a local web app and capture the resulting page #{index}",
                f"open the app route and take a browser observation #{index}",
                f"use the browser after confirming the frontend target #{index}",
            ]
        ),
        "steps": [
            ("list_files", "Inspect the web project layout before using browser tools.", []),
            ("browser_navigate", "Navigate to the local route indicated by the project.", [obs("list_files", files)]),
            (
                "browser_screenshot",
                "The page is loaded; capture the viewport for inspection.",
                [obs("list_files", files), obs("browser_navigate", "url=http://localhost:3000; status=loaded; title=Dashboard")],
            ),
        ],
        "url": "http://localhost:3000",
        "selector": "body",
        "distractors": ["browser_screenshot", "run_node", "run_python", "read_file"],
        "final_tool": "browser_screenshot",
    }


def mk_database_project(rng: random.Random, index: int) -> Dict[str, Any]:
    files = rng.choice(
        [
            "schema.sql migrations/001_init.sql queries/report.sql README.md",
            "db/schema.sql app/models.py scripts/check_query.sql",
            "postgres/schema.sql postgres/seed.sql analytics/monthly.sql",
        ]
    )
    schema = rng.choice(
        [
            "tables users(id,email) orders(id,user_id,total); need aggregate query",
            "tables documents(id,status,created_at); requested status count",
            "tables runs(id,latency_ms,image); requested latency summary",
        ]
    )
    return {
        "scenario": "database_project",
        "task": rng.choice(
            [
                f"inspect database assets and run the needed query #{index}",
                f"choose whether the next step is schema reading or query execution #{index}",
                f"use the repository state to perform the SQL action #{index}",
            ]
        ),
        "steps": [
            ("list_files", "Inspect repository files for database assets.", []),
            ("read_schema", "The listing exposes schema files; read the schema before querying.", [obs("list_files", files)]),
            (
                "sql_query",
                "The schema is now known; run the requested query.",
                [obs("list_files", files), obs("read_schema", f"path=schema.sql; {schema}")],
            ),
        ],
        "schema_path": "schema.sql",
        "query": rng.choice(["select count(*) from users", "select status, count(*) from documents group by status"]),
        "distractors": ["sql_query", "run_python", "grep_text", "read_file"],
        "final_tool": "sql_query",
    }


def mk_ambiguous_project(rng: random.Random, index: int) -> Dict[str, Any]:
    final = choice_weighted(
        rng,
        [
            ("run_pytest", 0.22),
            ("run_python", 0.16),
            ("run_shell_in_docker", 0.14),
            ("run_node", 0.22),
            ("browser_screenshot", 0.14),
            ("sql_query", 0.12),
        ],
    )
    files = rng.choice(
        [
            "package.json pyproject.toml schema.sql src/core.py src/app.js tests/spec_a.py public/index.html README.md",
            "workspace.toml manifest.json db/schema.sql app/service.py web/main.jsx checks/unit_case.py docs/runbook.md",
            "project.yaml package.json migrations/001.sql lib/worker.py frontend/App.tsx quality/suite_a.py",
        ]
    )
    route_specs = {
        "run_pytest": (
            "batch evidence: multiple cases must be collected before a verdict",
            "quality/suite_a.py",
        ),
        "run_python": (
            "single evidence: one deterministic expression is enough",
            "print('probe-ok')",
        ),
        "run_shell_in_docker": (
            "artifact evidence: source files must be validated as build inputs",
            "python -m py_compile src/core.py",
        ),
        "run_node": (
            "script evidence: manifest entry selects a JavaScript runtime",
            "console.log('script-ok')",
        ),
        "browser_screenshot": (
            "surface evidence: rendered page state must be observed",
            "body",
        ),
        "sql_query": (
            "relation evidence: grouped rows must be computed from schema",
            "select status, count(*) from documents group by status",
        ),
    }
    used_codes: set[str] = set()
    route_codes = {tool: random_route_code(rng, used_codes) for tool in route_specs}
    route_items = list(route_specs.items())
    rng.shuffle(route_items)
    route_text = "; ".join(
        f"{route_codes[tool]} {description}"
        for tool, (description, _payload) in route_items
    )
    read_path = "quality_card.md"
    detail = f"selected {route_codes[final]}; routes {route_text}"
    payload = route_specs[final][1]
    steps: List[Tuple[str, str, List[str]]]
    if final == "browser_screenshot":
        steps = [
            ("list_files", "Inspect the workspace state.", []),
            ("read_file", "Read the routing card selected by the workspace state.", [obs("list_files", files)]),
            (
                "browser_navigate",
                "Perform the prerequisite state transition.",
                [obs("list_files", files), obs("read_file", f"path={read_path}; {detail}")],
            ),
            (
                final,
                "Use the latest state to choose the next operation.",
                [
                    obs("list_files", files),
                    obs("read_file", f"path={read_path}; {detail}"),
                    obs("browser_navigate", "url=http://localhost:3000; state=ready; surface=primary"),
                ],
            ),
        ]
    else:
        steps = [
            ("list_files", "Inspect the workspace state.", []),
            ("read_file", "Read the routing card selected by the workspace state.", [obs("list_files", files)]),
            (
                final,
                "Use the latest state to choose the next operation.",
                [obs("list_files", files), obs("read_file", f"path={read_path}; {detail}")],
            ),
        ]
    scenario = {
        "scenario": "ambiguous_project",
        "task": rng.choice(
            [
                f"inspect a mixed workspace and choose the correct isolated operation #{index}",
                f"route the next tool from repository observations #{index}",
                f"use the latest local evidence to pick the execution path #{index}",
            ]
        ),
        "steps": steps,
        "read_path": read_path,
        "schema_path": "db/schema.sql",
        "url": "http://localhost:3000",
        "selector": "body",
        "query": payload if final == "sql_query" else "select 1",
        "run_payload": payload,
        "distractors": ["run_node", "run_shell_in_docker", "run_pytest", "run_python", "browser_screenshot", "sql_query"],
        "final_tool": final,
    }
    return scenario


def mk_non_heavy(rng: random.Random, index: int) -> Dict[str, Any]:
    final = choice_weighted(rng, [("list_files", 0.30), ("read_file", 0.38), ("grep_text", 0.32)])
    if final == "list_files":
        return {
            "scenario": "non_heavy_list",
            "task": f"inspect workspace structure before giving a summary #{index}",
            "steps": [("list_files", "Only a directory overview is needed.", [])],
            "distractors": ["read_file", "grep_text", "run_pytest"],
            "final_tool": "list_files",
        }
    if final == "read_file":
        return {
            "scenario": "non_heavy_read",
            "task": f"read the documented configuration detail #{index}",
            "steps": [
                ("list_files", "Find the relevant documentation file first.", []),
                ("read_file", "Read the file named by the listing.", [obs("list_files", "README.md docs/config.md src/app.py")]),
            ],
            "read_path": "docs/config.md",
            "distractors": ["read_file", "grep_text", "run_python"],
            "final_tool": "read_file",
        }
    return {
        "scenario": "non_heavy_search",
        "task": f"locate references to a configuration key #{index}",
        "steps": [
            ("list_files", "Inspect files before text search.", []),
            ("grep_text", "Search the repository for the requested key.", [obs("list_files", "README.md src/config.py tests/test_config.py")]),
        ],
        "grep_pattern": "timeout",
        "distractors": ["grep_text", "read_file", "run_shell_in_docker"],
        "final_tool": "grep_text",
    }


SCENARIO_BUILDERS = {
    "python_project": mk_python_project,
    "node_project": mk_node_project,
    "browser_project": mk_browser_project,
    "database_project": mk_database_project,
    "ambiguous_project": mk_ambiguous_project,
    "non_heavy": mk_non_heavy,
}


def harden_scenario_text(scenario: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    generic_thoughts = [
        "Inspect the current state before choosing a tool.",
        "Use the newest observation to continue.",
        "Choose the next operation from state evidence.",
        "Apply the local evidence to the next step.",
    ]
    hardened_steps = []
    for step_idx, (tool_name, _thought, history) in enumerate(scenario["steps"]):
        thought = generic_thoughts[min(step_idx, len(generic_thoughts) - 1)]
        hardened_steps.append((tool_name, thought, history))
    scenario = dict(scenario)
    scenario["steps"] = hardened_steps
    scenario["task"] = rng.choice(
        [
            "continue the local verification workflow from observations",
            "select the next tool for a mixed workspace",
            "advance the agent state using repository evidence",
            "route a tool call from the observed project state",
        ]
    )
    scenario["scenario"] = f"strict_{scenario['scenario']}"
    return scenario


def make_scenario(rng: random.Random, index: int, heavy_ratio: float, difficulty: str) -> Dict[str, Any]:
    if rng.random() > heavy_ratio:
        scenario = mk_non_heavy(rng, index)
    else:
        if difficulty == "strict":
            kind = choice_weighted(
                rng,
                [
                    ("ambiguous_project", 0.86),
                    ("python_project", 0.06),
                    ("node_project", 0.03),
                    ("browser_project", 0.025),
                    ("database_project", 0.025),
                ],
            )
        else:
            kind = choice_weighted(
                rng,
                [
                    ("python_project", 0.44),
                    ("node_project", 0.26),
                    ("browser_project", 0.16),
                    ("database_project", 0.14),
                ],
            )
        scenario = SCENARIO_BUILDERS[kind](rng, index)
    if difficulty == "strict":
        scenario = harden_scenario_text(scenario, rng)
    return scenario


def build_trace_for_scenario(
    scenario: Dict[str, Any],
    *,
    index: int,
    rng: random.Random,
    posterior_mode: str,
) -> List[Dict[str, Any]]:
    session_id = f"stateful-{scenario['scenario']}-{index:06d}-{uuid.uuid4().hex[:8]}"
    ts = time.time() + index
    events: List[Dict[str, Any]] = []
    history: List[str] = []
    steps: List[Tuple[str, str, List[str]]] = scenario["steps"]
    for step_idx, (tool_name, thought, explicit_history) in enumerate(steps, start=1):
        if explicit_history:
            history = list(explicit_history)
        events.append(
            make_thinking_event(
                session_id,
                str(scenario["task"]),
                step_idx,
                thought,
                history,
                tool_name,
                ts + step_idx * 0.02,
                rng,
                posterior_mode,
                scenario.get("distractors", []),
            )
        )
        events.append(make_before_event(session_id, tool_name, scenario, ts + step_idx * 0.02 + 0.01))
        if not explicit_history:
            history.append(obs(tool_name, "ok"))
    events.append(
        {
            "type": "session_end",
            "session_id": session_id,
            "history": list(history),
            "last_tool_posterior": {},
            "last_triggered_image": HEAVY_TOOL_TO_IMAGE.get(str(scenario["final_tool"])),
            "timestamp": ts + len(steps) * 0.02 + 0.04,
        }
    )
    return events


def build_dataset(
    *,
    n: int,
    seed: int,
    heavy_ratio: float,
    posterior_mode: str,
    difficulty: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    tasks: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    scenario_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    for index in range(n):
        scenario = make_scenario(rng, index, heavy_ratio, difficulty)
        scenario_counts[str(scenario["scenario"])] += 1
        final_counts[str(scenario["final_tool"])] += 1
        tasks.append(
            {
                "task_id": f"stateful-{index:06d}",
                "task": scenario["task"],
                "scenario": scenario["scenario"],
                "final_tool": scenario["final_tool"],
                "final_image": HEAVY_TOOL_TO_IMAGE.get(str(scenario["final_tool"])),
            }
        )
        events = build_trace_for_scenario(scenario, index=index, rng=rng, posterior_mode=posterior_mode)
        trace.extend(events)
        for event in events:
            if event.get("type") == "before_tool_call":
                event_counts[str(event.get("tool_name"))] += 1
    summary = {
        "n": n,
        "seed": seed,
        "heavy_ratio": heavy_ratio,
        "posterior_mode": posterior_mode,
        "difficulty": difficulty,
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "final_tool_counts": dict(sorted(final_counts.items())),
        "tool_event_counts": dict(sorted(event_counts.items())),
        "trace_events": len(trace),
    }
    return tasks, trace, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate stateful Docker toolcall traces where observations determine the next action."
    )
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=248)
    parser.add_argument("--heavy-ratio", type=float, default=0.70)
    parser.add_argument(
        "--difficulty",
        choices=["standard", "strict"],
        default="strict",
        help="strict uses mixed-workspace scenarios and generic thoughts to reduce template leakage.",
    )
    parser.add_argument(
        "--posterior-mode",
        choices=["empty", "uniform", "noisy", "oracle"],
        default="empty",
        help="Planner posterior style. Use empty/noisy for leakage-resistant predictor experiments.",
    )
    parser.add_argument(
        "--tasks-output",
        type=Path,
        default=BASE_DIR / "data" / "docker_toolcall_tasks_10k_stateful.jsonl",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        default=BASE_DIR / "run_metrics" / "docker_toolcall_runtime_trace_10k_stateful.jsonl",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks, trace, summary = build_dataset(
        n=args.n,
        seed=args.seed,
        heavy_ratio=max(0.0, min(1.0, args.heavy_ratio)),
        posterior_mode=args.posterior_mode,
        difficulty=args.difficulty,
    )
    write_jsonl(args.tasks_output, tasks)
    write_jsonl(args.trace_output, trace)
    summary.update({"tasks_output": str(args.tasks_output), "trace_output": str(args.trace_output)})
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
