from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List

from minimal_act_loop import (
    KeywordPlanningModel,
    MinimalActThinkingAgent,
    OpenAIChatStepModel,
    build_runtime,
    make_default_tools,
)


BASE_DIR = Path(__file__).resolve().parent


def iter_tasks(path: Path) -> Iterable[Dict[str, Any]]:
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("{"):
            payload = json.loads(text)
            task = str(payload.get("task", "")).strip()
            if not task:
                raise ValueError(f"Missing task at line {index}: {line}")
            yield {"task": task, "metadata": dict(payload.get("metadata", {}))}
        else:
            yield {"task": text, "metadata": {}}


def build_model(args: argparse.Namespace):
    if args.model_backend == "keyword":
        return KeywordPlanningModel()
    if args.model_backend == "deepseek_chat":
        return OpenAIChatStepModel(
            model=args.llm_model if args.llm_model != os.environ.get("OPENAI_MODEL", "gpt-4.1-mini") else "deepseek-chat",
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            api_key=os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        )
    return OpenAIChatStepModel(
        model=args.llm_model,
        base_url=args.llm_base_url,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect Docker heavy-toolcall runtime traces from task prompts.")
    parser.add_argument("--tasks-file", type=Path, required=True, help="JSONL or plain text tasks.")
    parser.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    parser.add_argument("--trace-output", type=Path, default=BASE_DIR / "run_metrics/docker_toolcall_runtime_trace.jsonl")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--append", action="store_true", help="Append to an existing trace file instead of replacing it.")
    parser.add_argument(
        "--model-backend",
        choices=["keyword", "openai_chat", "deepseek_chat"],
        default="keyword",
        help="Planner backend used to collect trajectories.",
    )
    parser.add_argument("--llm-model", default=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--llm-base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    tasks = list(iter_tasks(args.tasks_file))
    args.trace_output.parent.mkdir(parents=True, exist_ok=True)
    if not args.append:
        args.trace_output.write_text("", encoding="utf-8")

    runtime = build_runtime(args.runtime_config, args.trace_output)
    workspace_root = Path.cwd().resolve()
    runtime.configure_workspace(workspace_root)
    agent = MinimalActThinkingAgent(
        model=build_model(args),
        tools=make_default_tools(runtime=runtime, workspace_root=workspace_root),
        runtime=runtime,
        max_steps=args.max_steps,
    )

    results: List[Dict[str, Any]] = []
    try:
        for index, task in enumerate(tasks, start=1):
            state = agent.run(task=task["task"])
            results.append(
                {
                    "index": index,
                    "session_id": state.session_id,
                    "task": task["task"],
                    "steps": state.step_idx,
                    "final_answer": state.final_answer,
                }
            )
    finally:
        runtime.shutdown()

    print(
        json.dumps(
            {
                "tasks": len(tasks),
                "trace_output": str(args.trace_output),
                "results": results,
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
