from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, Iterable, List

from collect_docker_toolcall_data import build_model, iter_tasks
from docker_toolcall_experiments import run_compare_presets
from minimal_act_loop import MinimalActThinkingAgent, build_runtime, make_default_tools


BASE_DIR = Path(__file__).resolve().parent


def collect_real_agent_trace(args: argparse.Namespace) -> Dict[str, Any]:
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
    return {"tasks": len(tasks), "trace_output": str(args.trace_output), "results": results}


def build_compare_args(args: argparse.Namespace) -> Namespace:
    return Namespace(
        trace=[args.trace_output],
        runtime_config=args.runtime_config,
        images_file=args.images_file,
        output_dir=args.output_dir,
        output_tag=args.output_tag,
        presets=args.presets,
        include_none=True,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
        preset_workers=args.preset_workers,
        top_k=args.top_k,
        no_posterior_features=args.no_posterior_features,
        bootstrap=args.bootstrap,
        step_ms=args.step_ms,
        launch_step=args.launch_step,
        posterior_repeat=args.posterior_repeat,
        benchmark_include_none=True,
        run_docker_benchmark=args.run_docker_benchmark,
        prepare_images=args.prepare_images,
        benchmark_repeats=args.benchmark_repeats,
        benchmark_sample_size=args.benchmark_sample_size,
        benchmark_sample_seed=args.benchmark_sample_seed,
        single_threshold=args.single_threshold,
        benchmark_top_k=args.benchmark_top_k,
        prefetch_threshold=args.prefetch_threshold,
        full_threshold=args.full_threshold,
        full_after_fraction=args.full_after_fraction,
        expected_latency_ms=args.expected_latency_ms,
        prefetch_cost_ms=args.prefetch_cost_ms,
        full_cost_ms=args.full_cost_ms,
        prefetch_gain_threshold=args.prefetch_gain_threshold,
        full_gain_threshold=args.full_gain_threshold,
        expected_gain_min_full_step=args.expected_gain_min_full_step,
        adaptive_budget=args.adaptive_budget,
        max_len=args.max_len,
        d_model=args.d_model,
        nhead=args.nhead,
        layers=args.layers,
        batch_size=args.batch_size,
        device=args.device,
        data_parallel=args.data_parallel,
        rl_warmup_epochs=args.rl_warmup_epochs,
        reward_exact=args.reward_exact,
        reward_image_hit=args.reward_image_hit,
        reward_heavy_gate=args.reward_heavy_gate,
        penalty_false_positive=args.penalty_false_positive,
        penalty_false_negative=args.penalty_false_negative,
        penalty_wrong_image=args.penalty_wrong_image,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect real agent traces and validate BOW/DL predictors.")
    parser.add_argument("--tasks-file", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    parser.add_argument("--images-file", type=Path, default=BASE_DIR / "example_images.json")
    parser.add_argument("--trace-output", type=Path, default=BASE_DIR / "run_metrics/real_agent_runtime_trace.jsonl")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "run_metrics/real_agent_validation")
    parser.add_argument("--output-tag", default="real_agent_v01")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--model-backend", choices=["keyword", "openai_chat", "deepseek_chat"], default="keyword")
    parser.add_argument("--llm-model", default="gpt-4.1-mini")
    parser.add_argument("--llm-base-url", default="https://api.openai.com/v1")
    parser.add_argument(
        "--presets",
        default="bow_mlp_action,transformer_action,rl_action",
        help="Comma-separated predictor presets for real trace validation.",
    )
    parser.add_argument("--dev-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=248)
    parser.add_argument("--preset-workers", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--no-posterior-features", action="store_true", default=True)
    parser.add_argument("--step-ms", type=int, default=300)
    parser.add_argument("--launch-step", type=int, default=4)
    parser.add_argument("--posterior-repeat", type=int, default=4)
    parser.add_argument("--run-docker-benchmark", action="store_true")
    parser.add_argument("--prepare-images", action="store_true")
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--benchmark-sample-size", type=int, default=50)
    parser.add_argument("--benchmark-sample-seed", type=int, default=248)
    parser.add_argument("--single-threshold", type=float, default=0.55)
    parser.add_argument("--benchmark-top-k", type=int, default=3)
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
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data-parallel", action="store_true")
    parser.add_argument("--rl-warmup-epochs", type=int, default=2)
    parser.add_argument("--reward-exact", type=float, default=0.35)
    parser.add_argument("--reward-image-hit", type=float, default=1.0)
    parser.add_argument("--reward-heavy-gate", type=float, default=0.25)
    parser.add_argument("--penalty-false-positive", type=float, default=0.35)
    parser.add_argument("--penalty-false-negative", type=float, default=0.65)
    parser.add_argument("--penalty-wrong-image", type=float, default=0.25)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    collection = collect_real_agent_trace(args)
    comparison = run_compare_presets(build_compare_args(args))
    print(
        json.dumps(
            {
                "collection": collection,
                "comparison_path": comparison["artifacts"]["comparison_path"],
                "debug_path": comparison["artifacts"]["debug_path"],
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
