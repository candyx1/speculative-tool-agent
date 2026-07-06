from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from docker_toolcall_learning import (
    NONE_LABEL,
    aggregate_image_probs,
    build_examples_from_runtime_trace,
    evaluate_model,
    export_benchmark_traces,
    label_for_example,
    load_runtime_mapping,
    save_model,
    split_examples,
    train_predictor,
    write_jsonl,
)


BASE_DIR = Path(__file__).resolve().parent


EXPERIMENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "bow_mlp_action": {
        "model_kind": "bow_mlp",
        "target_label": "tool",
        "hidden_size": 64,
        "epochs": 300,
        "learning_rate": 0.08,
        "max_vocab": 2000,
        "min_count": 1,
        "description": "Bag-of-words/state-feature MLP baseline trained on next action labels.",
    },
    "bow_mlp_action_wide": {
        "model_kind": "bow_mlp",
        "target_label": "tool",
        "hidden_size": 128,
        "epochs": 400,
        "learning_rate": 0.05,
        "max_vocab": 4000,
        "min_count": 1,
        "description": "Wider BOW MLP action baseline.",
    },
    "bow_mlp_image": {
        "model_kind": "bow_mlp",
        "target_label": "image",
        "hidden_size": 64,
        "epochs": 300,
        "learning_rate": 0.08,
        "max_vocab": 2000,
        "min_count": 1,
        "description": "Image-label ablation; useful to show why action-first prediction is cleaner.",
    },
    "transformer_action": {
        "model_kind": "transformer",
        "target_label": "tool",
        "hidden_size": 128,
        "epochs": 8,
        "learning_rate": 0.0008,
        "max_vocab": 12000,
        "min_count": 1,
        "max_len": 96,
        "d_model": 128,
        "nhead": 4,
        "layers": 2,
        "batch_size": 128,
        "description": "Transformer sequence classifier over task/thought/history context.",
    },
    "rl_action": {
        "model_kind": "rl",
        "target_label": "tool",
        "hidden_size": 128,
        "epochs": 6,
        "learning_rate": 0.0008,
        "max_vocab": 12000,
        "min_count": 1,
        "max_len": 96,
        "d_model": 128,
        "nhead": 4,
        "layers": 2,
        "batch_size": 128,
        "rl_warmup_epochs": 2,
        "reward_exact": 0.35,
        "reward_image_hit": 1.0,
        "reward_heavy_gate": 0.25,
        "penalty_false_positive": 0.35,
        "penalty_false_negative": 0.65,
        "penalty_wrong_image": 0.25,
        "description": "Transformer policy with supervised warm start and policy-gradient reward fine-tuning.",
    },
}


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def bootstrap_mean_ci(
    values: Sequence[float],
    iterations: int = 1000,
    seed: int = 248,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    clean = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not clean:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(max(1, iterations)):
        sample = [clean[rng.randrange(len(clean))] for _ in clean]
        means.append(float(np.mean(sample)))
    means.sort()
    low_idx = int((alpha / 2.0) * (len(means) - 1))
    high_idx = int((1.0 - alpha / 2.0) * (len(means) - 1))
    return {
        "n": len(clean),
        "mean": float(np.mean(clean)),
        "ci_low": means[low_idx],
        "ci_high": means[high_idx],
    }


def fraction_ci(
    records: Sequence[Dict[str, Any]],
    metric_fn: Callable[[Sequence[Dict[str, Any]]], Optional[float]],
    iterations: int,
    seed: int,
) -> Dict[str, Any]:
    if not records:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    values: List[float] = []
    for _ in range(max(1, iterations)):
        sample = [records[rng.randrange(len(records))] for _ in records]
        value = metric_fn(sample)
        if value is not None:
            values.append(float(value))
    point = metric_fn(records)
    if point is None or not values:
        return {"n": 0, "mean": point, "ci_low": None, "ci_high": None}
    values.sort()
    low_idx = int(0.025 * (len(values) - 1))
    high_idx = int(0.975 * (len(values) - 1))
    return {"n": len(records), "mean": float(point), "ci_low": values[low_idx], "ci_high": values[high_idx]}


def safe_divide(num: int, denom: int) -> Optional[float]:
    if denom <= 0:
        return None
    return num / denom


def build_prediction_records(
    *,
    model,
    examples,
    split_name: str,
    tool_to_image: Dict[str, str],
    top_k: int,
) -> List[Dict[str, Any]]:
    image_aliases = sorted(set(tool_to_image.values()))
    examples = list(examples)
    if examples:
        x = model.vectorizer.transform(examples)
        proba_matrix = model.predict_proba_matrix(x)
    else:
        proba_matrix = np.zeros((0, len(model.labels)), dtype=np.float32)
    records: List[Dict[str, Any]] = []
    for row_idx, example in enumerate(examples):
        true_primary_label = label_for_example(example, model.target_label)
        true_action = label_for_example(example, "tool")
        true_image = example.label_image
        primary_probs = {
            label: float(probability)
            for label, probability in zip(model.labels, proba_matrix[row_idx])
        }
        ranked_labels = sorted(primary_probs, key=primary_probs.get, reverse=True)
        pred_label = ranked_labels[0] if ranked_labels else NONE_LABEL
        image_probs = aggregate_image_probs(
            primary_probs=primary_probs,
            target_label=model.target_label,
            tool_to_image=tool_to_image,
            image_aliases=image_aliases,
        )
        ranked_images = sorted(image_probs, key=image_probs.get, reverse=True)
        pred_image = ranked_images[0] if ranked_images and image_probs[ranked_images[0]] > 0 else NONE_LABEL
        true_heavy = true_image != NONE_LABEL
        pred_heavy = pred_label != NONE_LABEL
        records.append(
            {
                "example_id": example.example_id,
                "session_id": example.session_id,
                "split": split_name,
                "step_idx": example.step_idx,
                "task": example.task,
                "thought": example.thought,
                "history": example.history,
                "true_action": true_action,
                "true_primary_label": true_primary_label,
                "true_image": true_image,
                "pred_primary_label": pred_label,
                "pred_image": pred_image,
                "true_heavy": true_heavy,
                "pred_heavy": pred_heavy,
                "primary_top1_hit": pred_label == true_primary_label,
                "primary_topk_hit": true_primary_label in ranked_labels[:top_k],
                "tool_top1_hit": (pred_label == true_action) if model.target_label == "tool" else None,
                "tool_topk_hit": (true_action in ranked_labels[:top_k]) if model.target_label == "tool" else None,
                "heavy_gate_tp": bool(true_heavy and pred_heavy),
                "heavy_gate_fp": bool((not true_heavy) and pred_heavy),
                "heavy_gate_fn": bool(true_heavy and (not pred_heavy)),
                "heavy_image_top1_hit": (pred_image == true_image) if true_heavy else None,
                "heavy_image_topk_hit": (true_image in ranked_images[:top_k]) if true_heavy else None,
                "primary_probs": primary_probs,
                "image_probs": image_probs,
            }
        )
    return records


def run_preset_job(job: Dict[str, Any]) -> Dict[str, Any]:
    preset_name = str(job["preset_name"])
    preset = dict(job["preset"])
    preset_dir = Path(job["preset_dir"])
    preset_dir.mkdir(parents=True, exist_ok=True)
    model_path = preset_dir / f"{preset_name}.model.json"
    prediction_records_path = preset_dir / f"{preset_name}.prediction_records.jsonl"
    benchmark_trace_path = preset_dir / f"{preset_name}.benchmark_traces.jsonl"
    train_examples = job["train_examples"]
    dev_examples = job["dev_examples"]
    examples = job["examples"]
    args_config = job["args_config"]
    tool_to_image = job["tool_to_image"]

    model = train_predictor(
        model_kind=str(preset.get("model_kind", "bow_mlp")),
        train_examples=train_examples,
        dev_examples=dev_examples,
        hidden_size=int(preset["hidden_size"]),
        epochs=int(preset["epochs"]),
        learning_rate=float(preset["learning_rate"]),
        seed=int(args_config["seed"]),
        max_vocab=int(preset["max_vocab"]),
        min_count=int(preset["min_count"]),
        target_label=str(preset["target_label"]),
        use_posterior=not bool(args_config["no_posterior_features"]),
        max_len=int(preset.get("max_len", args_config["max_len"])),
        d_model=int(preset.get("d_model", args_config["d_model"])),
        nhead=int(preset.get("nhead", args_config["nhead"])),
        layers=int(preset.get("layers", args_config["layers"])),
        batch_size=int(preset.get("batch_size", args_config["batch_size"])),
        rl_warmup_epochs=int(preset.get("rl_warmup_epochs", args_config["rl_warmup_epochs"])),
        device=str(args_config["device"]),
        data_parallel=bool(args_config["data_parallel"]),
        tool_to_image=tool_to_image,
        reward_exact=float(preset.get("reward_exact", args_config["reward_exact"])),
        reward_image_hit=float(preset.get("reward_image_hit", args_config["reward_image_hit"])),
        reward_heavy_gate=float(preset.get("reward_heavy_gate", args_config["reward_heavy_gate"])),
        penalty_false_positive=float(preset.get("penalty_false_positive", args_config["penalty_false_positive"])),
        penalty_false_negative=float(preset.get("penalty_false_negative", args_config["penalty_false_negative"])),
        penalty_wrong_image=float(preset.get("penalty_wrong_image", args_config["penalty_wrong_image"])),
    )
    save_model(model_path, model)

    train_metrics = evaluate_model(model, train_examples, top_k=int(args_config["top_k"]), tool_to_image=tool_to_image)
    dev_metrics = evaluate_model(model, dev_examples, top_k=int(args_config["top_k"]), tool_to_image=tool_to_image)
    train_records = build_prediction_records(
        model=model,
        examples=train_examples,
        split_name="train",
        tool_to_image=tool_to_image,
        top_k=int(args_config["top_k"]),
    )
    dev_records = build_prediction_records(
        model=model,
        examples=dev_examples,
        split_name="dev",
        tool_to_image=tool_to_image,
        top_k=int(args_config["top_k"]),
    )
    all_records = train_records + dev_records
    write_jsonl(prediction_records_path, all_records)

    trace_count = export_benchmark_traces(
        examples=examples,
        model=model,
        runtime_config=Path(args_config["runtime_config"]),
        images_file=Path(args_config["images_file"]),
        output=benchmark_trace_path,
        step_ms=int(args_config["step_ms"]),
        launch_step=int(args_config["launch_step"]),
        posterior_repeat=int(args_config["posterior_repeat"]),
        include_none_labels=bool(args_config["benchmark_include_none"]),
    )

    docker_benchmark = None
    if bool(args_config["run_docker_benchmark"]):
        docker_benchmark = run_docker_benchmark_for_trace(
            trace_file=benchmark_trace_path,
            images_file=Path(args_config["images_file"]),
            prepare_images=bool(args_config["prepare_images"]),
            run_prefix=f"docker-compare-{preset_name}",
            single_threshold=float(args_config["single_threshold"]),
            top_k=int(args_config["benchmark_top_k"]),
            prefetch_threshold=float(args_config["prefetch_threshold"]),
            full_threshold=float(args_config["full_threshold"]),
            full_after_fraction=float(args_config["full_after_fraction"]),
            expected_latency_ms=float(args_config["expected_latency_ms"]),
            prefetch_cost_ms=float(args_config["prefetch_cost_ms"]),
            full_cost_ms=float(args_config["full_cost_ms"]),
            prefetch_gain_threshold=float(args_config["prefetch_gain_threshold"]),
            full_gain_threshold=float(args_config["full_gain_threshold"]),
            expected_gain_min_full_step=int(args_config["expected_gain_min_full_step"]),
            adaptive_budget=float(args_config["adaptive_budget"]),
            repeats=int(args_config["benchmark_repeats"]),
            sample_size=int(args_config["benchmark_sample_size"]),
            sample_seed=int(args_config["benchmark_sample_seed"]),
            policy_workers=int(args_config["benchmark_policy_workers"]),
        )

    wrong_cases = [
        record
        for record in dev_records
        if not record["tool_top1_hit"] or record["heavy_gate_fp"] or record["heavy_gate_fn"]
    ][:20]
    summary = {
        "preset": preset_name,
        "description": preset["description"],
        "config": preset,
        "model_path": str(model_path),
        "prediction_records_path": str(prediction_records_path),
        "benchmark_trace_path": str(benchmark_trace_path),
        "benchmark_trace_count": trace_count,
        "train_metrics": train_metrics,
        "dev_metrics": dev_metrics,
        "dev_bootstrap": summarize_prediction_records(
            dev_records,
            bootstrap=int(args_config["bootstrap"]),
            seed=int(args_config["seed"]),
        ),
        "docker_benchmark": docker_benchmark,
    }
    return {
        "preset_name": preset_name,
        "summary": summary,
        "debug": {
            "summary": summary,
            "wrong_or_gate_cases": wrong_cases,
            "train_preview": train_records[:10],
            "dev_preview": dev_records[:10],
        },
    }


def summarize_prediction_records(
    records: Sequence[Dict[str, Any]],
    bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    def mean_bool(key: str, subset: Sequence[Dict[str, Any]]) -> Optional[float]:
        values = [record.get(key) for record in subset if record.get(key) is not None]
        if not values:
            return None
        return float(np.mean([bool(value) for value in values]))

    def precision(subset: Sequence[Dict[str, Any]]) -> Optional[float]:
        tp = sum(1 for record in subset if record["heavy_gate_tp"])
        fp = sum(1 for record in subset if record["heavy_gate_fp"])
        return safe_divide(tp, tp + fp)

    def recall(subset: Sequence[Dict[str, Any]]) -> Optional[float]:
        tp = sum(1 for record in subset if record["heavy_gate_tp"])
        fn = sum(1 for record in subset if record["heavy_gate_fn"])
        return safe_divide(tp, tp + fn)

    heavy_records = [record for record in records if record["true_heavy"]]
    late_records = [record for record in records if int(record.get("step_idx", 0)) >= 3]
    heavy_late_records = [record for record in late_records if record["true_heavy"]]
    return {
        "count": len(records),
        "heavy_count": len(heavy_records),
        "late_count": len(late_records),
        "heavy_late_count": len(heavy_late_records),
        "primary_top1_accuracy": fraction_ci(records, lambda rows: mean_bool("primary_top1_hit", rows), bootstrap, seed),
        "primary_topk_accuracy": fraction_ci(records, lambda rows: mean_bool("primary_topk_hit", rows), bootstrap, seed),
        "tool_top1_accuracy": fraction_ci(records, lambda rows: mean_bool("tool_top1_hit", rows), bootstrap, seed),
        "tool_topk_accuracy": fraction_ci(records, lambda rows: mean_bool("tool_topk_hit", rows), bootstrap, seed),
        "heavy_tool_top1_accuracy": fraction_ci(
            heavy_records,
            lambda rows: mean_bool("tool_top1_hit", rows),
            bootstrap,
            seed,
        ),
        "late_tool_top1_accuracy": fraction_ci(
            late_records,
            lambda rows: mean_bool("tool_top1_hit", rows),
            bootstrap,
            seed,
        ),
        "heavy_late_tool_top1_accuracy": fraction_ci(
            heavy_late_records,
            lambda rows: mean_bool("tool_top1_hit", rows),
            bootstrap,
            seed,
        ),
        "heavy_gate_precision": fraction_ci(records, precision, bootstrap, seed),
        "heavy_gate_recall": fraction_ci(records, recall, bootstrap, seed),
        "heavy_image_top1_accuracy": fraction_ci(
            heavy_records,
            lambda rows: mean_bool("heavy_image_top1_hit", rows),
            bootstrap,
            seed,
        ),
        "heavy_image_topk_accuracy": fraction_ci(
            heavy_records,
            lambda rows: mean_bool("heavy_image_topk_hit", rows),
            bootstrap,
            seed,
        ),
        "heavy_gate_confusion": {
            "tp": sum(1 for record in records if record["heavy_gate_tp"]),
            "fp": sum(1 for record in records if record["heavy_gate_fp"]),
            "fn": sum(1 for record in records if record["heavy_gate_fn"]),
            "tn": sum(1 for record in records if (not record["true_heavy"] and not record["pred_heavy"])),
        },
    }


def build_debug_bundle(
    *,
    comparison_path: Path,
    dataset_path: Path,
    train_examples,
    dev_examples,
    comparison: Dict[str, Any],
    preset_debug: Dict[str, Any],
) -> Dict[str, Any]:
    all_examples = list(train_examples) + list(dev_examples)
    train_sessions = {example.session_id for example in train_examples}
    dev_sessions = {example.session_id for example in dev_examples}
    session_overlap = sorted(train_sessions & dev_sessions)
    return {
        "schema": "docker_toolcall_debug_bundle_v1",
        "comparison_path": str(comparison_path),
        "dataset_path": str(dataset_path),
        "dataset": {
            "num_examples": len(all_examples),
            "train_count": len(train_examples),
            "dev_count": len(dev_examples),
            "tool_label_counts": dict(collections.Counter(label_for_example(example, "tool") for example in all_examples)),
            "image_label_counts": dict(collections.Counter(example.label_image for example in all_examples)),
            "train_session_count": len(train_sessions),
            "dev_session_count": len(dev_sessions),
            "session_overlap_count": len(session_overlap),
            "session_overlap_preview": session_overlap[:20],
            "train_ids": [example.example_id for example in train_examples],
            "dev_ids": [example.example_id for example in dev_examples],
        },
        "comparison_keys": list(comparison.get("presets", {}).keys()),
        "presets": preset_debug,
        "notes": [
            "Action prediction is the primary learning task.",
            "Image prediction metrics are computed only on true heavy-tool examples.",
            "Docker benchmark is optional because it requires a live Docker daemon.",
        ],
    }


def aggregate_benchmark_repeats(repeat_payloads: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not repeat_payloads:
        return {"skipped": True, "reason": "no_repeats"}
    first_skipped = next((payload for payload in repeat_payloads if payload.get("skipped")), None)
    if first_skipped is not None:
        return first_skipped

    by_policy: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    trace_count = 0
    for payload in repeat_payloads:
        trace_count = int(payload.get("trace_count", trace_count))
        for result in payload.get("results", []):
            by_policy[str(result["policy_name"])].append(result)

    results: List[Dict[str, Any]] = []
    for policy_name, rows in sorted(by_policy.items()):
        aggregated = {"policy_name": policy_name, "traces": trace_count, "repeat_count": len(rows)}
        numeric_keys = [
            "mean_launch_latency_ms",
            "p95_launch_latency_ms",
            "warm_hit_rate",
            "full_ready_rate",
            "mean_wasted_warm_cost",
            "mean_total_warm_cost",
        ]
        for key in numeric_keys:
            values = [float(row[key]) for row in rows if key in row and row[key] is not None]
            aggregated[key] = float(np.mean(values)) if values else None
            aggregated[f"{key}_std"] = float(np.std(values)) if len(values) > 1 else 0.0
        aggregated["repeat_values"] = rows
        results.append(aggregated)

    baseline = next((row for row in results if row["policy_name"] == "baseline"), None)
    if baseline and baseline.get("mean_launch_latency_ms") is not None:
        baseline_mean = float(baseline["mean_launch_latency_ms"])
        baseline_p95 = float(baseline.get("p95_launch_latency_ms") or 0.0)
        for row in results:
            if row.get("mean_launch_latency_ms") is not None:
                row["mean_launch_delta_vs_baseline_ms"] = float(row["mean_launch_latency_ms"]) - baseline_mean
            if row.get("p95_launch_latency_ms") is not None:
                row["p95_launch_delta_vs_baseline_ms"] = float(row["p95_launch_latency_ms"]) - baseline_p95

    return {"skipped": False, "trace_count": trace_count, "repeat_count": len(repeat_payloads), "results": results}


def run_docker_benchmark_for_trace(
    *,
    trace_file: Path,
    images_file: Path,
    prepare_images: bool,
    run_prefix: str,
    single_threshold: float,
    top_k: int,
    prefetch_threshold: float,
    full_threshold: float,
    full_after_fraction: float,
    expected_latency_ms: float,
    prefetch_cost_ms: float,
    full_cost_ms: float,
    prefetch_gain_threshold: float,
    full_gain_threshold: float,
    expected_gain_min_full_step: int,
    adaptive_budget: float,
    repeats: int = 1,
    sample_size: int = 0,
    sample_seed: int = 248,
    policy_workers: int = 1,
) -> Optional[Dict[str, Any]]:
    from speculative_tool_mvp import (
        AdaptiveBudgetPolicy,
        BaselinePolicy,
        ExpectedGainPolicy,
        SingleHeadPolicy,
        TopKStagedPolicy,
        docker_prepare_images,
        docker_available,
        load_image_specs,
        load_traces,
        simulate,
    )

    if not docker_available():
        return {"skipped": True, "reason": "docker_unavailable"}

    image_map = load_image_specs(images_file)
    traces = load_traces(trace_file)
    original_trace_count = len(traces)
    if sample_size and sample_size > 0 and sample_size < len(traces):
        rng = random.Random(sample_seed)
        indices = sorted(rng.sample(range(len(traces)), sample_size))
        traces = [traces[index] for index in indices]

    policy_factories: List[Callable[[], Any]] = [
        lambda: BaselinePolicy(),
        lambda: SingleHeadPolicy(threshold=single_threshold),
        lambda: TopKStagedPolicy(
            top_k=top_k,
            prefetch_threshold=prefetch_threshold,
            full_threshold=full_threshold,
            full_after_fraction=full_after_fraction,
        ),
        lambda: ExpectedGainPolicy(
            expected_latency_ms=expected_latency_ms,
            prefetch_cost_ms=prefetch_cost_ms,
            full_cost_ms=full_cost_ms,
            prefetch_gain_threshold=prefetch_gain_threshold,
            full_gain_threshold=full_gain_threshold,
            min_full_step=expected_gain_min_full_step,
            top_k=top_k,
        ),
        lambda: AdaptiveBudgetPolicy(
            budget_per_trace=adaptive_budget,
            prefetch_threshold=prefetch_threshold,
            full_threshold=full_threshold,
            top_k=top_k,
            expected_latency_ms=expected_latency_ms,
        ),
    ]

    if prepare_images:
        docker_prepare_images(image_map)

    def run_policy_job(repeat_idx: int, policy_index: int) -> Dict[str, Any]:
        policy = policy_factories[policy_index]()
        result = simulate(
            traces=traces,
            image_map=image_map,
            policy=policy,
            run_prefix=f"{run_prefix}-r{repeat_idx + 1}-{policy.name}",
            before_policy_command=None,
            before_trace_command=None,
            prepare_images=False,
        )
        row = asdict(result)
        row["notes"] = "prepared_images" if prepare_images else row.get("notes", "")
        return {"repeat_idx": repeat_idx, "policy_index": policy_index, "result": row}

    policy_workers = max(1, min(int(policy_workers), len(policy_factories) * max(1, repeats)))
    repeat_payloads: List[Dict[str, Any]] = []
    if policy_workers == 1:
        completed = [
            run_policy_job(repeat_idx, policy_index)
            for repeat_idx in range(max(1, repeats))
            for policy_index in range(len(policy_factories))
        ]
    else:
        completed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=policy_workers) as executor:
            futures = [
                executor.submit(run_policy_job, repeat_idx, policy_index)
                for repeat_idx in range(max(1, repeats))
                for policy_index in range(len(policy_factories))
            ]
            for future in concurrent.futures.as_completed(futures):
                completed.append(future.result())

    by_repeat: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for item in completed:
        by_repeat[int(item["repeat_idx"])].append(item)
    for repeat_idx in range(max(1, repeats)):
        ordered = sorted(by_repeat[repeat_idx], key=lambda item: int(item["policy_index"]))
        repeat_payloads.append(
            {"skipped": False, "trace_count": len(traces), "results": [item["result"] for item in ordered]}
        )
    aggregate = aggregate_benchmark_repeats(repeat_payloads)
    if not aggregate.get("skipped"):
        aggregate["original_trace_count"] = original_trace_count
        aggregate["sample_size"] = len(traces)
        aggregate["sample_seed"] = sample_seed
        aggregate["policy_workers"] = policy_workers
    return aggregate


def run_compare_presets(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"__{args.output_tag}" if args.output_tag else ""
    dataset_path = output_dir / f"docker_toolcall_dataset{tag}.jsonl"
    comparison_path = output_dir / f"docker_preset_comparison{tag}.json"
    debug_path = output_dir / f"docker_preset_comparison{tag}__debug.json"

    examples = []
    for trace_path in args.trace:
        examples.extend(
            build_examples_from_runtime_trace(
                trace_path=trace_path,
                runtime_config_path=args.runtime_config,
                include_none=args.include_none,
            )
        )
    if not examples:
        raise SystemExit("No examples were built from the requested trace files.")
    write_jsonl(dataset_path, [example.to_json() for example in examples])
    train_examples, dev_examples = split_examples(examples, dev_ratio=args.dev_ratio, seed=args.seed)
    tool_to_image = load_runtime_mapping(args.runtime_config)

    requested_presets = [item.strip() for item in args.presets.split(",") if item.strip()]
    for preset_name in requested_presets:
        if preset_name not in EXPERIMENT_PRESETS:
            raise SystemExit(f"Unknown preset: {preset_name}. Choices: {', '.join(sorted(EXPERIMENT_PRESETS))}")

    comparison: Dict[str, Any] = {
        "schema": "docker_toolcall_preset_comparison_v1",
        "artifacts": {
            "dataset_path": str(dataset_path),
            "comparison_path": str(comparison_path),
            "debug_path": str(debug_path),
            "runtime_config": str(args.runtime_config),
            "images_file": str(args.images_file),
        },
        "config": {
            "seed": args.seed,
            "dev_ratio": args.dev_ratio,
            "top_k": args.top_k,
            "bootstrap": args.bootstrap,
            "launch_step": args.launch_step,
            "posterior_repeat": args.posterior_repeat,
            "run_docker_benchmark": args.run_docker_benchmark,
            "benchmark_repeats": args.benchmark_repeats,
            "benchmark_include_none": args.benchmark_include_none,
            "benchmark_policy_workers": args.benchmark_policy_workers,
            "no_posterior_features": args.no_posterior_features,
        },
        "dataset": {
            "num_examples": len(examples),
            "train_count": len(train_examples),
            "dev_count": len(dev_examples),
            "tool_label_counts": dict(collections.Counter(label_for_example(example, "tool") for example in examples)),
            "image_label_counts": dict(collections.Counter(example.label_image for example in examples)),
        },
        "presets": {},
    }
    preset_debug: Dict[str, Any] = {}

    args_config = {
        "seed": args.seed,
        "top_k": args.top_k,
        "bootstrap": args.bootstrap,
        "runtime_config": str(args.runtime_config),
        "images_file": str(args.images_file),
        "step_ms": args.step_ms,
        "launch_step": args.launch_step,
        "posterior_repeat": args.posterior_repeat,
        "benchmark_include_none": args.benchmark_include_none,
        "run_docker_benchmark": args.run_docker_benchmark,
        "prepare_images": args.prepare_images,
        "single_threshold": args.single_threshold,
        "benchmark_top_k": args.benchmark_top_k,
        "prefetch_threshold": args.prefetch_threshold,
        "full_threshold": args.full_threshold,
        "full_after_fraction": args.full_after_fraction,
        "expected_latency_ms": args.expected_latency_ms,
        "prefetch_cost_ms": args.prefetch_cost_ms,
        "full_cost_ms": args.full_cost_ms,
        "prefetch_gain_threshold": args.prefetch_gain_threshold,
        "full_gain_threshold": args.full_gain_threshold,
        "expected_gain_min_full_step": args.expected_gain_min_full_step,
        "adaptive_budget": args.adaptive_budget,
        "benchmark_repeats": args.benchmark_repeats,
        "benchmark_sample_size": args.benchmark_sample_size,
        "benchmark_sample_seed": args.benchmark_sample_seed,
        "benchmark_policy_workers": args.benchmark_policy_workers,
        "no_posterior_features": args.no_posterior_features,
        "max_len": args.max_len,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "layers": args.layers,
        "batch_size": args.batch_size,
        "device": args.device,
        "data_parallel": args.data_parallel,
        "rl_warmup_epochs": args.rl_warmup_epochs,
        "reward_exact": args.reward_exact,
        "reward_image_hit": args.reward_image_hit,
        "reward_heavy_gate": args.reward_heavy_gate,
        "penalty_false_positive": args.penalty_false_positive,
        "penalty_false_negative": args.penalty_false_negative,
        "penalty_wrong_image": args.penalty_wrong_image,
    }
    jobs = [
        {
            "preset_name": preset_name,
            "preset": dict(EXPERIMENT_PRESETS[preset_name]),
            "preset_dir": str(output_dir / preset_name),
            "train_examples": train_examples,
            "dev_examples": dev_examples,
            "examples": examples,
            "args_config": args_config,
            "tool_to_image": tool_to_image,
        }
        for preset_name in requested_presets
    ]
    cpu_count = os.cpu_count() or 1
    worker_count = args.preset_workers
    if worker_count <= 0:
        worker_count = min(len(jobs), max(1, cpu_count // 2))
    worker_count = max(1, min(worker_count, len(jobs)))

    if worker_count == 1:
        job_results = [run_preset_job(job) for job in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_by_preset = {executor.submit(run_preset_job, job): job["preset_name"] for job in jobs}
            job_results = []
            for future in concurrent.futures.as_completed(future_by_preset):
                job_results.append(future.result())

    result_by_name = {str(result["preset_name"]): result for result in job_results}
    for preset_name in requested_presets:
        result = result_by_name[preset_name]
        comparison["presets"][preset_name] = result["summary"]
        preset_debug[preset_name] = result["debug"]

    write_json(comparison_path, comparison)
    debug_bundle = build_debug_bundle(
        comparison_path=comparison_path,
        dataset_path=dataset_path,
        train_examples=train_examples,
        dev_examples=dev_examples,
        comparison=comparison,
        preset_debug=preset_debug,
    )
    write_json(debug_path, debug_bundle)
    print(f"[COMPARE] Saved preset comparison to {comparison_path}")
    print(f"[DEBUG] Saved comparison debug bundle to {debug_path}")
    return comparison


def run_core_summary(args: argparse.Namespace) -> Dict[str, Any]:
    comparison = read_json(args.comparison)
    schema = str(comparison.get("schema", ""))
    if schema == "docker_toolcall_scheduler_comparison_v1":
        rows = []
        benchmark = comparison.get("benchmark", {})
        if benchmark and not benchmark.get("skipped"):
            for result in benchmark.get("results", []):
                rows.append(
                    {
                        "policy": result.get("policy_name"),
                        "trace_count": result.get("traces", benchmark.get("trace_count")),
                        "repeat_count": result.get("repeat_count", benchmark.get("repeat_count")),
                        "mean_launch_ms": result.get("mean_launch_latency_ms"),
                        "mean_launch_ms_std": result.get("mean_launch_latency_ms_std"),
                        "mean_delta_vs_baseline_ms": result.get("mean_launch_delta_vs_baseline_ms"),
                        "p95_launch_ms": result.get("p95_launch_latency_ms"),
                        "p95_launch_ms_std": result.get("p95_launch_latency_ms_std"),
                        "p95_delta_vs_baseline_ms": result.get("p95_launch_delta_vs_baseline_ms"),
                        "warm_hit_rate": result.get("warm_hit_rate"),
                        "full_ready_rate": result.get("full_ready_rate"),
                        "wasted_cost": result.get("mean_wasted_warm_cost"),
                        "total_cost": result.get("mean_total_warm_cost"),
                    }
                )
        output = {
            "schema": "docker_toolcall_scheduler_core_summary_v1",
            "comparison": str(args.comparison),
            "trace_file": comparison.get("trace_file"),
            "config": comparison.get("config", {}),
            "benchmark": {
                "skipped": benchmark.get("skipped", False) if isinstance(benchmark, dict) else None,
                "original_trace_count": benchmark.get("original_trace_count") if isinstance(benchmark, dict) else None,
                "trace_count": benchmark.get("trace_count") if isinstance(benchmark, dict) else None,
                "sample_size": benchmark.get("sample_size") if isinstance(benchmark, dict) else None,
                "sample_seed": benchmark.get("sample_seed") if isinstance(benchmark, dict) else None,
                "repeat_count": benchmark.get("repeat_count") if isinstance(benchmark, dict) else None,
                "policy_workers": benchmark.get("policy_workers") if isinstance(benchmark, dict) else None,
            },
            "rows": rows,
        }
        if args.output:
            write_json(args.output, output)
        print(json.dumps(output, ensure_ascii=True, indent=2, sort_keys=True))
        return output

    if schema and schema != "docker_toolcall_preset_comparison_v1":
        raise SystemExit(f"Unsupported comparison schema for core-summary: {schema}")

    rows = []
    for preset_name, summary in comparison.get("presets", {}).items():
        dev = summary.get("dev_metrics", {})
        boot = summary.get("dev_bootstrap", {})
        row = {
            "preset": preset_name,
            "target_label": dev.get("target_label"),
            "model_kind": dev.get("model_kind"),
            "dev_count": dev.get("count"),
            "heavy_count": boot.get("heavy_count"),
            "late_count": boot.get("late_count"),
            "heavy_late_count": boot.get("heavy_late_count"),
            "primary_top1": boot.get("primary_top1_accuracy"),
            "tool_top1": dev.get("tool_top1_accuracy"),
            "tool_top1_ci": boot.get("tool_top1_accuracy"),
            "heavy_tool_top1": boot.get("heavy_tool_top1_accuracy"),
            "late_tool_top1": boot.get("late_tool_top1_accuracy"),
            "heavy_late_tool_top1": boot.get("heavy_late_tool_top1_accuracy"),
            "heavy_gate_precision": dev.get("heavy_gate_precision"),
            "heavy_gate_recall": dev.get("heavy_gate_recall"),
            "heavy_image_top1": dev.get("heavy_image_top1_accuracy"),
            "benchmark_trace_count": summary.get("benchmark_trace_count"),
        }
        docker_benchmark = summary.get("docker_benchmark") or {}
        if docker_benchmark and not docker_benchmark.get("skipped"):
            row["docker_benchmark"] = docker_benchmark.get("results", [])
            row["docker_latency_delta"] = {
                result["policy_name"]: {
                    "mean_delta_ms": result.get("mean_launch_delta_vs_baseline_ms"),
                    "p95_delta_ms": result.get("p95_launch_delta_vs_baseline_ms"),
                    "warm_hit_rate": result.get("warm_hit_rate"),
                    "full_ready_rate": result.get("full_ready_rate"),
                    "wasted_cost": result.get("mean_wasted_warm_cost"),
                    "total_cost": result.get("mean_total_warm_cost"),
                    "repeat_count": result.get("repeat_count"),
                }
                for result in docker_benchmark.get("results", [])
            }
        rows.append(row)
    output = {"schema": "docker_toolcall_core_summary_v1", "comparison": str(args.comparison), "rows": rows}
    if args.output:
        write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=True, indent=2, sort_keys=True))
    return output


def run_compare_schedulers(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"__{args.output_tag}" if args.output_tag else ""
    comparison_path = output_dir / f"docker_scheduler_comparison{tag}.json"
    debug_path = output_dir / f"docker_scheduler_comparison{tag}__debug.json"
    benchmark = run_docker_benchmark_for_trace(
        trace_file=args.trace_file,
        images_file=args.images_file,
        prepare_images=args.prepare_images,
        run_prefix=f"docker-scheduler{tag or '__default'}",
        single_threshold=args.single_threshold,
        top_k=args.benchmark_top_k,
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
        repeats=args.benchmark_repeats,
        sample_size=args.benchmark_sample_size,
        sample_seed=args.benchmark_sample_seed,
        policy_workers=args.benchmark_policy_workers,
    )
    rows = []
    if benchmark and not benchmark.get("skipped"):
        for result in benchmark.get("results", []):
            rows.append(
                {
                    "policy": result.get("policy_name"),
                    "trace_count": benchmark.get("trace_count"),
                    "repeat_count": result.get("repeat_count"),
                    "mean_launch_ms": result.get("mean_launch_latency_ms"),
                    "p95_launch_ms": result.get("p95_launch_latency_ms"),
                    "mean_delta_vs_baseline_ms": result.get("mean_launch_delta_vs_baseline_ms"),
                    "p95_delta_vs_baseline_ms": result.get("p95_launch_delta_vs_baseline_ms"),
                    "warm_hit_rate": result.get("warm_hit_rate"),
                    "full_ready_rate": result.get("full_ready_rate"),
                    "wasted_cost": result.get("mean_wasted_warm_cost"),
                    "total_cost": result.get("mean_total_warm_cost"),
                }
            )
    comparison = {
        "schema": "docker_toolcall_scheduler_comparison_v1",
        "trace_file": str(args.trace_file),
        "images_file": str(args.images_file),
        "config": {
            "prepare_images": args.prepare_images,
            "benchmark_repeats": args.benchmark_repeats,
            "benchmark_sample_size": args.benchmark_sample_size,
            "benchmark_sample_seed": args.benchmark_sample_seed,
            "benchmark_policy_workers": args.benchmark_policy_workers,
            "single_threshold": args.single_threshold,
            "benchmark_top_k": args.benchmark_top_k,
            "prefetch_threshold": args.prefetch_threshold,
            "full_threshold": args.full_threshold,
            "full_after_fraction": args.full_after_fraction,
            "expected_latency_ms": args.expected_latency_ms,
            "prefetch_cost_ms": args.prefetch_cost_ms,
            "full_cost_ms": args.full_cost_ms,
            "prefetch_gain_threshold": args.prefetch_gain_threshold,
            "full_gain_threshold": args.full_gain_threshold,
            "adaptive_budget": args.adaptive_budget,
        },
        "benchmark": benchmark,
        "rows": rows,
    }
    write_json(comparison_path, comparison)
    write_json(debug_path, {"schema": "docker_toolcall_scheduler_debug_v1", "comparison": comparison})
    print(f"[SCHED] Saved scheduler comparison to {comparison_path}")
    print(f"[DEBUG] Saved scheduler debug bundle to {debug_path}")
    return comparison


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HotpotQAv2-style experiment harness for Docker heavy-toolcall.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    compare = subparsers.add_parser("compare-presets", help="Run preset comparison with debug bundle.")
    compare.add_argument("--trace", type=Path, nargs="+", required=True)
    compare.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    compare.add_argument("--images-file", type=Path, default=BASE_DIR / "example_images.json")
    compare.add_argument("--output-dir", type=Path, default=BASE_DIR / "run_metrics/docker_toolcall_comparison")
    compare.add_argument("--output-tag", default="")
    compare.add_argument(
        "--presets",
        default="bow_mlp_action,bow_mlp_action_wide,bow_mlp_image",
        help="Comma-separated preset names.",
    )
    compare.add_argument(
        "--include-none",
        action="store_true",
        default=True,
        help="Keep non-Docker actions as __none__ examples; enabled by default because gate metrics need negatives.",
    )
    compare.add_argument("--dev-ratio", type=float, default=0.25)
    compare.add_argument("--seed", type=int, default=248)
    compare.add_argument(
        "--preset-workers",
        type=int,
        default=0,
        help="Parallel preset workers. 0 means auto: min(preset_count, cpu_count // 2). Use 1 for serial debugging.",
    )
    compare.add_argument("--top-k", type=int, default=2)
    compare.add_argument(
        "--no-posterior-features",
        action="store_true",
        help="Train from task/thought/history context only; ignore tool_posterior features.",
    )
    compare.add_argument("--bootstrap", type=int, default=1000)
    compare.add_argument("--step-ms", type=int, default=300)
    compare.add_argument("--launch-step", type=int, default=4)
    compare.add_argument("--posterior-repeat", type=int, default=4)
    compare.add_argument(
        "--benchmark-include-none",
        action="store_true",
        default=True,
        help="Include __none__ examples in benchmark traces so false-positive prewarms count as wasted cost.",
    )
    compare.add_argument("--run-docker-benchmark", action="store_true")
    compare.add_argument("--prepare-images", action="store_true")
    compare.add_argument("--benchmark-repeats", type=int, default=1)
    compare.add_argument("--benchmark-sample-size", type=int, default=0)
    compare.add_argument("--benchmark-sample-seed", type=int, default=248)
    compare.add_argument(
        "--benchmark-policy-workers",
        type=int,
        default=1,
        help="Parallel scheduler policy workers inside each Docker benchmark. Use 1 for stable latency debugging.",
    )
    compare.add_argument("--single-threshold", type=float, default=0.55)
    compare.add_argument("--benchmark-top-k", type=int, default=3)
    compare.add_argument("--prefetch-threshold", type=float, default=0.18)
    compare.add_argument("--full-threshold", type=float, default=0.52)
    compare.add_argument("--full-after-fraction", type=float, default=0.35)
    compare.add_argument("--expected-latency-ms", type=float, default=700.0)
    compare.add_argument("--prefetch-cost-ms", type=float, default=90.0)
    compare.add_argument("--full-cost-ms", type=float, default=180.0)
    compare.add_argument("--prefetch-gain-threshold", type=float, default=0.0)
    compare.add_argument("--full-gain-threshold", type=float, default=0.0)
    compare.add_argument("--expected-gain-min-full-step", type=int, default=1)
    compare.add_argument("--adaptive-budget", type=float, default=1.4)
    compare.add_argument("--max-len", type=int, default=96)
    compare.add_argument("--d-model", type=int, default=128)
    compare.add_argument("--nhead", type=int, default=4)
    compare.add_argument("--layers", type=int, default=2)
    compare.add_argument("--batch-size", type=int, default=128)
    compare.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    compare.add_argument("--data-parallel", action="store_true")
    compare.add_argument("--rl-warmup-epochs", type=int, default=2)
    compare.add_argument("--reward-exact", type=float, default=0.35)
    compare.add_argument("--reward-image-hit", type=float, default=1.0)
    compare.add_argument("--reward-heavy-gate", type=float, default=0.25)
    compare.add_argument("--penalty-false-positive", type=float, default=0.35)
    compare.add_argument("--penalty-false-negative", type=float, default=0.65)
    compare.add_argument("--penalty-wrong-image", type=float, default=0.25)
    compare.set_defaults(func=run_compare_presets)

    summary = subparsers.add_parser("core-summary", help="Summarize a comparison JSON into compact table rows.")
    summary.add_argument("--comparison", type=Path, required=True)
    summary.add_argument("--output", type=Path, default=None)
    summary.set_defaults(func=run_core_summary)

    sched = subparsers.add_parser("compare-schedulers", help="Hotpot-style scheduler comparison on exported benchmark traces.")
    sched.add_argument("--trace-file", type=Path, required=True)
    sched.add_argument("--images-file", type=Path, default=BASE_DIR / "example_images.json")
    sched.add_argument("--output-dir", type=Path, default=BASE_DIR / "run_metrics/docker_scheduler_comparison")
    sched.add_argument("--output-tag", default="")
    sched.add_argument("--prepare-images", action="store_true")
    sched.add_argument("--benchmark-repeats", type=int, default=1)
    sched.add_argument("--benchmark-sample-size", type=int, default=0)
    sched.add_argument("--benchmark-sample-seed", type=int, default=248)
    sched.add_argument(
        "--benchmark-policy-workers",
        type=int,
        default=1,
        help="Parallel scheduler policy workers. Use 1 for stable latency debugging; 3-5 is faster for sweeps.",
    )
    sched.add_argument("--single-threshold", type=float, default=0.55)
    sched.add_argument("--benchmark-top-k", type=int, default=3)
    sched.add_argument("--prefetch-threshold", type=float, default=0.18)
    sched.add_argument("--full-threshold", type=float, default=0.52)
    sched.add_argument("--full-after-fraction", type=float, default=0.35)
    sched.add_argument("--expected-latency-ms", type=float, default=700.0)
    sched.add_argument("--prefetch-cost-ms", type=float, default=90.0)
    sched.add_argument("--full-cost-ms", type=float, default=180.0)
    sched.add_argument("--prefetch-gain-threshold", type=float, default=0.0)
    sched.add_argument("--full-gain-threshold", type=float, default=0.0)
    sched.add_argument("--expected-gain-min-full-step", type=int, default=1)
    sched.add_argument("--adaptive-budget", type=float, default=1.4)
    sched.set_defaults(func=run_compare_schedulers)

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
