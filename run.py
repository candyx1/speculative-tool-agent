import os
import json
import argparse
import random
import re
from os.path import join

from src import constants
from src.runner import HotPotQARun
from src.utils import Utils
from src.metrics import Metrics
from src.grapher import Grapher
from src.pattern_miner import mine_patterns_from_directory
from src.pattern_store import PatternStore
from src.pattern_selector import train_pattern_selector
from src.adaptive_controller import AdaptiveSpecController
from src.draft_pipeline import (
    DraftRecipeConfig,
    build_draft_pattern_comparison,
    save_draft_eval_from_log,
    rebuild_draft_dataset_from_sample_traces,
    write_lolcats_train_script_for_run,
)
from src.wrappers import HOTPOTQA_SPLIT_FILE


AGENT_MODEL_NAMES = [
    "google/gemini-2.5-flash",
    "openai/gpt-4",
    "openai/gpt-5",
    "deepseek/deepseek-chat",
    "deepseek/deepseek-reasoner",
]

GUESS_MODEL_NAMES = [
    "openai/gpt-5-nano",
    "openai/gpt-4.1-nano",
    "openai/gpt-3.5-turbo",
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
    "deepseek/deepseek-chat",
]


EXPERIMENT_PRESETS = {
    "original": {
        "simulate": False,
        "usepatterns": False,
        "useselector": False,
        "patternselection": "greedy",
        "specmode": "promotion_hits",
    },
    "simulate": {
        "simulate": True,
        "usepatterns": False,
        "useselector": False,
        "patternselection": "greedy",
        "specmode": "promotion_hits",
    },
    "f_simulate": {
        "simulate": True,
        "usepatterns": True,
        "useselector": False,
        "patternselection": "sample",
        "specmode": "promotion_hits",
    },
    "learning_f_simulate": {
        "simulate": True,
        "usepatterns": True,
        "useselector": True,
        "patternselection": "sample",
        "specmode": "promotion_hits",
    },
    "full_f_simulate": {
        "simulate": True,
        "usepatterns": True,
        "useselector": False,
        "patternselection": "sample",
        "specmode": "full",
    },
    "staged_f_simulate": {
        "simulate": True,
        "usepatterns": True,
        "useselector": False,
        "patternselection": "sample",
        "specmode": "staged",
    },
    "staged_learning_f_simulate": {
        "simulate": True,
        "usepatterns": True,
        "useselector": True,
        "patternselection": "sample",
        "specmode": "staged",
    },
}


def compute_metrics(runner, save=False):
    all_avg_metrics = {}
    for agent in AGENT_MODEL_NAMES:
        all_avg_metrics[agent] = {}
        for guess_model in GUESS_MODEL_NAMES:
            runner.model_name = agent
            runner.guess_model_name = guess_model
            runner.recalc_base_traj_path()
            if not os.path.exists(runner.base_traj_path):
                print(f"Path {runner.base_traj_path} does not exist. Skipping...")
                continue
            avg_metrics_dict, n_samples = Metrics.get_action_specific_avg_metric(
                runner.base_traj_path, get_time=True
            )
            print(
                f"AVERAGE METRICS for agent {agent} using guess model {guess_model}:\n",
                json.dumps(avg_metrics_dict, indent=4),
                f"\nfor {n_samples} observations",
            )
            all_avg_metrics[agent][guess_model] = avg_metrics_dict
    metrics_df = Utils.convert_json_to_csv(all_avg_metrics)
    if save:
        Utils.save_json(
            all_avg_metrics,
            join("./run_metrics", f"all_avg_metrics_top{constants.guess_num_actions}.json"),
        )
        Utils.save_file(
            metrics_df.to_csv(index=False),
            join("./run_metrics", f"all_avg_metrics_top{constants.guess_num_actions}.csv"),
        )


def compute_cumulative_metrics(runner, save=False):
    all_avg_metrics = {}
    for agent in AGENT_MODEL_NAMES:
        all_avg_metrics[agent] = {}
        for guess_model in GUESS_MODEL_NAMES:
            runner.model_name = agent
            runner.guess_model_name = guess_model
            runner.recalc_base_traj_path()
            if not os.path.exists(runner.base_traj_path):
                print(f"Path {runner.base_traj_path} does not exist. Skipping...")
                continue
            avg_metrics_dict, n_samples = Metrics.cum_metrics(runner.base_traj_path)
            print(
                f"AVERAGE METRICS for agent {agent} using guess model {guess_model}:\n",
                json.dumps(avg_metrics_dict, indent=4),
                f"\nfor {n_samples} observations",
            )
            all_avg_metrics[agent][guess_model] = avg_metrics_dict
    if save:
        Utils.save_json(all_avg_metrics, join("./run_metrics", "list_metrics_top1_3.json"))


def generate_comparison_from_existing_metrics(run_metrics_dir="./run_metrics", save=True):
    comparison_rows = []
    detailed_metrics = {}
    pattern = re.compile(r"^agent_(.+)_top(\d+)$")

    for entry in os.listdir(run_metrics_dir):
        agent_dir = join(run_metrics_dir, entry)
        if not os.path.isdir(agent_dir):
            continue
        match = pattern.match(entry)
        if not match:
            continue

        agent_name = match.group(1)
        top_k = int(match.group(2))
        detailed_metrics.setdefault(agent_name, {})

        for subentry in os.listdir(agent_dir):
            if not subentry.startswith("trajs_"):
                continue
            traj_dir = join(agent_dir, subentry)
            if not os.path.isdir(traj_dir):
                continue

            guess_name = subentry[len("trajs_"):]
            metric_lists, n_samples = Metrics.cum_metrics(traj_dir)
            comparison_row = {
                "agent_model": agent_name,
                "guess_model": guess_name,
                "top_k": top_k,
                "n_samples": n_samples,
            }
            for key, values in metric_lists.items():
                comparison_row[key] = Utils.avg(values) if isinstance(values, list) else values

            comparison_rows.append(comparison_row)
            detailed_metrics[agent_name][guess_name] = metric_lists

    comparison_rows.sort(key=lambda row: (row["agent_model"], row["guess_model"], row["top_k"]))

    if save:
        Utils.save_json(comparison_rows, join(run_metrics_dir, "comparision_top1_top3.json"))
        Utils.save_json(detailed_metrics, join(run_metrics_dir, "list_metrics_top1_3.json"))

    return comparison_rows, detailed_metrics


def load_json_if_exists(path):
    if not os.path.exists(path):
        print(f"[SKIP] Missing metrics file: {path}")
        return None
    return Utils.read_json(path)


def sanitize_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def default_asset_paths(model_name, guess_model_name, hotpot_split, output_tag=""):
    model_suffix = sanitize_name(model_name.split("/")[-1])
    guess_suffix = sanitize_name(guess_model_name.split("/")[-1])
    tag_suffix = ""
    if output_tag:
        tag_suffix = "__" + sanitize_name(output_tag)
    return {
        "patterns": join("./run_metrics", f"paste_patterns__{hotpot_split}__{model_suffix}__{guess_suffix}{tag_suffix}.json"),
        "selector": join("./run_metrics", f"pattern_selector__{hotpot_split}__{model_suffix}__{guess_suffix}{tag_suffix}.json"),
        "comparison": join("./run_metrics", f"preset_comparison__{hotpot_split}__{model_suffix}__{guess_suffix}{tag_suffix}.json"),
    }


def build_index_partitions(total_count, sample_limit, seed, split_mode, train_ratio):
    idxs = list(range(total_count))
    random.Random(seed).shuffle(idxs)
    sampled = idxs[:min(sample_limit, total_count)]
    partitions = {
        "all": sampled,
        "train": sampled,
        "eval": sampled,
    }
    if split_mode == "none" or len(sampled) <= 1:
        return partitions

    train_count = int(round(len(sampled) * train_ratio))
    train_count = max(1, min(train_count, len(sampled) - 1))
    partitions["train"] = sampled[:train_count]
    partitions["eval"] = sampled[train_count:]
    return partitions


def resolve_partition_indices(partitions, split_role):
    if split_role not in partitions:
        raise ValueError(f"Unknown split role: {split_role}")
    return list(partitions[split_role])


def get_hotpot_split_size(split_name):
    data_path = join("./data", HOTPOTQA_SPLIT_FILE[split_name])
    return len(Utils.read_json(data_path))


def build_runner(
    args,
    usepatterns,
    selector_path,
    pattern_path,
    run_tag,
    selection_mode=None,
    specmode=None,
    normal_use_selector=None,
):
    return HotPotQARun(
        model_name=args.modelname,
        guess_model_name=args.guessmodelname,
        to_print_output=args.noprint,
        pattern_store_path=pattern_path,
        use_pattern_scheduler=usepatterns,
        pattern_selection_mode=selection_mode or args.patternselection,
        pattern_selection_temperature=args.patterntemperature,
        pattern_selector_path=selector_path,
        run_tag=run_tag,
        spec_execution_mode=specmode or args.specmode,
        spec_stage_max_exec=args.specstagemaxexec,
        spec_stage_min_score=args.specstageminscore,
        normal_policy_mode=args.normalpolicymode,
        normal_use_selector=(
            normal_use_selector
            if normal_use_selector is not None
            else args.normaluseselector
        ),
        normal_candidate_set_size=args.normalcandidates,
        normal_llm_candidate_prior=args.normalllmcandidateprior,
        structured_observation_mode=args.structuredobservationmode,
        hotpot_split=args.hotpotsplit,
        output_tag=args.outputtag,
        draft_trace_enabled=args.collectdraftdata or args.draftworkflow,
    )


def build_draft_recipe_for_runner(runner, args):
    if not (args.collectdraftdata or args.draftworkflow):
        return None
    if not args.draftvllmrepo or not args.draftbasemodel:
        print(
            "[DRAFT] Skipping train script generation because --draftvllmrepo or "
            "--draftbasemodel is empty."
        )
        return None
    recipe = DraftRecipeConfig(
        base_model=args.draftbasemodel,
        vllm_repo=args.draftvllmrepo,
        dataset_dir=args.draftdatasetdir,
        output_dir=args.drafttrainoutputdir,
        trust_remote_code=args.drafttrustremotecode,
        force_export=True,
    )
    script_path = write_lolcats_train_script_for_run(
        run_root=runner.base_traj_path,
        train_dataset_path=join(runner.base_traj_path, "draft_sft.jsonl"),
        recipe_config=recipe,
    )
    print(f"[DRAFT] Wrote lolcats/vLLM training script to {script_path}")
    return script_path


def apply_draft_workflow_defaults(args):
    args.normaluseselector = False
    args.usepatterns = False
    args.specmode = "promotion_hits"
    args.normalpolicymode = "single"
    args.collectdraftdata = True
    return args


def run_adaptive_autotune(args):
    path = args.autotunepath
    if not path:
        asset_paths = default_asset_paths(
            args.modelname,
            args.guessmodelname,
            args.hotpotsplit,
            args.outputtag,
        )
        path = asset_paths["comparison"]
    data = Utils.read_json(path)
    controller = AdaptiveSpecController()
    if "learning_f_simulate" in data:
        target_summary = data.get("learning_f_simulate") or {}
    else:
        target_summary = data
    recommendation = controller.recommend(target_summary)
    output_path = args.autotuneoutput or path.replace(".json", "__adaptive_recommendation.json")
    Utils.save_json(recommendation, output_path, delete_prev_file=True)
    print(f"[ADAPT] Saved recommendation to {output_path}")
    print(json.dumps(recommendation, indent=4))
    return recommendation


def run_single_preset(
    args,
    preset_name,
    pattern_path,
    selector_path,
    sample_indices=None,
    split_label="all",
    run_tag_suffix=None,
):
    preset = EXPERIMENT_PRESETS[preset_name]
    active_selector_path = selector_path if preset["useselector"] else None
    run_tag = preset_name if not run_tag_suffix else f"{preset_name}__{run_tag_suffix}"
    runner = build_runner(
        args,
        usepatterns=preset["usepatterns"],
        selector_path=active_selector_path,
        pattern_path=pattern_path,
        run_tag=run_tag,
        selection_mode=preset["patternselection"],
        specmode=preset["specmode"],
        normal_use_selector=preset["useselector"] or args.normaluseselector,
    )
    summary = runner.run(
        webthink_simulate=preset["simulate"],
        skip_done=not args.noskipdone,
        indices=sample_indices,
        split_label=split_label,
    )
    avg_metrics, n_samples = Metrics.get_action_specific_avg_metric(
        runner.base_traj_path,
        get_time=True,
    )
    summary["avg_metrics"] = avg_metrics
    summary["metrics_samples"] = n_samples
    Utils.save_json(summary, join(runner.base_traj_path, "run_summary.json"), delete_prev_file=True)
    return runner, summary


def run_preset_comparison(args):
    asset_paths = default_asset_paths(
        args.modelname,
        args.guessmodelname,
        args.hotpotsplit,
        args.outputtag,
    )
    pattern_path = asset_paths["patterns"]
    selector_path = asset_paths["selector"]
    comparison_path = asset_paths["comparison"]
    partitions = build_index_partitions(
        total_count=get_hotpot_split_size(args.hotpotsplit),
        sample_limit=constants.n_samples_to_run,
        seed=args.indexsplitseed,
        split_mode=args.indexsplitmode,
        train_ratio=args.indexsplittrainratio,
    )
    train_indices = resolve_partition_indices(partitions, "train")
    eval_indices = resolve_partition_indices(partitions, "eval")

    comparison = {}
    comparison["split"] = {
        "hotpot_split": args.hotpotsplit,
        "output_tag": args.outputtag,
        "index_split_mode": args.indexsplitmode,
        "index_split_seed": args.indexsplitseed,
        "index_split_train_ratio": args.indexsplittrainratio,
        "train_indices": train_indices,
        "eval_indices": eval_indices,
    }

    train_runner, train_summary = run_single_preset(
        args,
        "original",
        pattern_path,
        None,
        sample_indices=train_indices,
        split_label="train",
        run_tag_suffix="train",
    )
    comparison["artifacts"] = {
        "train_run_tag": train_runner.run_tag,
        "train_summary": train_summary,
    }

    pattern_store = mine_patterns_from_directory(
        train_runner.base_traj_path,
        max_context=constants.pattern_max_context,
        min_support=constants.pattern_min_support,
        min_confidence=constants.pattern_min_confidence,
    )
    pattern_store.save(pattern_path)
    comparison["artifacts"].update({
        "pattern_path": pattern_path,
        "selector_path": selector_path,
        "comparison_path": comparison_path,
        "num_rules": len(pattern_store),
    })

    selector_model, selector_stats = train_pattern_selector(
        train_runner.base_traj_path,
        pattern_store,
        epochs=args.selectorepochs,
        learning_rate=args.selectorlr,
        algorithm=args.selectoralgo,
        clip_epsilon=args.selectorclip,
    )
    selector_model.save(selector_path)
    comparison["artifacts"]["selector_stats"] = selector_stats

    for preset_name in ["original", "simulate", "f_simulate", "learning_f_simulate"]:
        _, summary = run_single_preset(
            args,
            preset_name,
            pattern_path,
            selector_path,
            sample_indices=eval_indices,
            split_label="eval",
            run_tag_suffix="eval",
        )
        comparison[preset_name] = summary

    Utils.save_json(comparison, comparison_path, delete_prev_file=True)
    print(f"[COMPARE] Saved preset comparison to {comparison_path}")
    return comparison


def main():
    parser = argparse.ArgumentParser(description="HotPotQA Speculative Actions Runner")
    parser.add_argument("--getmetric", action="store_true", help="Compute and print average metrics")
    parser.add_argument("--getmetric2", action="store_true", help="Compute and print cumulative metrics")
    parser.add_argument("--savemetrics", action="store_true", help="Save computed metrics to disk")
    parser.add_argument("--graph", action="store_true", help="Plot agent time comparison graphs")
    parser.add_argument("--graph2", action="store_true", help="Plot top-1 vs top-3 comparison graphs")
    parser.add_argument("--graph3", action="store_true", help="Plot detailed metric comparison graphs")
    parser.add_argument("--comparepresets", action="store_true", help="Run original / simulate / f+simulate / learning f+simulate as a bundled comparison")
    parser.add_argument("--draftworkflow", action="store_true", help="Run a normal-only teacher workflow and collect prompt/response pairs for draft-model training")
    parser.add_argument("--collectdraftdata", action="store_true", help="Collect normal-branch prompt/response traces and export a draft SFT dataset during the run")
    parser.add_argument("--builddraftassets", action="store_true", help="Rebuild draft trace aggregates and dataset files from per-sample draft_trace.json files in the selected run directory")
    parser.add_argument("--savedrafteval", action="store_true", help="Parse a speculative decoding log and save a structured draft eval JSON under the selected run directory")
    parser.add_argument("--builddraftcomparison", action="store_true", help="Build a persistent comparison JSON that summarizes draft-model artifacts/eval alongside pattern selector comparison data")
    parser.add_argument("--autotune", action="store_true", help="Read a run summary or preset comparison and emit an adaptive config recommendation")
    parser.add_argument("--autotunepath", default="", help="Path to run_summary.json or preset_comparison JSON for --autotune")
    parser.add_argument("--autotuneoutput", default="", help="Output path for --autotune recommendation JSON")
    parser.add_argument("--noprint", action="store_false", help="Suppress command line output")
    parser.add_argument("--norun", action="store_false", help="Skip running the experiment")
    parser.add_argument("--noskipdone", action="store_true", help="Re-run samples even if log.txt already exists")
    parser.add_argument("--modelname", default=constants.openrouter_model_name, help="Agent model name")
    parser.add_argument("--guessmodelname", default=constants.openrouter_guess_model_name, help="Guess model name")
    parser.add_argument("--hotpotsplit", choices=["train", "dev", "test"], default=constants.hotpot_split, help="Which HotPotQA source split to run on")
    parser.add_argument("--outputtag", default=constants.output_tag, help="Optional suffix added to artifact JSON names and run directories to avoid overwriting prior runs")
    parser.add_argument("--cleanuptrajs", action="store_true", help="Clean up incomplete trajectories")
    parser.add_argument("--minepatterns", action="store_true", help="Mine PASTE-lite patterns from completed trajectories")
    parser.add_argument("--usepatterns", action="store_true", help="Enable PASTE-lite pattern scheduler during simulation")
    parser.add_argument("--patternspath", default=constants.pattern_store_path, help="Path to the mined pattern store JSON")
    parser.add_argument("--selectorpath", default=constants.pattern_selector_path, help="Path to the trained pattern selector JSON")
    parser.add_argument(
        "--normalpolicymode",
        choices=["single", "two_stage"],
        default=constants.normal_policy_mode,
        help="Normal branch policy mode: single=direct action generation, two_stage=first choose action type then generate typed action",
    )
    parser.add_argument("--normaluseselector", action="store_true", help="Let the normal branch build a candidate set and pick the authoritative action via selector/score")
    parser.add_argument("--normalcandidates", type=int, default=constants.normal_candidate_set_size, help="Number of LLM normal-branch candidates to generate before selector chooses")
    parser.add_argument("--normalllmcandidateprior", type=float, default=constants.normal_llm_candidate_prior, help="Weight for LLM candidate rank confidence in normal-branch selector scoring")
    parser.add_argument("--indexsplitmode", choices=["none", "holdout"], default=constants.index_split_mode, help="Whether to split sampled indices into disjoint train/eval subsets")
    parser.add_argument("--indexsplitrole", choices=["all", "train", "eval"], default=constants.index_split_role, help="Which sampled index partition this run should execute")
    parser.add_argument("--indexsplittrainratio", type=float, default=constants.index_split_train_ratio, help="Train fraction when index split mode is holdout")
    parser.add_argument("--indexsplitseed", type=int, default=constants.index_split_seed, help="Random seed used to build train/eval index partitions")
    parser.add_argument(
        "--structuredobservationmode",
        choices=["off", "inline_json", "json_only"],
        default=constants.structured_observation_mode,
        help="Observation prompt mode: off=legacy text only, inline_json=text plus structured JSON, json_only=fully structured JSON payload with legacy text preserved inside",
    )
    parser.add_argument(
        "--specmode",
        choices=["promotion_hits", "legacy", "full", "staged"],
        default=constants.spec_execution_mode,
        help="Speculative execution mode: promotion_hits=parallel speculate and execute candidates for real cache promotion, legacy=fake simulate only, full=execute all candidates, staged=execute selected candidates",
    )
    parser.add_argument("--specstagemaxexec", type=int, default=constants.spec_stage_max_exec, help="Max number of candidates to actually execute in staged mode")
    parser.add_argument("--specstageminscore", type=float, default=constants.spec_stage_min_score, help="Min candidate score required for staged execution")
    parser.add_argument(
        "--patternselection",
        choices=["greedy", "sample"],
        default=constants.pattern_selection_mode,
        help="How to choose among matched pattern rules",
    )
    parser.add_argument(
        "--patterntemperature",
        type=float,
        default=constants.pattern_selection_temperature,
        help="Sampling temperature for probabilistic pattern selection",
    )
    parser.add_argument("--trainselector", action="store_true", help="Train a lightweight selector over matched pattern rules")
    parser.add_argument(
        "--selectoralgo",
        choices=["supervised", "ppo", "gppo"],
        default=constants.pattern_selector_algorithm,
        help="Training algorithm for the pattern selector",
    )
    parser.add_argument("--selectorepochs", type=int, default=constants.pattern_selector_epochs, help="Number of selector training epochs")
    parser.add_argument("--selectorlr", type=float, default=constants.pattern_selector_learning_rate, help="Learning rate for selector training")
    parser.add_argument("--selectorclip", type=float, default=constants.pattern_selector_clip_epsilon, help="PPO/GPPO clip epsilon for selector training")
    parser.add_argument("--draftbasemodel", default=constants.draft_base_model, help="Base/target model path or HF name used when training the draft model")
    parser.add_argument("--draftvllmrepo", default=constants.draft_vllm_repo, help="Path to the lolcats vLLM repo that contains train.sh")
    parser.add_argument("--draftdatasetdir", default=constants.draft_dataset_dir, help="Output directory passed to lolcats/vLLM dataset export")
    parser.add_argument("--drafttrainoutputdir", default=constants.draft_train_output_dir, help="Output directory passed to lolcats/vLLM draft training")
    parser.add_argument("--drafttrustremotecode", action="store_true", default=constants.draft_trust_remote_code, help="Pass --trust-remote-code through to the generated lolcats/vLLM training script")
    parser.add_argument("--draftlogpath", default="", help="Path to a saved vLLM speculative decoding log file for --savedrafteval")
    parser.add_argument("--draftevaltag", default="", help="Optional suffix tag for saved draft eval JSON files")
    parser.add_argument("--draftevalpath", default="", help="Explicit path to an existing saved draft eval JSON for --builddraftcomparison")
    parser.add_argument("--patterncomparisonpath", default="", help="Path to an existing preset_comparison JSON to include in --builddraftcomparison")
    args = parser.parse_args()

    if args.draftworkflow:
        args = apply_draft_workflow_defaults(args)

    if args.comparepresets:
        run_preset_comparison(args)
        return

    if args.autotune:
        run_adaptive_autotune(args)
        return

    runner = HotPotQARun(
        model_name=args.modelname,
        guess_model_name=args.guessmodelname,
        to_print_output=args.noprint,
        pattern_store_path=args.patternspath,
        use_pattern_scheduler=args.usepatterns,
        pattern_selection_mode=args.patternselection,
        pattern_selection_temperature=args.patterntemperature,
        pattern_selector_path=args.selectorpath,
        spec_execution_mode=args.specmode,
        spec_stage_max_exec=args.specstagemaxexec,
        spec_stage_min_score=args.specstageminscore,
        normal_policy_mode=args.normalpolicymode,
        normal_use_selector=args.normaluseselector,
        normal_candidate_set_size=args.normalcandidates,
        normal_llm_candidate_prior=args.normalllmcandidateprior,
        structured_observation_mode=args.structuredobservationmode,
        hotpot_split=args.hotpotsplit,
        output_tag=args.outputtag,
        draft_trace_enabled=args.collectdraftdata or args.draftworkflow,
    )
    partitions = build_index_partitions(
        total_count=runner._dataset_size(),
        sample_limit=constants.n_samples_to_run,
        seed=args.indexsplitseed,
        split_mode=args.indexsplitmode,
        train_ratio=args.indexsplittrainratio,
    )
    selected_indices = resolve_partition_indices(partitions, args.indexsplitrole)

    if args.builddraftassets:
        manifest = rebuild_draft_dataset_from_sample_traces(runner.base_traj_path)
        print(f"[DRAFT] Rebuilt dataset manifest at {join(runner.base_traj_path, 'draft_manifest.json')}")
        if args.draftvllmrepo and args.draftbasemodel:
            recipe = DraftRecipeConfig(
                base_model=args.draftbasemodel,
                vllm_repo=args.draftvllmrepo,
                dataset_dir=args.draftdatasetdir,
                output_dir=args.drafttrainoutputdir,
                trust_remote_code=args.drafttrustremotecode,
                force_export=True,
            )
            script_path = write_lolcats_train_script_for_run(
                run_root=runner.base_traj_path,
                train_dataset_path=join(runner.base_traj_path, "draft_sft.jsonl"),
                recipe_config=recipe,
            )
            print(f"[DRAFT] Wrote lolcats/vLLM training script to {script_path}")
        else:
            print("[DRAFT] Rebuild complete. Provide --draftvllmrepo and --draftbasemodel to also emit a training script.")
        print(f"[DRAFT] Summary: {json.dumps(manifest, indent=4)}")
        return

    if args.savedrafteval:
        if not args.draftlogpath:
            raise ValueError("--savedrafteval requires --draftlogpath")
        eval_path, draft_eval = save_draft_eval_from_log(
            runner.base_traj_path,
            args.draftlogpath,
            tag=args.draftevaltag or None,
        )
        print(f"[DRAFT] Saved draft eval JSON to {eval_path}")
        print(f"[DRAFT] Eval summary: {json.dumps(draft_eval, indent=4)}")
        return

    if args.builddraftcomparison:
        draft_eval_path = args.draftevalpath or ""
        if not draft_eval_path and args.draftevaltag:
            draft_eval_path = join(
                runner.base_traj_path,
                f"draft_eval__{args.draftevaltag}.json",
            )
        pattern_comparison_path = args.patterncomparisonpath or default_asset_paths(
            args.modelname,
            args.guessmodelname,
            args.hotpotsplit,
            args.outputtag,
        )["comparison"]
        report_path, report = build_draft_pattern_comparison(
            runner.base_traj_path,
            pattern_comparison_path=pattern_comparison_path,
            draft_eval_path=draft_eval_path or None,
        )
        print(f"[DRAFT] Saved draft-vs-pattern comparison to {report_path}")
        print(f"[DRAFT] Comparison summary: {json.dumps(report['comparison'], indent=4)}")
        return

    if args.cleanuptrajs:
        Utils.cleanup_trajs(runner.base_traj_path)

    if args.norun:
        runner.run(
            webthink_simulate=False if args.draftworkflow else True,
            skip_done=not args.noskipdone,
            indices=selected_indices,
            split_label=args.indexsplitrole,
        )
        Utils.cleanup_trajs(runner.base_traj_path)
        build_draft_recipe_for_runner(runner, args)

    if args.getmetric:
        compute_metrics(runner, save=args.savemetrics)

    if args.getmetric2:
        compute_cumulative_metrics(runner, save=args.savemetrics)

    if args.minepatterns:
        pattern_store = mine_patterns_from_directory(
            runner.base_traj_path,
            max_context=constants.pattern_max_context,
            min_support=constants.pattern_min_support,
            min_confidence=constants.pattern_min_confidence,
        )
        pattern_store.save(args.patternspath)
        print(f"[PATTERN] Saved {len(pattern_store)} rules to {args.patternspath}")

    if args.trainselector:
        if not os.path.exists(args.patternspath):
            raise FileNotFoundError(f"Pattern store not found: {args.patternspath}")
        pattern_store = PatternStore.load(args.patternspath)
        selector_model, selector_stats = train_pattern_selector(
            runner.base_traj_path,
            pattern_store,
            epochs=args.selectorepochs,
            learning_rate=args.selectorlr,
            algorithm=args.selectoralgo,
            clip_epsilon=args.selectorclip,
        )
        selector_model.save(args.selectorpath)
        print(f"[SELECTOR] Saved selector to {args.selectorpath}")
        print(f"[SELECTOR] Stats: {json.dumps(selector_stats, indent=4)}")

    if args.graph:
        metrics_path = join("./run_metrics", f"all_avg_metrics_top{constants.guess_num_actions}.json")
        data = load_json_if_exists(metrics_path)
        if data is not None:
            for agent in data.keys():
                Grapher.graph_agent_times(data, agent=agent)

    if args.graph2:
        comparison_path = join("./run_metrics", "comparision_top1_top3.json")
        data = load_json_if_exists(comparison_path)
        if data is None:
            data, _ = generate_comparison_from_existing_metrics("./run_metrics", save=True)
            if data:
                print(f"[INFO] Rebuilt comparison data at {comparison_path}")
        if data is not None:
            Grapher.graph_metric_comparison(data)

    if args.graph3:
        metrics_path = join("./run_metrics", "list_metrics_top1_3.json")
        data = load_json_if_exists(metrics_path)
        if data is None:
            _, data = generate_comparison_from_existing_metrics("./run_metrics", save=True)
            if data:
                print(f"[INFO] Rebuilt detailed comparison data at {metrics_path}")
        if data is not None:
            Grapher.graph_metric3(data)


if __name__ == "__main__":
    main()
