import json
import os
import re
import shlex
from collections import Counter
from dataclasses import dataclass
from os.path import join

from .utils import Utils


def _json_line(record):
    return json.dumps(record, ensure_ascii=False)


def _shell_quote(value):
    return shlex.quote(str(value))


def _resolve_path(path_value):
    if not path_value:
        return path_value
    return os.path.abspath(os.path.expanduser(str(path_value)))


@dataclass
class DraftRecipeConfig:
    base_model: str
    vllm_repo: str
    dataset_dir: str
    output_dir: str
    trust_remote_code: bool = False
    force_export: bool = True


class DraftTraceCollector:
    """Collect normal-branch prompt/response pairs for draft-model training."""

    FULL_TRACE_FILENAME = "draft_calls_full.jsonl"
    TRAIN_DATASET_FILENAME = "draft_sft.jsonl"
    ACTION_DATASET_FILENAME = "draft_action_sft.jsonl"
    TOOLCALL_DATASET_FILENAME = "draft_toolcall_sft.jsonl"
    MANIFEST_FILENAME = "draft_manifest.json"
    SAMPLE_TRACE_FILENAME = "draft_trace.json"
    TRAIN_SCRIPT_FILENAME = "train_lolcats_eagle.sh"
    RECIPE_FILENAME = "draft_recipe.json"
    EVAL_FILENAME_TEMPLATE = "draft_eval{suffix}.json"
    COMPARISON_FILENAME = "draft_pattern_comparison.json"

    def __init__(self, run_root, model_name, workflow_name="normal_only"):
        self.run_root = run_root
        self.model_name = model_name
        self.workflow_name = workflow_name
        self.full_trace_path = join(run_root, self.FULL_TRACE_FILENAME)
        self.train_dataset_path = join(run_root, self.TRAIN_DATASET_FILENAME)
        self.action_dataset_path = join(run_root, self.ACTION_DATASET_FILENAME)
        self.toolcall_dataset_path = join(run_root, self.TOOLCALL_DATASET_FILENAME)
        self.manifest_path = join(run_root, self.MANIFEST_FILENAME)
        self.train_script_path = join(run_root, self.TRAIN_SCRIPT_FILENAME)
        self.recipe_path = join(run_root, self.RECIPE_FILENAME)
        self.current_sample = None
        self.total_calls = 0
        self.dataset_examples = 0
        self.action_dataset_examples = 0
        self.toolcall_dataset_examples = 0
        self.successful_examples = 0
        self.prompt_kind_counts = Counter()
        self.response_length_chars = []
        self.prompt_length_chars = []
        self.dataset_sample_indices = set()
        self.action_sample_indices = set()
        self.toolcall_sample_indices = set()

        Utils.delete_file(self.full_trace_path)
        Utils.delete_file(self.train_dataset_path)
        Utils.delete_file(self.action_dataset_path)
        Utils.delete_file(self.toolcall_dataset_path)
        Utils.delete_file(self.manifest_path)
        Utils.delete_file(self.train_script_path)
        Utils.delete_file(self.recipe_path)

    @staticmethod
    def _extract_action_line(response_text):
        if not response_text:
            return None
        match = re.search(r"Action:\s*([^\n\r]+)", response_text)
        if match:
            return match.group(1).strip()
        match = re.search(r"\b(Search|Lookup|Finish)\[[^\n\r\]]*\]", response_text)
        if match:
            return match.group(0).strip()
        return None

    @staticmethod
    def _looks_like_action_call(prompt_kind, response_text):
        if prompt_kind and "action" in str(prompt_kind).lower():
            return True
        return DraftTraceCollector._extract_action_line(response_text) is not None

    def start_sample(self, sample_idx, question, sample_dir):
        self.current_sample = {
            "sample_idx": int(sample_idx) if sample_idx is not None else None,
            "question": question,
            "sample_dir": sample_dir,
            "calls": [],
        }

    def record_call(
        self,
        *,
        prompt_kind,
        prompt_text,
        response_text,
        success,
        step_index=None,
        include_in_dataset=True,
        metadata=None,
    ):
        if self.current_sample is None:
            return

        record = {
            "sample_idx": self.current_sample["sample_idx"],
            "question": self.current_sample["question"],
            "prompt_kind": prompt_kind,
            "step_index": step_index,
            "prompt": prompt_text,
            "response": response_text,
            "success": bool(success),
            "include_in_dataset": bool(include_in_dataset and success),
            "model_name": self.model_name,
            "workflow_name": self.workflow_name,
            "metadata": metadata or {},
        }
        self.current_sample["calls"].append(record)
        Utils.append_file(_json_line(record), self.full_trace_path)
        self.total_calls += 1
        self.prompt_kind_counts[str(prompt_kind)] += 1
        self.prompt_length_chars.append(len(prompt_text or ""))
        self.response_length_chars.append(len(response_text or ""))
        if success:
            self.successful_examples += 1

        if record["include_in_dataset"]:
            dataset_record = {
                "text": f"{prompt_text}{response_text}",
                "prompt": prompt_text,
                "response": response_text,
                "sample_idx": record["sample_idx"],
                "question": record["question"],
                "step_index": step_index,
                "prompt_kind": prompt_kind,
                "model_name": self.model_name,
                "workflow_name": self.workflow_name,
                "metadata": record["metadata"],
            }
            Utils.append_file(_json_line(dataset_record), self.train_dataset_path)
            self.dataset_examples += 1
            if record["sample_idx"] is not None:
                self.dataset_sample_indices.add(record["sample_idx"])

            action_line = self._extract_action_line(response_text)
            if self._looks_like_action_call(prompt_kind, response_text):
                action_record = dict(dataset_record)
                action_record["action_text"] = action_line
                Utils.append_file(_json_line(action_record), self.action_dataset_path)
                self.action_dataset_examples += 1
                if record["sample_idx"] is not None:
                    self.action_sample_indices.add(record["sample_idx"])

            if action_line is not None:
                toolcall_record = dict(dataset_record)
                toolcall_record["response"] = action_line
                toolcall_record["text"] = f"{prompt_text}{action_line}"
                toolcall_record["action_text"] = action_line
                Utils.append_file(_json_line(toolcall_record), self.toolcall_dataset_path)
                self.toolcall_dataset_examples += 1
                if record["sample_idx"] is not None:
                    self.toolcall_sample_indices.add(record["sample_idx"])

    def finish_sample(self, result_info=None):
        if self.current_sample is None:
            return
        sample_trace = {
            "sample_idx": self.current_sample["sample_idx"],
            "question": self.current_sample["question"],
            "calls": self.current_sample["calls"],
            "result_info": result_info or {},
        }
        Utils.save_json(
            sample_trace,
            join(self.current_sample["sample_dir"], self.SAMPLE_TRACE_FILENAME),
            delete_prev_file=True,
        )
        self.current_sample = None

    def build_manifest(self, run_summary=None):
        manifest = {
            "workflow_name": self.workflow_name,
            "model_name": self.model_name,
            "run_root": self.run_root,
            "full_trace_path": self.full_trace_path,
            "train_dataset_path": self.train_dataset_path,
            "action_dataset_path": self.action_dataset_path,
            "toolcall_dataset_path": self.toolcall_dataset_path,
            "total_calls": self.total_calls,
            "successful_calls": self.successful_examples,
            "dataset_examples": self.dataset_examples,
            "action_dataset_examples": self.action_dataset_examples,
            "toolcall_dataset_examples": self.toolcall_dataset_examples,
            "unique_dataset_samples": len(self.dataset_sample_indices),
            "unique_action_samples": len(self.action_sample_indices),
            "unique_toolcall_samples": len(self.toolcall_sample_indices),
            "prompt_kind_counts": dict(self.prompt_kind_counts),
            "avg_prompt_chars": Utils.avg(self.prompt_length_chars),
            "avg_response_chars": Utils.avg(self.response_length_chars),
            "run_summary": run_summary or {},
        }
        Utils.save_json(manifest, self.manifest_path, delete_prev_file=True)
        return manifest

    def write_lolcats_train_script(self, recipe_config):
        script = build_lolcats_train_script(
            train_dataset_path=self.train_dataset_path,
            recipe_config=recipe_config,
        )
        Utils.save_file(script, self.train_script_path, delete_prev_file=True)
        Utils.save_json(
            {
                "base_model": _resolve_path(recipe_config.base_model),
                "vllm_repo": _resolve_path(recipe_config.vllm_repo),
                "dataset_dir": _resolve_path(recipe_config.dataset_dir),
                "output_dir": _resolve_path(recipe_config.output_dir),
                "trust_remote_code": bool(recipe_config.trust_remote_code),
                "force_export": bool(recipe_config.force_export),
                "train_dataset_path": _resolve_path(self.train_dataset_path),
                "action_dataset_path": _resolve_path(self.action_dataset_path),
                "toolcall_dataset_path": _resolve_path(self.toolcall_dataset_path),
                "train_script_path": _resolve_path(self.train_script_path),
            },
            self.recipe_path,
            delete_prev_file=True,
        )
        return self.train_script_path


def build_lolcats_train_script(train_dataset_path, recipe_config):
    train_dataset_path = _resolve_path(train_dataset_path)
    base_model = _resolve_path(recipe_config.base_model)
    vllm_repo = _resolve_path(recipe_config.vllm_repo)
    dataset_dir = _resolve_path(recipe_config.dataset_dir)
    output_dir = _resolve_path(recipe_config.output_dir)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f'INPUT_JSONL={_shell_quote(train_dataset_path)}',
        f'BASE_MODEL={_shell_quote(base_model)}',
        f'DATASET_DIR={_shell_quote(dataset_dir)}',
        f'OUTPUT_DIR={_shell_quote(output_dir)}',
        "",
        'if [[ ! -f "${INPUT_JSONL}" ]]; then',
        '  echo "Missing draft dataset: ${INPUT_JSONL}" >&2',
        "  exit 1",
        "fi",
        "",
        'if [[ ! -d "' + vllm_repo.replace('"', '\\"') + '" ]]; then',
        '  echo "Missing vLLM repo: ' + vllm_repo.replace('"', '\\"') + '" >&2',
        "  exit 1",
        "fi",
        "",
        f'cd {_shell_quote(vllm_repo)}',
        'export INPUT_JSONL BASE_MODEL DATASET_DIR OUTPUT_DIR',
        "",
    ]
    cmd = ["bash", "train.sh"]
    if recipe_config.trust_remote_code:
        cmd.append("--trust-remote-code")
    if recipe_config.force_export:
        cmd.append("--force-export")
    lines.append(" ".join(_shell_quote(part) for part in cmd) + ' "$@"')
    return "\n".join(lines) + "\n"


def write_lolcats_train_script_for_run(run_root, train_dataset_path, recipe_config):
    script_path = join(run_root, DraftTraceCollector.TRAIN_SCRIPT_FILENAME)
    script = build_lolcats_train_script(
        train_dataset_path=train_dataset_path,
        recipe_config=recipe_config,
    )
    Utils.save_file(script, script_path, delete_prev_file=True)
    recipe_path = join(run_root, DraftTraceCollector.RECIPE_FILENAME)
    Utils.save_json(
        {
            "base_model": _resolve_path(recipe_config.base_model),
            "vllm_repo": _resolve_path(recipe_config.vllm_repo),
            "dataset_dir": _resolve_path(recipe_config.dataset_dir),
            "output_dir": _resolve_path(recipe_config.output_dir),
            "trust_remote_code": bool(recipe_config.trust_remote_code),
            "force_export": bool(recipe_config.force_export),
            "train_dataset_path": _resolve_path(train_dataset_path),
            "train_script_path": _resolve_path(script_path),
        },
        recipe_path,
        delete_prev_file=True,
    )
    return script_path


def rebuild_draft_dataset_from_sample_traces(run_root):
    run_summary_path = join(run_root, "run_summary.json")
    model_name = "rebuild"
    workflow_name = "rebuild"
    if os.path.exists(run_summary_path):
        run_summary = Utils.read_json(run_summary_path)
        model_name = run_summary.get("model_name", model_name)
        workflow_name = run_summary.get("run_tag") or workflow_name
    collector = DraftTraceCollector(run_root=run_root, model_name=model_name, workflow_name=workflow_name)
    sample_dirs = []
    if not os.path.isdir(run_root):
        raise FileNotFoundError(f"Run root does not exist: {run_root}")
    for entry in os.listdir(run_root):
        sample_dir = join(run_root, entry)
        if not os.path.isdir(sample_dir):
            continue
        trace_path = join(sample_dir, DraftTraceCollector.SAMPLE_TRACE_FILENAME)
        if os.path.exists(trace_path):
            sample_dirs.append(sample_dir)

    for sample_dir in sorted(sample_dirs, key=lambda item: os.path.basename(item)):
        sample_trace = Utils.read_json(join(sample_dir, DraftTraceCollector.SAMPLE_TRACE_FILENAME))
        collector.start_sample(
            sample_trace.get("sample_idx"),
            sample_trace.get("question", ""),
            sample_dir,
        )
        for call in sample_trace.get("calls", []):
            collector.record_call(
                prompt_kind=call.get("prompt_kind", "unknown"),
                prompt_text=call.get("prompt", ""),
                response_text=call.get("response", ""),
                success=call.get("success", False),
                step_index=call.get("step_index"),
                include_in_dataset=call.get("include_in_dataset", False),
                metadata=call.get("metadata", {}),
            )
        collector.finish_sample(sample_trace.get("result_info", {}))
    return collector.build_manifest()


def parse_spec_decode_log(log_path):
    text = Utils.read_file(log_path)
    result = {
        "log_path": os.path.abspath(log_path),
        "method": None,
        "target_model": None,
        "draft_model": None,
        "num_speculative_tokens": None,
        "total_num_output_tokens": None,
        "num_drafts": None,
        "num_draft_tokens": None,
        "num_accepted_tokens": None,
        "mean_acceptance_length": None,
        "acceptance_by_position": {},
        "accepted_prefix_examples": [],
        "estimated_input_toks_per_s": None,
        "estimated_output_toks_per_s": None,
    }

    config_match = re.search(
        r"speculative_config=SpeculativeConfig\(method='([^']+)', model='([^']+)', num_spec_tokens=(\d+)\)",
        text,
    )
    if config_match:
        result["method"] = config_match.group(1)
        result["draft_model"] = config_match.group(2)
        result["num_speculative_tokens"] = int(config_match.group(3))

    target_match = re.search(r"config: model='([^']+)'", text)
    if target_match:
        result["target_model"] = target_match.group(1)

    command_match = re.search(
        r"--method\s+([^\s]+).*?(?:--draft-model|--eagle-dir)\s+([^\s]+)",
        text,
        re.DOTALL,
    )
    if command_match and result["method"] is None:
        result["method"] = command_match.group(1)
        result["draft_model"] = command_match.group(2)

    for field in [
        "total_num_output_tokens",
        "num_drafts",
        "num_draft_tokens",
        "num_accepted_tokens",
    ]:
        match = re.search(rf"{field}:\s+([0-9]+)", text)
        if match:
            result[field] = int(match.group(1))

    match = re.search(r"mean acceptance length:\s+([0-9.]+)", text)
    if match:
        result["mean_acceptance_length"] = float(match.group(1))

    for pos, value in re.findall(r"acceptance at token\s+([0-9]+):\s+([0-9.]+)", text):
        result["acceptance_by_position"][f"token_{pos}"] = float(value)

    for accepted, mismatch, draft, sampled in re.findall(
        r"spec_debug(?:_gpu)?\s+req=\d+\s+accepted_prefix=([0-9]+)\s+mismatch_pos=([\-0-9]+)\s+draft=\[([^\]]*)\]\s+(?:verifier_top1=\[[^\]]*\]\s+)?sampled=\[([^\]]*)\]",
        text,
    ):
        result["accepted_prefix_examples"].append(
            {
                "accepted_prefix": int(accepted),
                "mismatch_pos": int(mismatch),
                "draft": [token.strip() for token in draft.split(",") if token.strip()],
                "sampled": [token.strip() for token in sampled.split(",") if token.strip()],
            }
        )

    speed_matches = re.findall(
        r"est\. speed input:\s*([0-9.]+)\s*toks/s,\s*output:\s*([0-9.]+)\s*toks/s",
        text,
    )
    if speed_matches:
        last_input, last_output = speed_matches[-1]
        result["estimated_input_toks_per_s"] = float(last_input)
        result["estimated_output_toks_per_s"] = float(last_output)

    return result


def save_draft_eval_from_log(run_root, log_path, tag=None):
    collector = DraftTraceCollector(run_root=run_root, model_name="eval", workflow_name="eval")
    suffix = f"__{tag}" if tag else ""
    out_path = join(run_root, DraftTraceCollector.EVAL_FILENAME_TEMPLATE.format(suffix=suffix))
    result = parse_spec_decode_log(log_path)
    Utils.save_json(result, out_path, delete_prev_file=True)
    return out_path, result


def build_draft_pattern_comparison(
    run_root,
    pattern_comparison_path=None,
    draft_eval_path=None,
    output_path=None,
):
    manifest_path = join(run_root, DraftTraceCollector.MANIFEST_FILENAME)
    recipe_path = join(run_root, DraftTraceCollector.RECIPE_FILENAME)
    manifest = Utils.read_json(manifest_path) if os.path.exists(manifest_path) else {}
    recipe = Utils.read_json(recipe_path) if os.path.exists(recipe_path) else {}
    draft_eval = {}
    if draft_eval_path and os.path.exists(draft_eval_path):
        draft_eval = Utils.read_json(draft_eval_path)

    pattern_comparison = {}
    if pattern_comparison_path and os.path.exists(pattern_comparison_path):
        pattern_comparison = Utils.read_json(pattern_comparison_path)

    report = {
        "run_root": run_root,
        "draft": {
            "manifest": manifest,
            "recipe": recipe,
            "evaluation": draft_eval,
        },
        "pattern_selector": pattern_comparison,
        "comparison": {
            "draft_dataset_examples": manifest.get("dataset_examples"),
            "draft_action_dataset_examples": manifest.get("action_dataset_examples"),
            "draft_toolcall_dataset_examples": manifest.get("toolcall_dataset_examples"),
            "draft_mean_acceptance_length": draft_eval.get("mean_acceptance_length"),
            "draft_num_accepted_tokens": draft_eval.get("num_accepted_tokens"),
            "pattern_num_rules": (
                pattern_comparison.get("artifacts", {}).get("num_rules")
                if isinstance(pattern_comparison, dict)
                else None
            ),
            "pattern_selector_avg_loss": (
                pattern_comparison.get("artifacts", {})
                .get("selector_stats", {})
                .get("avg_loss")
                if isinstance(pattern_comparison, dict)
                else None
            ),
            "pattern_original_avg_reward": (
                pattern_comparison.get("original", {}).get("avg_reward")
                if isinstance(pattern_comparison, dict)
                else None
            ),
            "pattern_learning_f_avg_reward": (
                pattern_comparison.get("learning_f_simulate", {}).get("avg_reward")
                if isinstance(pattern_comparison, dict)
                else None
            ),
            "pattern_learning_f_general": (
                pattern_comparison.get("learning_f_simulate", {})
                .get("avg_metrics", {})
                .get("general")
                if isinstance(pattern_comparison, dict)
                else None
            ),
        },
    }
    output_path = output_path or join(run_root, DraftTraceCollector.COMPARISON_FILENAME)
    Utils.save_json(report, output_path, delete_prev_file=True)
    return output_path, report
