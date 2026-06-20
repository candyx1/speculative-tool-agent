import os
import time
import json
import random
import re
import string
import threading
import requests
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from os.path import join

from . import constants
from .utils import Utils
from .metrics import Metrics
from .prompts import PromptTemplates
from .llm_client import LLMClient
from .pattern_store import PatternStore
from .scheduler import PatternAwareScheduler
from .pattern_selector import PatternSelectionModel
from .draft_pipeline import DraftTraceCollector
from .adaptive_controller import AdaptiveSpecController
from .speculative_framework import (
    ActionPromotionPolicy,
    PatternSpeculativePlanner,
    SpeculativeControlPlane,
    SnapshotToolExecutionSubstrate,
    SpeculativeStepContext,
)
from . import environment
from . import wrappers


class HotPotQARun:
    def __init__(
        self,
        model_name="gemini",
        guess_model_name="gemini",
        to_print_output=True,
        pattern_store_path=None,
        use_pattern_scheduler=False,
        pattern_selection_mode=None,
        pattern_selection_temperature=None,
        pattern_selector_path=None,
        run_tag=None,
        spec_execution_mode=None,
        spec_stage_max_exec=None,
        spec_stage_min_score=None,
        normal_policy_mode=None,
        normal_use_selector=None,
        normal_candidate_set_size=None,
        normal_llm_candidate_prior=None,
        structured_observation_mode=None,
        hotpot_split=None,
        output_tag=None,
        draft_trace_enabled=False,
    ):
        self.llm = LLMClient(
            model_name=model_name,
            temperature=constants.temperature,
            max_tokens=constants.max_output_tokens,
            top_p=constants.top_p,
        )
        self.model_name = model_name
        self.guess_model_name = guess_model_name
        self.run_tag = run_tag
        raw_output_tag = output_tag or constants.output_tag
        self.output_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_output_tag).strip("_")
        self.normal_policy_mode = normal_policy_mode or constants.normal_policy_mode
        self.normal_use_selector = (
            normal_use_selector if normal_use_selector is not None else constants.normal_use_selector
        )
        self.normal_candidate_set_size = (
            normal_candidate_set_size
            if normal_candidate_set_size is not None
            else constants.normal_candidate_set_size
        )
        self.normal_llm_candidate_prior = (
            normal_llm_candidate_prior
            if normal_llm_candidate_prior is not None
            else constants.normal_llm_candidate_prior
        )
        self.structured_observation_mode = (
            structured_observation_mode
            if structured_observation_mode is not None
            else constants.structured_observation_mode
        )
        self.hotpot_split = hotpot_split or constants.hotpot_split
        self.spec_execution_mode = spec_execution_mode or constants.spec_execution_mode
        self.spec_stage_max_exec = (
            spec_stage_max_exec if spec_stage_max_exec is not None else constants.spec_stage_max_exec
        )
        self.spec_stage_min_score = (
            spec_stage_min_score if spec_stage_min_score is not None else constants.spec_stage_min_score
        )
        self.env = self._get_env()
        self.simulation_observations_dict = {}
        self.current_index = None
        self.base_traj_path = self.recalc_base_traj_path()
        self.to_print_output = to_print_output
        self._draft_trace_lock = threading.Lock()
        self.draft_trace_collector = None
        if draft_trace_enabled:
            self.draft_trace_collector = DraftTraceCollector(
                run_root=self.base_traj_path,
                model_name=self.model_name,
                workflow_name="normal_only_draft_teacher",
            )
        self.pattern_store = PatternStore()
        self.pattern_scheduler = None
        self.pattern_selector = None
        self.adaptive_controller = AdaptiveSpecController()
        if pattern_selector_path and os.path.exists(pattern_selector_path):
            self.pattern_selector = PatternSelectionModel.load(pattern_selector_path)
        if use_pattern_scheduler and pattern_store_path and os.path.exists(pattern_store_path):
            self.pattern_store = PatternStore.load(pattern_store_path)
            if not self.pattern_store.is_empty():
                self.pattern_scheduler = PatternAwareScheduler(
                    self.pattern_store,
                    max_candidates=constants.guess_num_actions,
                    min_confidence=constants.pattern_scheduler_min_confidence,
                    selection_mode=pattern_selection_mode or constants.pattern_selection_mode,
                    selection_temperature=(
                    pattern_selection_temperature
                    if pattern_selection_temperature is not None
                    else constants.pattern_selection_temperature
                    ),
                    random_seed=constants.random_seed,
                    selector_model=self.pattern_selector,
                    adaptive_controller=self.adaptive_controller,
                )
        self.speculative_planner = PatternSpeculativePlanner(
            lambda: self.pattern_scheduler,
            dedupe_actions=self._dedupe_actions,
            is_executable_action=self._is_lightweight_speculative_action,
        )
        self.promotion_policy = ActionPromotionPolicy(
            fuzzy_score_fn=self._fuzzy_action_score,
            fuzzy_enabled_fn=lambda: constants.spec_fuzzy_promotion_enabled,
        )

    def recalc_base_traj_path(self):
        guess_suffix = self.guess_model_name.split("/")[-1]
        if self.output_tag:
            guess_suffix = f"{guess_suffix}__{self.output_tag}"
        if self.run_tag:
            guess_suffix = f"{guess_suffix}__{self.run_tag}"
        btp = (
            "./run_metrics/agent_"
            + self.model_name.split('/')[-1]
            + "_top" + str(constants.guess_num_actions)
            + "/trajs_" + guess_suffix
        )
        self.base_traj_path = btp
        return btp

    def _get_env(self):
        env = environment.WikiEnv(guess_model_name=self.guess_model_name)
        env = wrappers.HotPotQAWrapper(env, split=self.hotpot_split)
        env = wrappers.LoggingWrapper(env)
        env = wrappers.HistoryWrapper(env, obs_format="history")
        return env

    def _dataset_size(self):
        current_env = self.env
        while current_env is not None:
            data = getattr(current_env, "data", None)
            if data is not None:
                return len(data)
            current_env = getattr(current_env, "env", None)
        return constants.num

    def log(self, *args, save_log=True):
        text = " ".join(str(a) for a in args).strip() + "\n"
        if self.to_print_output:
            print(text, end="")
        if save_log:
            log_path = join(self.base_traj_path, str(self.current_index), "log.txt")
            Utils.append_file(text, log_path)

    def step(self, env, action, simulate=False):
        if simulate:
            start = time.perf_counter()
            obs, r, done, info = env.step(action, step_type="simulate")
            end = time.perf_counter()
            sim_obs = getattr(env, "sim_obs", None)
            if sim_obs is None:
                sim_obs = obs
            return sim_obs, r, done, info, end - start

        attempts = 0
        while attempts < 10:
            try:
                start = time.perf_counter()
                obs, r, done, info = env.step(action)
                end = time.perf_counter()
                return obs, r, done, info, end - start
            except requests.exceptions.Timeout:
                attempts += 1

    def format_observation_for_prompt(self, observation, observation_structured=None):
        if self.structured_observation_mode == "off":
            return observation
        structured_payload = observation_structured or {}
        if not structured_payload:
            return observation
        if self.structured_observation_mode == "json_only":
            return json.dumps(
                self.build_prompt_observation_payload(observation, structured_payload),
                ensure_ascii=False,
                sort_keys=True,
            )
        return observation + "\nStructuredObservation: " + json.dumps(
            structured_payload,
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def build_prompt_observation_payload(observation, observation_structured):
        payload = {
            "schema_version": 2,
            "observation_text": observation,
            "structured_observation": observation_structured,
        }
        if isinstance(observation_structured, dict):
            payload["result_type"] = observation_structured.get("result_type")
            payload["action_type"] = observation_structured.get("action_type")
            payload["action_argument"] = observation_structured.get("action_argument")
        return payload

    def extract_action(self, action_string):
        actions = self.extract_actions(action_string)
        return actions[0] if actions else None

    def extract_actions(self, action_string):
        if not action_string:
            return []

        normalized = self._normalize_action_text(action_string)
        outputs = []
        seen = set()

        def append_action(action):
            if action and action not in seen:
                outputs.append(action)
                seen.add(action)

        # Strict match first: Search[...], Lookup[...], Finish[...]
        for match in re.finditer(r'(?i)\b(search|lookup|finish)\s*\[([^\]\n]+)\]', normalized):
            append_action(self._canonicalize_action(match.group(1), match.group(2)))

        # DeepSeek/reasoner-style fallback: Search(...), Lookup: ..., bullets, numbering, etc.
        for line in normalized.splitlines():
            candidate = re.sub(r'^\s*(?:[-*]|\d+[.)]|Candidate\s*\d+[:.)]?|Option\s*\d+[:.)]?)\s*', '', line, flags=re.I)
            candidate = re.sub(r'^\s*Action\s*\d+\s*:\s*', '', candidate, flags=re.I)
            candidate = candidate.strip()
            if not candidate:
                continue

            call_style = re.match(r'(?i)^(search|lookup|finish)\s*\((.+)\)$', candidate)
            if call_style:
                append_action(self._canonicalize_action(call_style.group(1), call_style.group(2)))
                continue

            labeled_style = re.match(r'(?i)^(search|lookup|finish)\s*[:\uFF1A-]\s*(.+)$', candidate)
            if labeled_style:
                append_action(self._canonicalize_action(labeled_style.group(1), labeled_style.group(2)))
                continue

            inline_style = re.match(r'(?i)^(search|lookup|finish)\s+(.+)$', candidate)
            if inline_style:
                append_action(self._canonicalize_action(inline_style.group(1), inline_style.group(2)))

        return outputs

    def _normalize_action_text(self, text):
        normalized = str(text).replace("\r\n", "\n")
        normalized = re.sub(r'```[\w-]*', '', normalized)
        normalized = normalized.replace("```", "")
        normalized = re.sub(r'<think>.*?</think>', '', normalized, flags=re.I | re.S)
        normalized = re.sub(r'</?think>', '', normalized, flags=re.I)
        replacements = {
            "\u3010": "[",
            "\u3011": "]",
            "\uFF08": "(",
            "\uFF09": ")",
            "\u201C": '"',
            "\u201D": '"',
            "\u2018": "'",
            "\u2019": "'",
        }
        for src, dst in replacements.items():
            normalized = normalized.replace(src, dst)
        return normalized

    def _canonicalize_action(self, action_name, action_arg):
        action = action_name.capitalize()
        argument = str(action_arg).strip()
        if len(argument) >= 2 and argument[0] == "[" and argument[-1] == "]":
            argument = argument[1:-1].strip()
        elif len(argument) >= 2 and argument[0] == "(" and argument[-1] == ")":
            argument = argument[1:-1].strip()
        argument = argument.strip(" \t\n\r'\"`")
        argument = self._balance_search_argument(argument)
        argument = re.sub(r'\s+', ' ', argument)
        if not argument:
            return None
        return f"{action}[{argument}]"

    @staticmethod
    def _balance_search_argument(argument):
        text = str(argument or "")
        if text.count("(") > text.count(")"):
            text += ")" * (text.count("(") - text.count(")"))
        if text.count("[") > text.count("]"):
            text += "]" * (text.count("[") - text.count("]"))
        return text

    def action_lowercase(self, action):
        index = action.find("[")
        if index == -1:
            return action[0].lower() + action[1:]
        else:
            return action[:index].lower() + action[index:]

    def separate_thought_and_action(self, i, thought_action):
        action_condition = f"Action {i}: " in thought_action
        thought_condition = f"Thought {i}: " in thought_action
        thought, action = None, None
        if thought_condition and action_condition:
            thought, action = thought_action.strip().split(f"Action {i}: ")
            thought = thought.strip().split(f"Thought {i}: ")[1]
        elif thought_condition:
            thought = thought_action.strip().split(f"Thought {i}: ")[1]
            action = None
        elif action_condition:
            action = thought_action.strip().split(f"Action {i}: ")[1]
            thought = "Let me do the action " + action
        return thought, action

    def separate_thought_and_actions(self, i, thought_action):
        normalized = self._normalize_action_text(thought_action)
        thought = normalized.strip()

        numbered_thought = re.search(rf'(?is)Thought\s*{i}\s*:\s*(.*?)(?=\n+\s*Action\s*\d+\s*:|$)', normalized)
        generic_thought = re.search(r'(?is)Thought\s*:\s*(.*?)(?=\n+\s*Action\s*(?:\d+\s*)?:|$)', normalized)
        if numbered_thought:
            thought = numbered_thought.group(1).strip()
        elif generic_thought:
            thought = generic_thought.group(1).strip()

        actions = self.extract_actions(thought_action)
        return thought, actions

    def extract_action_type(self, action_type_string):
        if not action_type_string:
            return None
        normalized = self._normalize_action_text(action_type_string)
        patterns = [
            r'(?i)\bActionType\s*\d*\s*:\s*(Search|Lookup|Finish)\b',
            r'(?i)\bActionType\s*:\s*(Search|Lookup|Finish)\b',
            r'(?i)\b(Search|Lookup|Finish)\b',
        ]
        for pattern in patterns:
            match = re.search(pattern, normalized)
            if match:
                return match.group(1).capitalize()
        return None

    def generate_thought_actions(self, i, running_prompt, n_calls_badcalls, num_actions=1, max_retries=1):
        n_calls_badcalls[0] += 1

        prompt_text = running_prompt + PromptTemplates.ACTION_GUESS_PROMPT.format(
            i=i,
            num_guesses=num_actions,
        )
        thought_action = self.llm.call(prompt_text, stop=None)
        thought, actions = self.separate_thought_and_actions(i, thought_action)
        self._record_draft_call(
            prompt_kind="action_guess",
            prompt_text=prompt_text,
            response_text=thought_action,
            success=bool(actions),
            step_index=i,
            include_in_dataset=bool(actions),
            metadata={"num_guesses": num_actions},
        )

        retry_attempt = 1
        temp_actions = None
        while not actions and retry_attempt <= max_retries:
            self.log(f"  [Retry {retry_attempt}/{max_retries}] No actions found, retrying...")
            self.log(f"  [Bad Output] {thought_action}", save_log=False)
            n_calls_badcalls[0] += 1
            n_calls_badcalls[1] += 1
            retry_prompt = running_prompt + PromptTemplates.RETRY_PROMPT.format(
                attempt=retry_attempt,
                role=constants.agent_role,
                num_guesses=num_actions,
            )
            temp_actions = self.llm.call(retry_prompt)
            actions = self.extract_actions(temp_actions)
            self._record_draft_call(
                prompt_kind="retry_action_guess",
                prompt_text=retry_prompt,
                response_text=temp_actions,
                success=bool(actions),
                step_index=i,
                include_in_dataset=False,
                metadata={"retry_attempt": retry_attempt, "num_guesses": num_actions},
            )
            retry_attempt += 1

        if not actions:
            self.log(f"  [Retry Output] {temp_actions}", save_log=False)
            raise ValueError("Action not found in LLM output after all retries")

        return thought, actions

    def generate_action_type(self, i, running_prompt, n_calls_badcalls, max_retries=1):
        n_calls_badcalls[0] += 1
        prompt_text = running_prompt + PromptTemplates.ACTION_TYPE_PROMPT.format(i=i)
        response = self.llm.call(prompt_text, stop=None)
        thought, _ = self.separate_thought_and_actions(i, response)
        action_type = self.extract_action_type(response)
        self._record_draft_call(
            prompt_kind="action_type",
            prompt_text=prompt_text,
            response_text=response,
            success=action_type is not None,
            step_index=i,
            include_in_dataset=action_type is not None,
        )

        retry_attempt = 1
        retry_response = None
        while action_type is None and retry_attempt <= max_retries:
            self.log(f"  [Retry {retry_attempt}/{max_retries}] No action type found, retrying...")
            self.log(f"  [Bad Type Output] {response}", save_log=False)
            n_calls_badcalls[0] += 1
            n_calls_badcalls[1] += 1
            retry_prompt = running_prompt + PromptTemplates.RETRY_PROMPT.format(
                attempt=retry_attempt,
                role=constants.agent_role,
                num_guesses=1,
            )
            retry_response = self.llm.call(retry_prompt)
            action_type = self.extract_action_type(retry_response)
            self._record_draft_call(
                prompt_kind="retry_action_type",
                prompt_text=retry_prompt,
                response_text=retry_response,
                success=action_type is not None,
                step_index=i,
                include_in_dataset=False,
                metadata={"retry_attempt": retry_attempt},
            )
            retry_attempt += 1

        if action_type is None:
            self.log(f"  [Retry Type Output] {retry_response}", save_log=False)
            raise ValueError("Action type not found in LLM output after all retries")
        return thought, action_type

    def generate_two_stage_action(self, i, running_prompt, n_calls_badcalls, num_actions=1):
        thought, action_type = self.generate_action_type(
            i,
            running_prompt,
            n_calls_badcalls,
            max_retries=constants.max_action_type_retries,
        )

        n_calls_badcalls[0] += 1
        prompt_text = running_prompt + PromptTemplates.ACTION_FROM_TYPE_PROMPT.format(
            i=i,
            action_type=action_type,
            num_guesses=num_actions,
        )
        response = self.llm.call(prompt_text, stop=None)
        _, actions = self.separate_thought_and_actions(i, response)
        actions = [
            action for action in actions
            if action.lower().startswith(action_type.lower() + "[")
        ]
        self._record_draft_call(
            prompt_kind="action_from_type",
            prompt_text=prompt_text,
            response_text=response,
            success=bool(actions),
            step_index=i,
            include_in_dataset=bool(actions),
            metadata={"action_type": action_type, "num_guesses": num_actions},
        )

        retry_attempt = 1
        retry_response = None
        while not actions and retry_attempt <= constants.max_agent_retries:
            self.log(f"  [Retry {retry_attempt}/{constants.max_agent_retries}] No typed action found, retrying...")
            self.log(f"  [Bad Typed Action Output] {response}", save_log=False)
            n_calls_badcalls[0] += 1
            n_calls_badcalls[1] += 1
            retry_prompt = running_prompt + PromptTemplates.ACTION_FROM_TYPE_PROMPT.format(
                i=i,
                action_type=action_type,
                num_guesses=num_actions,
            )
            retry_response = self.llm.call(retry_prompt, stop=None)
            _, actions = self.separate_thought_and_actions(i, retry_response)
            actions = [
                action for action in actions
                if action.lower().startswith(action_type.lower() + "[")
            ]
            self._record_draft_call(
                prompt_kind="retry_action_from_type",
                prompt_text=retry_prompt,
                response_text=retry_response,
                success=bool(actions),
                step_index=i,
                include_in_dataset=False,
                metadata={
                    "retry_attempt": retry_attempt,
                    "action_type": action_type,
                    "num_guesses": num_actions,
                },
            )
            retry_attempt += 1

        if not actions:
            self.log(f"  [Retry Typed Action Output] {retry_response}", save_log=False)
            raise ValueError("Typed action not found in LLM output after all retries")

        return thought, actions, action_type

    def generate_normal_candidates(self, i, running_prompt, n_calls_badcalls):
        if self.normal_policy_mode == "two_stage":
            thought, llm_actions, normal_action_type = self.generate_two_stage_action(
                i,
                running_prompt,
                n_calls_badcalls,
                num_actions=self.normal_candidate_set_size,
            )
        else:
            thought, llm_actions = self.generate_thought_actions(
                i,
                running_prompt,
                n_calls_badcalls,
                num_actions=self.normal_candidate_set_size,
                max_retries=constants.max_agent_retries,
            )
            normal_action_type = None
        return thought, llm_actions, normal_action_type

    def choose_normal_action(self, llm_actions, pattern_candidates):
        merged_by_key = {}
        pattern_metadata = {}
        if self.pattern_scheduler is not None:
            for candidate in self.pattern_scheduler.get_active_candidates():
                pattern_metadata[candidate["action"].lower()] = candidate

        def get_entry(action):
            action_key = action.lower()
            if action_key not in merged_by_key:
                merged_by_key[action_key] = {
                    "action": action,
                    "score": 0.0,
                    "sources": [],
                    "score_components": {},
                }
            return merged_by_key[action_key]

        for action in pattern_candidates:
            action_key = action.lower()
            candidate = pattern_metadata.get(action_key)
            score = self._pattern_candidate_score(candidate)
            entry = get_entry(action)
            entry["score"] += score
            entry["sources"].append("pattern")
            entry["score_components"]["pattern"] = score
            if candidate is not None and self.pattern_scheduler is not None:
                entry["selector_probability"] = candidate.get("selector_probability")
                entry["selector_logit"] = candidate.get("selector_logit")
                entry["pattern_confidence"] = candidate.get("confidence")
                entry["mapper"] = candidate.get("mapper")

        normalized_llm_actions = self._dedupe_actions(llm_actions)
        total_llm_actions = len(normalized_llm_actions)
        for rank, action in enumerate(normalized_llm_actions):
            llm_score = self._llm_rank_score(rank, total_llm_actions)
            entry = get_entry(action)
            entry["score"] += llm_score
            entry["sources"].append("llm")
            entry["llm_rank"] = rank + 1
            entry["score_components"]["llm_rank"] = llm_score

        if not merged_by_key:
            return None, []

        ranked = sorted(
            merged_by_key.values(),
            key=self._normal_candidate_priority,
            reverse=True,
        )
        for entry in ranked:
            entry["source"] = "+".join(entry["sources"])
            del entry["sources"]
        return ranked[0]["action"], ranked

    def _pattern_candidate_score(self, candidate):
        if candidate is None:
            return 0.0
        if self.pattern_scheduler is not None:
            return self.pattern_scheduler.get_candidate_score(candidate)
        return max(candidate.get("confidence", 0.0), 0.0)

    def _llm_rank_score(self, rank, total):
        if total <= 0:
            return 0.0
        # The prompt asks the LLM to order candidates by confidence; convert
        # that ordinal signal into a bounded score instead of an arbitrary prior.
        rank_confidence = (total - rank) / total
        return self.normal_llm_candidate_prior * rank_confidence

    def _normal_candidate_priority(self, candidate):
        return (
            candidate.get("score", 0.0),
            1 if "pattern" in candidate.get("sources", []) else 0,
            -candidate.get("llm_rank", 10**6),
            candidate.get("action", ""),
        )

    @staticmethod
    def _dedupe_actions(actions):
        deduped = []
        seen = set()
        for action in actions:
            if not action:
                continue
            action_key = action.lower()
            if action_key in seen:
                continue
            seen.add(action_key)
            deduped.append(action)
        return deduped

    def _pattern_hint_candidates(self):
        if self.pattern_scheduler is None:
            self._latest_pattern_hint_candidates = []
            return []
        candidates = self.pattern_scheduler.propose_actions(
            min_confidence=max(
                constants.pattern_scheduler_min_confidence,
                constants.pattern_runtime_high_confidence,
            ),
            max_candidates=constants.pattern_hint_top_k,
            return_candidates=True,
        )
        for candidate in candidates:
            candidate.setdefault("source", "pattern_hint")
        self._latest_pattern_hint_candidates = list(candidates)
        return [candidate.get("action") for candidate in candidates if candidate.get("action")]

    def _pattern_pre_spec_candidates(self):
        step_decision = getattr(self, "_current_adaptive_step_decision", None)
        return self.speculative_planner.pattern_candidates(step_decision=step_decision)

    def _should_open_speculative_branch(self):
        step_decision = getattr(self, "_current_adaptive_step_decision", None)
        return self.speculative_planner.should_open(
            SpeculativeStepContext(
                step_index=0,
                env_steps=0,
                env_epoch=0,
                env_snapshot={},
                step_decision=step_decision,
            )
        )

    def _get_pre_spec_hints(self, normal_hint_candidates=None):
        step_decision = getattr(self, "_current_adaptive_step_decision", None)
        return self.speculative_planner.pre_spec_hints(
            normal_hint_candidates,
            step_decision=step_decision,
        )

    @staticmethod
    def _cache_action_key(action):
        return str(action or "").strip().lower()

    @staticmethod
    def _fuzzy_action_score(candidate_action, authoritative_action):
        return environment.WikiEnv._fuzzy_action_score(candidate_action, authoritative_action)

    def _find_ready_result(self, ready_results, action_key):
        return self.promotion_policy.find_ready_result(ready_results, action_key)

    @staticmethod
    def _is_lightweight_speculative_action(action):
        action_name, _ = HotPotQARun._split_action(action)
        if action_name is None:
            return False
        return action_name.lower() in {
            str(name).lower() for name in constants.pattern_speculative_allowed_actions
        }

    def get_speculative_execution_actions(self, sim_actions):
        if self.spec_execution_mode == "legacy":
            return []

        normalized_actions = [
            self.action_lowercase(candidate)
            for candidate in sim_actions
            if self._is_lightweight_speculative_action(candidate)
        ]
        if self.spec_execution_mode == "full":
            return normalized_actions

        if self.spec_execution_mode != "staged":
            return normalized_actions

        selected = []
        for action in normalized_actions:
            selected.append(action)
            if len(selected) >= self.spec_stage_max_exec:
                break
        return selected

    def _build_spec_candidate_records(
        self,
        *,
        step_index,
        candidates,
        executed_actions,
        ready_results,
        authoritative_action,
        normal_tool_time,
        normal_commit_perf=None,
        env_info=None,
    ):
        authoritative_key = self._cache_action_key(authoritative_action)
        executed_keys = {self._cache_action_key(action) for action in executed_actions or []}
        ready_results = {
            self._cache_action_key(key): value
            for key, value in (ready_results or {}).items()
        }
        env_info = env_info or {}
        env_promotion_key = env_info.get("speculative_promotion_key")
        env_promotion_match_type = env_info.get("speculative_promotion_match_type")
        env_promotion_score = env_info.get("speculative_promotion_score")
        records = []
        for candidate in candidates or []:
            action = candidate.get("action")
            if not action:
                continue
            candidate_key = self._cache_action_key(action)
            executed = candidate_key in executed_keys
            result, ready_key, match_type, match_score = self._find_ready_result(
                ready_results,
                candidate_key,
            )
            result = result or {}
            ready_at_commit = ready_key is not None
            exact_match = candidate_key == authoritative_key
            fuzzy_match_score = self._fuzzy_action_score(candidate_key, authoritative_key)
            fuzzy_match = fuzzy_match_score > 0
            candidate_match = exact_match or fuzzy_match
            ready_perf = result.get("ready_perf")
            submitted_perf = result.get("submitted_perf")
            started_perf = result.get("started_perf")
            ready_before_normal_commit = (
                bool(ready_at_commit)
                and normal_commit_perf is not None
                and ready_perf is not None
                and ready_perf <= normal_commit_perf
            )
            ready_after_commit_ms = None
            ready_before_commit_margin_ms = None
            if ready_at_commit and normal_commit_perf is not None and ready_perf is not None:
                delta_ms = (ready_perf - normal_commit_perf) * 1000.0
                if delta_ms > 0:
                    ready_after_commit_ms = delta_ms
                else:
                    ready_before_commit_margin_ms = -delta_ms
            env_promoted = (
                bool(env_info.get("speculative_promotion"))
                and env_promotion_key is not None
                and (
                    candidate_key == env_promotion_key
                    or self._fuzzy_action_score(candidate_key, env_promotion_key) > 0
                )
            )
            action_tokens = self._action_core_tokens(candidate_key)
            authoritative_tokens = self._action_core_tokens(authoritative_key)
            token_intersection = action_tokens & authoritative_tokens
            token_union = action_tokens | authoritative_tokens
            rule = candidate.get("rule")
            record = {
                "event_type": "candidate",
                "sample_idx": self.current_index,
                "step": step_index,
                "candidate_id": f"{self.current_index}:{step_index}:{candidate_key}",
                "source": candidate.get("source") or "pattern",
                "selected": True,
                "selected_rank": candidate.get("selected_rank"),
                "submitted": candidate_key in executed_keys,
                "candidate_action": action,
                "candidate_key": candidate_key,
                "authoritative_action": authoritative_action,
                "authoritative_key": authoritative_key,
                "action_type": candidate.get("action_name"),
                "mapper": candidate.get("mapper"),
                "rule_key": candidate.get("rule_key"),
                "rule_confidence": candidate.get("confidence"),
                "rule_support": (
                    getattr(rule, "support", None)
                    if rule is not None
                    else candidate.get("support")
                ),
                "rule_level": candidate.get("rule_level"),
                "selector_probability": candidate.get("selector_probability"),
                "selector_logit": candidate.get("selector_logit"),
                "p_hit": candidate.get("p_hit"),
                "expected_gain": candidate.get("expected_gain"),
                "rule_hit_rate": candidate.get("rule_hit_rate"),
                "mapper_hit_rate": candidate.get("mapper_hit_rate"),
                "action_type_hit_rate": candidate.get("action_type_hit_rate"),
                "estimated_saved_latency": candidate.get("estimated_saved_latency"),
                "estimated_spec_cost": candidate.get("estimated_spec_cost"),
                "risk_penalty": candidate.get("risk_penalty"),
                "bpaste_score": candidate.get("bpaste_score"),
                "bpaste_tool_class": candidate.get("bpaste_tool_class"),
                "bpaste_ready_probability": candidate.get("bpaste_ready_probability"),
                "bpaste_critical_path_reduction": candidate.get("bpaste_critical_path_reduction"),
                "bpaste_unlock_value": candidate.get("bpaste_unlock_value"),
                "bpaste_interference": candidate.get("bpaste_interference"),
                "bpaste_safety_penalty": candidate.get("bpaste_safety_penalty"),
                "bpaste_branch_depth": candidate.get("bpaste_branch_depth"),
                "executed": executed,
                "ready_at_commit": ready_at_commit,
                "ready_before_normal_commit": ready_before_normal_commit,
                "ready_after_commit_ms": ready_after_commit_ms,
                "ready_before_commit_margin_ms": ready_before_commit_margin_ms,
                "ready_result_key": ready_key,
                "candidate_match": candidate_match,
                "exact_match": exact_match,
                "fuzzy_match": fuzzy_match and not exact_match,
                "fuzzy_match_score": fuzzy_match_score,
                "core_overlap_tokens": sorted(token_intersection),
                "core_overlap_count": len(token_intersection),
                "core_jaccard": (
                    len(token_intersection) / len(token_union)
                    if token_union
                    else 0.0
                ),
                "ready_match_type": match_type,
                "ready_match_score": match_score,
                "hit": ready_at_commit and candidate_match,
                "env_promoted": env_promoted,
                "env_promotion_key": env_promotion_key,
                "env_promotion_match_type": env_promotion_match_type,
                "env_promotion_score": env_promotion_score,
                "tool_time": result.get("time"),
                "submitted_perf": submitted_perf,
                "started_perf": started_perf,
                "ready_perf": ready_perf,
                "normal_commit_perf": normal_commit_perf,
                "submit_to_ready_ms": (
                    (ready_perf - submitted_perf) * 1000.0
                    if ready_perf is not None and submitted_perf is not None
                    else None
                ),
                "normal_tool_time": normal_tool_time,
                "saved_time_estimate": result.get("time", 0.0) if ready_at_commit and candidate_match else 0.0,
                "wasted": executed and ready_at_commit and not candidate_match,
            }
            records.append(record)
        return records

    def _write_spec_candidate_records(self, records):
        if not records:
            return
        path = join(self.base_traj_path, str(self.current_index), "spec_candidates.jsonl")
        for record in records:
            Utils.append_file(json.dumps(record, ensure_ascii=False), path)

    def _write_spec_monitor_records(self, records):
        if not records:
            return
        path = join(self.base_traj_path, str(self.current_index), "spec_monitor.jsonl")
        for record in records:
            Utils.append_file(json.dumps(record, ensure_ascii=False), path)

    def _build_filter_monitor_records(self, *, step_index, records):
        output = []
        for index, record in enumerate(records or []):
            event = dict(record)
            event["sample_idx"] = self.current_index
            event["step"] = step_index
            event["candidate_id"] = (
                f"{self.current_index}:{step_index}:filtered:{index}:"
                f"{event.get('action') or event.get('rule_key') or 'unknown'}"
            )
            event["selected"] = False
            event["submitted"] = False
            event["executed"] = False
            event["ready_at_commit"] = False
            event["hit"] = False
            event["wasted"] = False
            output.append(event)
        return output

    @staticmethod
    def _action_core_tokens(action):
        name, argument = environment.WikiEnv._parse_action_text(action)
        if name is None:
            return set()
        return environment.WikiEnv._core_action_tokens(argument)

    @staticmethod
    def _new_spec_monitor_stats():
        return {
            "lifecycle": {
                "generated": 0,
                "selected": 0,
                "filtered": 0,
                "submitted": 0,
                "executed": 0,
                "ready_at_commit": 0,
                "ready_before_normal_commit": 0,
                "late_ready_at_collection": 0,
                "matched": 0,
                "exact_matched": 0,
                "fuzzy_matched": 0,
                "hit": 0,
                "env_promoted": 0,
                "wasted": 0,
            },
            "filter_reasons": {},
            "by_action_type": {},
            "by_mapper": {},
            "by_rule": {},
            "expected_gain_calibration": {
                "count": 0,
                "p_hit_sum": 0.0,
                "expected_gain_sum": 0.0,
                "bpaste_score_sum": 0.0,
                "actual_hit_sum": 0.0,
                "actual_match_sum": 0.0,
                "ready_sum": 0.0,
            },
            "timing": {
                "ready_before_commit_margin_ms_sum": 0.0,
                "ready_before_commit_margin_ms_count": 0,
                "ready_after_commit_ms_sum": 0.0,
                "ready_after_commit_ms_count": 0,
                "submit_to_ready_ms_sum": 0.0,
                "submit_to_ready_ms_count": 0,
                "saved_time_estimate_sum": 0.0,
                "wasted_tool_time_sum": 0.0,
            },
        }

    @classmethod
    def _merge_spec_monitor_stats(cls, target, source):
        if not source:
            return target
        for key, value in source.get("lifecycle", {}).items():
            target["lifecycle"][key] = target["lifecycle"].get(key, 0) + value
        for reason, count in source.get("filter_reasons", {}).items():
            target["filter_reasons"][reason] = target["filter_reasons"].get(reason, 0) + count
        for group_name in ("by_action_type", "by_mapper", "by_rule"):
            for group_key, stats in source.get(group_name, {}).items():
                target_group = target[group_name].setdefault(group_key, cls._new_group_stats())
                cls._merge_group_stats(target_group, stats)
        for key, value in source.get("expected_gain_calibration", {}).items():
            if key.startswith("avg_") or key.endswith("_rate"):
                continue
            target["expected_gain_calibration"][key] = (
                target["expected_gain_calibration"].get(key, 0.0) + value
            )
        for key, value in source.get("timing", {}).items():
            if key.endswith("_avg"):
                continue
            target["timing"][key] = target["timing"].get(key, 0.0) + value
        return target

    @staticmethod
    def _new_group_stats():
        return {
            "records": 0,
            "selected": 0,
            "filtered": 0,
            "submitted": 0,
            "executed": 0,
            "ready": 0,
            "ready_before_normal_commit": 0,
            "matched": 0,
            "exact_matched": 0,
            "fuzzy_matched": 0,
            "hit": 0,
            "env_promoted": 0,
            "wasted": 0,
            "p_hit_sum": 0.0,
            "expected_gain_sum": 0.0,
            "bpaste_score_sum": 0.0,
            "saved_time_sum": 0.0,
            "wasted_tool_time_sum": 0.0,
        }

    @staticmethod
    def _merge_group_stats(target, source):
        for key, value in source.items():
            if key.endswith("_rate") or key.startswith("avg_"):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                target[key] = target.get(key, 0) + value

    @classmethod
    def _observe_spec_monitor_record(cls, stats, record):
        event_type = record.get("event_type")
        if event_type == "filter":
            stats["lifecycle"]["generated"] += 1
            stats["lifecycle"]["filtered"] += 1
            reason = record.get("filter_reason") or "unknown"
            stats["filter_reasons"][reason] = stats["filter_reasons"].get(reason, 0) + 1
        else:
            stats["lifecycle"]["generated"] += 1
            for field, lifecycle_key in (
                ("selected", "selected"),
                ("submitted", "submitted"),
                ("executed", "executed"),
                ("ready_at_commit", "ready_at_commit"),
                ("ready_before_normal_commit", "ready_before_normal_commit"),
                ("candidate_match", "matched"),
                ("exact_match", "exact_matched"),
                ("fuzzy_match", "fuzzy_matched"),
                ("hit", "hit"),
                ("env_promoted", "env_promoted"),
                ("wasted", "wasted"),
            ):
                if record.get(field):
                    stats["lifecycle"][lifecycle_key] += 1
            if record.get("ready_at_commit") and not record.get("ready_before_normal_commit"):
                stats["lifecycle"]["late_ready_at_collection"] += 1

            calibration = stats["expected_gain_calibration"]
            calibration["count"] += 1
            calibration["p_hit_sum"] += float(record.get("p_hit") or 0.0)
            calibration["expected_gain_sum"] += float(record.get("expected_gain") or 0.0)
            calibration["bpaste_score_sum"] += float(record.get("bpaste_score") or 0.0)
            calibration["actual_hit_sum"] += 1.0 if record.get("hit") else 0.0
            calibration["actual_match_sum"] += 1.0 if record.get("candidate_match") else 0.0
            calibration["ready_sum"] += 1.0 if record.get("ready_at_commit") else 0.0

            timing = stats["timing"]
            cls._add_timing_value(timing, "ready_before_commit_margin_ms", record)
            cls._add_timing_value(timing, "ready_after_commit_ms", record)
            cls._add_timing_value(timing, "submit_to_ready_ms", record)
            saved = float(record.get("saved_time_estimate") or 0.0)
            wasted = float(record.get("tool_time") or 0.0) if record.get("wasted") else 0.0
            timing["saved_time_estimate_sum"] += saved
            timing["wasted_tool_time_sum"] += wasted

        cls._observe_group(stats["by_action_type"], record.get("action_type"), record)
        cls._observe_group(stats["by_mapper"], record.get("mapper"), record)
        cls._observe_group(stats["by_rule"], record.get("rule_key"), record)

    @classmethod
    def _observe_group(cls, groups, group_key, record):
        key = str(group_key or "unknown")
        group = groups.setdefault(key, cls._new_group_stats())
        group["records"] += 1
        if record.get("event_type") == "filter":
            group["filtered"] += 1
            return
        for field in (
            "selected",
            "submitted",
            "executed",
            "ready_at_commit",
            "ready_before_normal_commit",
            "candidate_match",
            "exact_match",
            "fuzzy_match",
            "hit",
            "env_promoted",
            "wasted",
        ):
            key_name = {
                "ready_at_commit": "ready",
                "candidate_match": "matched",
                "exact_match": "exact_matched",
                "fuzzy_match": "fuzzy_matched",
            }.get(field, field)
            if record.get(field):
                group[key_name] += 1
        group["p_hit_sum"] += float(record.get("p_hit") or 0.0)
        group["expected_gain_sum"] += float(record.get("expected_gain") or 0.0)
        group["bpaste_score_sum"] += float(record.get("bpaste_score") or 0.0)
        group["saved_time_sum"] += float(record.get("saved_time_estimate") or 0.0)
        if record.get("wasted"):
            group["wasted_tool_time_sum"] += float(record.get("tool_time") or 0.0)

    @staticmethod
    def _add_timing_value(timing, field, record):
        value = record.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            timing[f"{field}_sum"] += value
            timing[f"{field}_count"] += 1

    @staticmethod
    def _finalize_spec_monitor_stats(stats):
        calibration = stats.get("expected_gain_calibration", {})
        count = calibration.get("count", 0) or 0
        if count:
            calibration["avg_p_hit"] = calibration.get("p_hit_sum", 0.0) / count
            calibration["actual_hit_rate"] = calibration.get("actual_hit_sum", 0.0) / count
            calibration["actual_match_rate"] = calibration.get("actual_match_sum", 0.0) / count
            calibration["ready_rate"] = calibration.get("ready_sum", 0.0) / count
            calibration["avg_expected_gain"] = calibration.get("expected_gain_sum", 0.0) / count
            calibration["avg_bpaste_score"] = calibration.get("bpaste_score_sum", 0.0) / count
        for group_name in ("by_action_type", "by_mapper", "by_rule"):
            for group in stats.get(group_name, {}).values():
                records = group.get("records", 0) or 0
                selected = group.get("selected", 0) or 0
                executed = group.get("executed", 0) or 0
                if records:
                    group["generated_hit_rate"] = group.get("hit", 0) / records
                    group["generated_match_rate"] = group.get("matched", 0) / records
                    group["avg_expected_gain"] = group.get("expected_gain_sum", 0.0) / records
                    group["avg_bpaste_score"] = group.get("bpaste_score_sum", 0.0) / records
                    group["avg_p_hit"] = group.get("p_hit_sum", 0.0) / records
                if selected:
                    group["hit_rate"] = group.get("hit", 0) / selected
                    group["match_rate"] = group.get("matched", 0) / selected
                    group["selected_hit_rate"] = group["hit_rate"]
                    group["selected_match_rate"] = group["match_rate"]
                if executed:
                    group["ready_rate"] = group.get("ready", 0) / executed
                    group["executed_hit_rate"] = group.get("hit", 0) / executed
                    group["executed_match_rate"] = group.get("matched", 0) / executed
        timing = stats.get("timing", {})
        for field in ("ready_before_commit_margin_ms", "ready_after_commit_ms", "submit_to_ready_ms"):
            count_key = f"{field}_count"
            sum_key = f"{field}_sum"
            if timing.get(count_key):
                timing[f"{field}_avg"] = timing.get(sum_key, 0.0) / timing[count_key]
        return stats

    @staticmethod
    def _add_call_counts(total_counts, branch_counts):
        total_counts[0] += branch_counts[0]
        total_counts[1] += branch_counts[1]

    def _run_normal_branch(
        self,
        i,
        running_prompt,
        pattern_candidates,
        latest_obs,
        latest_structured_obs,
        question,
    ):
        branch_counts = [0, 0]
        if self.normal_use_selector:
            thought, actions, normal_action_type = self.generate_normal_candidates(
                i, running_prompt, branch_counts
            )
            action, normal_candidates = self.choose_normal_action(actions, pattern_candidates)
            if action is None:
                raise ValueError("No normal action candidates available")
        else:
            if self.normal_policy_mode == "two_stage":
                thought, actions, normal_action_type = self.generate_two_stage_action(
                    i, running_prompt, branch_counts
                )
            else:
                thought, actions = self.generate_thought_actions(
                    i,
                    running_prompt,
                    branch_counts,
                    max_retries=constants.max_agent_retries,
                )
                normal_action_type = None
            action = actions[0]
            normal_candidates = []

        action = self._maybe_rewrite_action_from_recent_miss(action, latest_structured_obs)
        action = self._maybe_redirect_finish_action(
            question=question,
            action=action,
            candidate_entries=normal_candidates,
            llm_actions=actions,
            latest_observation=latest_obs,
            latest_structured_observation=latest_structured_obs,
            step_index=i,
        )
        return {
            "thought": thought,
            "actions": actions,
            "action": action,
            "normal_action_type": normal_action_type,
            "normal_candidates": normal_candidates,
            "call_counts": branch_counts,
        }

    def _run_speculative_branch(
        self,
        i,
        sim_running_prompt,
        running_prompt,
        pattern_candidates,
        env_steps,
        env_epoch,
    ):
        branch_counts = [0, 0]
        gate_open, gate_diag, _ = self._should_open_speculative_branch()
        use_pattern_gate = bool(constants.pattern_pre_spec_gate and self.pattern_scheduler is not None)
        enter_speculative_branch = (not use_pattern_gate) or gate_open
        if not enter_speculative_branch:
            return {
                "sim_thought": "Speculative branch gated off.",
                "sim_actions": [],
                "speculative_results": {},
                "call_counts": branch_counts,
                "gate_open": False,
                "gate_diag": gate_diag,
                "pre_spec_diag": {"skipped_no_candidate_steps": 1},
                "pre_spec_candidates": [],
                "error": None,
            }

        pre_spec_actions, pre_spec_candidates, pre_spec_diag = self._get_pre_spec_hints()
        speculative_results = {}
        if pre_spec_actions:
            speculative_results.update(
                self.env.execute_speculative_actions(
                    self.get_speculative_execution_actions(pre_spec_actions),
                    expected_steps=env_steps,
                    expected_epoch=env_epoch,
                )
            )

        try:
            sim_thought, sim_actions = self.generate_thought_actions(
                i,
                sim_running_prompt,
                branch_counts,
                num_actions=constants.guess_num_actions,
                max_retries=constants.max_guess_retries,
            )
        except ValueError as e:
            fallback_actions = pre_spec_actions or pattern_candidates
            if not fallback_actions:
                return {
                    "sim_thought": "Speculative branch failed before producing candidates.",
                    "sim_actions": [],
                    "speculative_results": speculative_results,
                    "call_counts": branch_counts,
                    "gate_open": True,
                    "gate_diag": gate_diag,
                    "pre_spec_diag": pre_spec_diag,
                    "pre_spec_candidates": pre_spec_candidates,
                    "error": str(e),
                }
            sim_thought = "Pattern-matched speculative continuation."
            sim_actions = list(fallback_actions)

        if pre_spec_actions and self.pattern_scheduler is not None:
            sim_actions = self.pattern_scheduler.merge_with_llm_actions(
                pre_spec_actions,
                self._dedupe_actions(sim_actions),
            )
        speculative_exec_actions = self.get_speculative_execution_actions(sim_actions)
        speculative_results = self.env.execute_speculative_actions(
            speculative_exec_actions,
            expected_steps=env_steps,
            expected_epoch=env_epoch,
        )
        return {
            "sim_thought": sim_thought,
            "sim_actions": sim_actions,
            "speculative_results": speculative_results,
            "call_counts": branch_counts,
            "gate_open": True,
            "gate_diag": gate_diag,
            "pre_spec_diag": pre_spec_diag,
            "pre_spec_candidates": pre_spec_candidates,
            "error": None,
        }

    def _plan_speculative_branch(self, normal_hint_candidates=None):
        step_decision = getattr(self, "_current_adaptive_step_decision", None)
        context = SpeculativeStepContext(
            step_index=0,
            env_steps=0,
            env_epoch=0,
            env_snapshot={},
            step_decision=step_decision,
            normal_hint_candidates=list(normal_hint_candidates or []),
        )
        return self.speculative_planner.plan(context).to_legacy_dict()

    def _run_speculative_llm_guess(self, i, sim_running_prompt):
        branch_counts = [0, 0]
        sim_thought, sim_actions = self.generate_thought_actions(
            i,
            sim_running_prompt,
            branch_counts,
            num_actions=constants.guess_num_actions,
            max_retries=constants.max_guess_retries,
        )
        return {
            "sim_thought": sim_thought,
            "sim_actions": sim_actions,
            "call_counts": branch_counts,
            "error": None,
        }

    def webthink(self, idx=None, prompt=None, to_print=True, n=8, simulate=False):
        sample_wall_start = time.perf_counter()
        done = False
        running_prompt = prompt
        question = self.env.reset(idx=idx)
        running_prompt += question + "\n"
        self.env.normal_trajectory_dict["prompt"] = running_prompt
        if self.draft_trace_collector is not None:
            self.draft_trace_collector.start_sample(
                sample_idx=idx,
                question=question,
                sample_dir=join(self.base_traj_path, str(idx)),
            )

        if to_print:
            self.log(f"\n{'='*60}")
            self.log(f"  Question [{idx}]: {question}")
            self.log(f"{'='*60}")

        if simulate:
            sim_running_prompt = running_prompt
            self.env.sim_trajectory_dict["prompt"] = sim_running_prompt
        if self.pattern_scheduler is not None:
            self.pattern_scheduler.reset(question=question)

        n_calls_badcalls = [0, 0]
        latest_obs = ""
        latest_structured_obs = {}
        spec_gate_open_steps = 0
        spec_gate_skipped_steps = 0
        env_promotion_hits = 0
        env_exact_promotion_hits = 0
        env_fuzzy_promotion_hits = 0
        speculative_exec_steps = 0
        speculative_exec_actions = 0
        speculative_timeout_steps = 0
        speculative_tool_submitted_steps = 0
        speculative_tool_submitted_actions = 0
        speculative_tool_ready_steps = 0
        speculative_tool_empty_steps = 0
        spec_candidate_records = 0
        spec_candidate_executed = 0
        spec_candidate_ready = 0
        spec_candidate_matches = 0
        spec_candidate_fuzzy_matches = 0
        spec_candidate_hits = 0
        spec_candidate_fuzzy_hits = 0
        timing_step_wall_time = 0.0
        timing_spec_plan_wall_time = 0.0
        timing_normal_branch_wall_time = 0.0
        timing_spec_pre_wait_wall_time = 0.0
        timing_spec_llm_poll_wall_time = 0.0
        timing_spec_llm_exec_collect_wall_time = 0.0
        timing_normal_env_step_wall_time = 0.0
        timing_normal_env_reported_time = 0.0
        timing_spec_ready_tool_time_sum = 0.0
        timing_spec_hit_tool_time_sum = 0.0
        timing_spec_wasted_ready_tool_time_sum = 0.0
        timing_spec_saved_tool_time_estimate = 0.0
        timing_spec_wasted_tool_time_estimate = 0.0
        spec_monitor_stats = self._new_spec_monitor_stats()
        spec_debug_futures = []
        spec_gate_diagnostics = {
            "matched_rules": 0,
            "filtered_action_type": 0,
            "filtered_non_executable_action": 0,
            "filtered_confidence": 0,
            "qualifying_rules": 0,
            "filtered_empty_arg": 0,
            "filtered_low_information_literal": 0,
            "filtered_arg_length": 0,
            "filtered_literal_arg_length": 0,
            "filtered_repeat_last": 0,
            "filtered_duplicate": 0,
            "filtered_relevance": 0,
            "generated_sibling_candidates": 0,
            "kept_candidates": 0,
            "skipped_no_candidate_steps": 0,
            "arg_gate_disabled": 0,
            "confidence_gate_disabled": 0,
            "action_gate_disabled": 0,
            "relevance_gate_disabled": 0,
            "merged_normal_hint_candidates": 0,
            "adaptive_step_closed": 0,
            "adaptive_step_enter": 0,
            "adaptive_step_top_k": 0,
            "adaptive_step_wait_timeout_ms": 0,
        }

        normal_executor = ThreadPoolExecutor(max_workers=1)
        spec_tool_executor = ThreadPoolExecutor(max_workers=constants.spec_tool_workers)
        spec_llm_executor = ThreadPoolExecutor(max_workers=constants.spec_llm_workers)
        spec_tool_substrate = SnapshotToolExecutionSubstrate(
            self.env,
            spec_tool_executor,
            normalize_actions=self.get_speculative_execution_actions,
        )
        spec_control_plane = SpeculativeControlPlane(
            candidate_generator=self.speculative_planner,
            execution_substrate=spec_tool_substrate,
            promotion_policy=self.promotion_policy,
        )
        try:
            for i in range(1, n):
                step_wall_start = time.perf_counter()
                if to_print:
                    self.log(f"\n--- Step {i}/{n-1} ---")
                pattern_candidates = []
                promoted_candidate = None
                speculative_results = {}
                pattern_hint_candidate_records = []
                if self.normal_use_selector and self.pattern_scheduler is not None:
                    pattern_candidates = self._pattern_hint_candidates()
                    pattern_hint_candidate_records = list(
                        getattr(self, "_latest_pattern_hint_candidates", [])
                    )

                env_steps = getattr(self.env, "steps", 0)
                env_epoch = getattr(self.env, "state_epoch", 0)
                env_snapshot = self.env.build_speculative_snapshot()
                self._current_adaptive_step_decision = self.adaptive_controller.plan_step(
                    step_index=i,
                    history_length=(
                        len(self.pattern_scheduler.state.events)
                        if self.pattern_scheduler is not None
                        else 0
                    ),
                )
                spec_plan = None
                pre_spec_handle = None
                spec_llm_future = None
                llm_exec_futures = []
                pre_exec_actions = []
                if simulate:
                    spec_plan_start = time.perf_counter()
                    spec_context = SpeculativeStepContext(
                        step_index=i,
                        env_steps=env_steps,
                        env_epoch=env_epoch,
                        env_snapshot=env_snapshot,
                        history_length=(
                            len(self.pattern_scheduler.state.events)
                            if self.pattern_scheduler is not None
                            else 0
                        ),
                        step_decision=self._current_adaptive_step_decision,
                        normal_hint_candidates=list(pattern_hint_candidate_records),
                    )
                    spec_plan_obj = spec_control_plane.plan(spec_context)
                    spec_plan = spec_plan_obj.to_legacy_dict()
                    timing_spec_plan_wall_time += time.perf_counter() - spec_plan_start
                    for key, value in spec_plan["gate_diag"].items():
                        spec_gate_diagnostics[key] = spec_gate_diagnostics.get(key, 0) + value
                    for key, value in spec_plan["pre_spec_diag"].items():
                        spec_gate_diagnostics[key] = spec_gate_diagnostics.get(key, 0) + value
                    if spec_plan["gate_open"]:
                        spec_gate_open_steps += 1
                    else:
                        spec_gate_skipped_steps += 1
                    if spec_plan["pre_spec_candidates"] and self.pattern_scheduler is not None:
                        self.pattern_scheduler.remember_active_candidates(
                            spec_plan["pre_spec_candidates"]
                        )
                    if self.pattern_scheduler is not None:
                        filter_monitor_records = self._build_filter_monitor_records(
                            step_index=i,
                            records=getattr(
                                self.pattern_scheduler,
                                "_last_pre_spec_filter_records",
                                [],
                            ),
                        )
                        self._write_spec_monitor_records(filter_monitor_records)
                        for record in filter_monitor_records:
                            self._observe_spec_monitor_record(spec_monitor_stats, record)
                    if spec_plan["enter"]:
                        pre_spec_handle = spec_control_plane.submit(spec_plan_obj, env_snapshot)
                        if pre_spec_handle is not None:
                            pre_exec_actions = pre_spec_handle.actions
                            speculative_tool_submitted_steps += 1
                            speculative_tool_submitted_actions += len(pre_exec_actions)
                            spec_debug_futures.append(
                                (
                                    pre_spec_handle.kind,
                                    pre_spec_handle.future,
                                    pre_spec_handle.submitted_perf,
                                    pre_spec_handle.num_actions,
                                )
                            )
                        if constants.spec_llm_guess_enabled:
                            spec_llm_future = spec_llm_executor.submit(
                                self._run_speculative_llm_guess,
                                i,
                                sim_running_prompt,
                            )
                            spec_debug_futures.append(
                                ("spec_llm", spec_llm_future, time.perf_counter(), 0)
                            )

                            def schedule_llm_spec_exec(
                                future,
                                *,
                                plan=spec_plan,
                                step_snapshot=env_steps,
                                epoch_snapshot=env_epoch,
                                env_snapshot=env_snapshot,
                                output_futures=llm_exec_futures,
                            ):
                                try:
                                    llm_result = future.result()
                                except Exception:
                                    return
                                llm_actions = llm_result["sim_actions"]
                                if plan["pre_spec_actions"] and self.pattern_scheduler is not None:
                                    llm_actions = self.pattern_scheduler.merge_with_llm_actions(
                                        plan["pre_spec_actions"],
                                        self._dedupe_actions(llm_actions),
                                    )
                                tool_future = spec_tool_executor.submit(
                                    self.env.execute_speculative_actions_from_snapshot,
                                    self.get_speculative_execution_actions(llm_actions),
                                    env_snapshot,
                                )
                                debug_actions = self.get_speculative_execution_actions(llm_actions)
                                spec_debug_futures.append(
                                    ("llm_tool", tool_future, time.perf_counter(), len(debug_actions))
                                )
                                output_futures.append((tool_future, llm_result, llm_actions))

                            spec_llm_future.add_done_callback(schedule_llm_spec_exec)

                normal_future = normal_executor.submit(
                    self._run_normal_branch,
                    i,
                    running_prompt,
                    pattern_candidates,
                    latest_obs,
                    latest_structured_obs,
                    question,
                )
                try:
                    normal_branch_wait_start = time.perf_counter()
                    normal_result = normal_future.result()
                    timing_normal_branch_wall_time += time.perf_counter() - normal_branch_wait_start
                except ValueError as e:
                    self.log(f"[ERROR] {e}", save_log=False)
                    continue

                self._add_call_counts(n_calls_badcalls, normal_result["call_counts"])
                thought = normal_result["thought"]
                actions = normal_result["actions"]
                action = normal_result["action"]
                normal_action_type = normal_result["normal_action_type"]
                normal_candidates = normal_result["normal_candidates"]
                normal_commit_perf = time.perf_counter()

                if simulate:
                    sim_thought = "Speculative branch pending at normal-action commit."
                    sim_actions = list(spec_plan["pre_spec_actions"]) if spec_plan else []
                    if pre_spec_handle is not None:
                        pre_spec_results, pre_spec_wait, _ = spec_tool_substrate.collect_ready(
                            pre_spec_handle,
                            spec_plan.get(
                                "wait_timeout",
                                constants.spec_pre_tool_wait_timeout,
                            ),
                        )
                        timing_spec_pre_wait_wall_time += pre_spec_wait
                        if pre_spec_results:
                            speculative_tool_ready_steps += 1
                            speculative_results.update(pre_spec_results)
                        elif pre_spec_handle.done():
                            speculative_tool_empty_steps += 1
                    if spec_llm_future is not None and spec_llm_future.done():
                        spec_llm_poll_start = time.perf_counter()
                        try:
                            llm_result = spec_llm_future.result()
                            self._add_call_counts(n_calls_badcalls, llm_result["call_counts"])
                            sim_thought = llm_result["sim_thought"]
                            sim_actions = llm_result["sim_actions"]
                            if spec_plan and spec_plan["pre_spec_actions"] and self.pattern_scheduler is not None:
                                sim_actions = self.pattern_scheduler.merge_with_llm_actions(
                                    spec_plan["pre_spec_actions"],
                                    self._dedupe_actions(sim_actions),
                                )
                        except TimeoutError:
                            speculative_timeout_steps += 1
                        except ValueError as e:
                            self.log(f"[WARN] Speculative LLM guess failed: {e}", save_log=False)
                        timing_spec_llm_poll_wall_time += time.perf_counter() - spec_llm_poll_start
                    llm_exec_ready = False
                    llm_exec_collect_start = time.perf_counter()
                    for llm_exec_future, _, llm_actions in list(llm_exec_futures):
                        if llm_exec_future.done():
                            speculative_results.update(llm_exec_future.result())
                            sim_actions = llm_actions
                            llm_exec_ready = True
                    timing_spec_llm_exec_collect_wall_time += (
                        time.perf_counter() - llm_exec_collect_start
                    )
                    if spec_plan and spec_plan["enter"] and not llm_exec_ready:
                        speculative_timeout_steps += 1
                    if speculative_results:
                        speculative_exec_steps += 1
                        speculative_exec_actions += len(speculative_results)
                    sim_running_prompt = running_prompt

                # Normal trajectory
                authoritative_action = self.action_lowercase(action)
                normal_env_step_start = time.perf_counter()
                obs, r, done, info, normal_traj_time_taken = self.step(self.env, authoritative_action)
                timing_normal_env_step_wall_time += time.perf_counter() - normal_env_step_start
                timing_normal_env_reported_time += normal_traj_time_taken
                structured_obs = info.get("observation_structured", {})
                obs = obs.replace('\\n', '')
                self.env.update_traj_dict_records(
                    thought,
                    action,
                    obs,
                    normal_traj_time_taken,
                    False,
                    observation_structured=structured_obs,
                )
                next_step_string = PromptTemplates.NEXT_STEP_PROMPT.format(
                    i=i,
                    thought=thought,
                    action=action,
                    obs=self.format_observation_for_prompt(obs, structured_obs),
                )
                running_prompt += next_step_string
                latest_obs = obs
                latest_structured_obs = structured_obs
                if info.get("speculative_promotion"):
                    env_promotion_hits += 1
                    if info.get("speculative_promotion_match_type") == "fuzzy":
                        env_fuzzy_promotion_hits += 1
                    else:
                        env_exact_promotion_hits += 1
                if simulate and spec_plan is not None:
                    candidate_records = self._build_spec_candidate_records(
                        step_index=i,
                        candidates=spec_plan.get("pre_spec_candidates", []),
                        executed_actions=pre_exec_actions,
                        ready_results=speculative_results,
                        authoritative_action=authoritative_action,
                        normal_tool_time=normal_traj_time_taken,
                        normal_commit_perf=normal_commit_perf,
                        env_info=info,
                    )
                    if candidate_records:
                        self._write_spec_candidate_records(candidate_records)
                        self._write_spec_monitor_records(candidate_records)
                    for record in candidate_records:
                        self._observe_spec_monitor_record(spec_monitor_stats, record)
                    for record in candidate_records:
                        tool_time = record.get("tool_time") or 0.0
                        if record.get("ready_at_commit"):
                            timing_spec_ready_tool_time_sum += tool_time
                        if record.get("hit"):
                            timing_spec_hit_tool_time_sum += tool_time
                            timing_spec_saved_tool_time_estimate += tool_time
                        elif record.get("ready_at_commit") and record.get("executed"):
                            timing_spec_wasted_ready_tool_time_sum += tool_time
                            timing_spec_wasted_tool_time_estimate += tool_time
                    spec_candidate_records += len(candidate_records)
                    spec_candidate_executed += sum(
                        1 for record in candidate_records if record.get("executed")
                    )
                    spec_candidate_ready += sum(
                        1 for record in candidate_records if record.get("ready_at_commit")
                    )
                    spec_candidate_matches += sum(
                        1 for record in candidate_records if record.get("candidate_match")
                    )
                    spec_candidate_fuzzy_matches += sum(
                        1 for record in candidate_records if record.get("fuzzy_match")
                    )
                    spec_candidate_hits += sum(
                        1 for record in candidate_records if record.get("hit")
                    )
                    spec_candidate_fuzzy_hits += sum(
                        1
                        for record in candidate_records
                        if record.get("hit") and record.get("fuzzy_match")
                    )
                    if self.pattern_scheduler is not None:
                        self.pattern_scheduler.observe_spec_outcomes(candidate_records)
                    self.adaptive_controller.observe_step(candidate_records)
                if to_print:
                    self.log(f"  [Normal]  Thought: {thought}")
                    self.log(f"            Action:  {action}")
                    if normal_action_type is not None:
                        self.log(f"            ActionType: {normal_action_type}")
                    if normal_candidates:
                        self.log(f"            Candidates: {normal_candidates}")
                    self.log(f"            Obs:     {obs[:200]}{'...' if len(obs) > 200 else ''}")
                    self.log(f"            Time:    {normal_traj_time_taken:.3f}s")
                    if pattern_candidates:
                        self.log(f"  [Pattern] Candidates: {pattern_candidates}")
                    if speculative_results:
                        self.log(f"  [SpecExec] Executed: {list(speculative_results.keys())}")
                    if info.get("speculative_promotion"):
                        self.log("            Promotion: env speculative cache hit")

                if simulate:
                    if sim_actions:
                        sim_result, _, _, _ = self._find_ready_result(
                            {
                                self._cache_action_key(key): value
                                for key, value in speculative_results.items()
                            },
                            self._cache_action_key(authoritative_action),
                        )
                        if sim_result is not None:
                            sim_obs = sim_result["obs"]
                            sim_r = r
                            sim_done = done
                            sim_info = info
                            sim_traj_time_taken = sim_result["time"]
                        else:
                            sim_obs, sim_r, sim_done, sim_info, sim_traj_time_taken = self.step(
                                self.env, authoritative_action, simulate=True
                            )
                        sim_structured_obs = sim_info.get("observation_structured", {})
                        sim_obs = sim_obs.replace('\n', '')
                    else:
                        sim_obs = ""
                        sim_r = r
                        sim_done = done
                        sim_info = {"observation_structured": {}, "speculative_gated": True}
                        sim_traj_time_taken = 0.0
                        sim_structured_obs = {}
                    self.env.update_traj_dict_records(
                        sim_thought,
                        sim_actions,
                        sim_obs,
                        sim_traj_time_taken,
                        True,
                        observation_structured=sim_structured_obs,
                    )
                    next_sim_step_string = PromptTemplates.NEXT_STEP_PROMPT.format(
                        i=i,
                        thought=thought,
                        action=action,
                        obs=self.format_observation_for_prompt(sim_obs, sim_structured_obs),
                    )
                    sim_hint = self.build_sim_hint(i, sim_actions, sim_obs, sim_structured_obs)
                    if to_print:
                        self.log(f"  [Sim]     Thought: {sim_thought}")
                        self.log(f"            Actions: {sim_actions}")
                        self.log(f"            Obs:     {sim_obs[:200]}{'...' if len(sim_obs) > 200 else ''}")
                        self.log(f"            Time:    {sim_traj_time_taken:.3f}s")
                    sim_running_prompt += next_sim_step_string
                    if sim_hint:
                        running_prompt += sim_hint
                if self.pattern_scheduler is not None:
                    promoted_candidate = self.pattern_scheduler.promote(action)
                    self.pattern_scheduler.observe_authoritative(action, obs, done)
                    if to_print and promoted_candidate is not None:
                        self.log(
                            f"            Promotion: {promoted_candidate['action']} "
                            f"(p={promoted_candidate['confidence']:.2f})"
                        )

                timing_step_wall_time += time.perf_counter() - step_wall_start
                if done:
                    break
        finally:
            normal_executor.shutdown(wait=False, cancel_futures=True)
            spec_tool_executor.shutdown(wait=False, cancel_futures=True)
            spec_llm_executor.shutdown(wait=False, cancel_futures=True)

        spec_future_total = len(spec_debug_futures)
        spec_future_done_at_sample_end = sum(1 for _, future, _, _ in spec_debug_futures if future.done())
        spec_future_pending_at_sample_end = spec_future_total - spec_future_done_at_sample_end
        spec_future_pending_actions_at_sample_end = sum(
            num_actions
            for _, future, _, num_actions in spec_debug_futures
            if not future.done()
        )

        if not done:
            obs, r, done, info, time_taken = self.step(self.env, "finish[]")
        if to_print:
            self.log(f"\n  Result: em={info.get('em', 'N/A')}  f1={info.get('f1', 'N/A')}")
        if self.pattern_scheduler is not None:
            info["pattern_stats"] = self.pattern_scheduler.get_stats()
        sample_wall_time = time.perf_counter() - sample_wall_start
        info["spec_gate_stats"] = {
            "open_steps": spec_gate_open_steps,
            "skipped_steps": spec_gate_skipped_steps,
            "gate_enabled": bool(constants.pattern_pre_spec_gate),
            "diagnostics": spec_gate_diagnostics,
        }
        info["spec_execution_stats"] = {
            "mode": self.spec_execution_mode,
            "env_promotion_hits": env_promotion_hits,
            "env_exact_promotion_hits": env_exact_promotion_hits,
            "env_fuzzy_promotion_hits": env_fuzzy_promotion_hits,
            "exec_steps": speculative_exec_steps,
            "exec_actions": speculative_exec_actions,
            "timeout_steps": speculative_timeout_steps,
            "llm_guess_enabled": constants.spec_llm_guess_enabled,
            "tool_submitted_steps": speculative_tool_submitted_steps,
            "tool_submitted_actions": speculative_tool_submitted_actions,
            "tool_ready_steps": speculative_tool_ready_steps,
            "tool_empty_steps": speculative_tool_empty_steps,
            "candidate_records": spec_candidate_records,
            "candidate_executed": spec_candidate_executed,
            "candidate_ready": spec_candidate_ready,
            "candidate_matches": spec_candidate_matches,
            "candidate_fuzzy_matches": spec_candidate_fuzzy_matches,
            "candidate_hits": spec_candidate_hits,
            "candidate_fuzzy_hits": spec_candidate_fuzzy_hits,
        }
        info["spec_monitor_stats"] = spec_monitor_stats
        info["adaptive_controller_stats"] = self.adaptive_controller.snapshot()
        info["timing_debug_stats"] = {
            "sample_wall_time": sample_wall_time,
            "step_wall_time": timing_step_wall_time,
            "spec_plan_wall_time": timing_spec_plan_wall_time,
            "normal_branch_wall_time": timing_normal_branch_wall_time,
            "normal_env_step_wall_time": timing_normal_env_step_wall_time,
            "normal_env_reported_time": timing_normal_env_reported_time,
            "spec_pre_wait_wall_time": timing_spec_pre_wait_wall_time,
            "spec_llm_poll_wall_time": timing_spec_llm_poll_wall_time,
            "spec_llm_exec_collect_wall_time": timing_spec_llm_exec_collect_wall_time,
            "spec_wait_wall_time": (
                timing_spec_pre_wait_wall_time
                + timing_spec_llm_poll_wall_time
                + timing_spec_llm_exec_collect_wall_time
            ),
            "spec_ready_tool_time_sum": timing_spec_ready_tool_time_sum,
            "spec_hit_tool_time_sum": timing_spec_hit_tool_time_sum,
            "spec_wasted_ready_tool_time_sum": timing_spec_wasted_ready_tool_time_sum,
            "spec_saved_tool_time_estimate": timing_spec_saved_tool_time_estimate,
            "spec_wasted_tool_time_estimate": timing_spec_wasted_tool_time_estimate,
            "spec_net_tool_time_estimate": (
                timing_spec_saved_tool_time_estimate
                - timing_spec_wasted_tool_time_estimate
            ),
            "spec_future_total": spec_future_total,
            "spec_future_done_at_sample_end": spec_future_done_at_sample_end,
            "spec_future_pending_at_sample_end": spec_future_pending_at_sample_end,
            "spec_future_pending_actions_at_sample_end": spec_future_pending_actions_at_sample_end,
        }
        info.update({'n_calls': n_calls_badcalls[0], 'n_badcalls': n_calls_badcalls[1], 'traj': running_prompt})
        if self.draft_trace_collector is not None:
            self.draft_trace_collector.finish_sample(
                result_info={
                    "em": info.get("em"),
                    "f1": info.get("f1"),
                    "answer": info.get("answer"),
                    "n_calls": info.get("n_calls"),
                    "n_badcalls": info.get("n_badcalls"),
                }
            )
        return info

    def _record_draft_call(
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
        if self.draft_trace_collector is None:
            return
        with self._draft_trace_lock:
            self.draft_trace_collector.record_call(
                prompt_kind=prompt_kind,
                prompt_text=prompt_text,
                response_text=response_text,
                success=success,
                step_index=step_index,
                include_in_dataset=include_in_dataset,
                metadata=metadata,
            )

    def build_sim_hint(self, step_index, sim_actions, sim_obs, sim_structured_obs):
        if not sim_obs and not sim_actions:
            return ""
        observation_preview = self._compact_text(sim_obs, 220)
        actions_preview = ", ".join(sim_actions[:3]) if sim_actions else ""
        result_type = ""
        if isinstance(sim_structured_obs, dict):
            result_type = sim_structured_obs.get("result_type") or ""
        return (
            f"\nSpeculativeHint {step_index}: Candidate speculative actions were [{actions_preview}]. "
            f"Speculative observation type={result_type or 'unknown'} preview={observation_preview}\n"
        )

    def _maybe_rewrite_action_from_recent_miss(self, action, latest_structured_observation):
        action_name, action_arg = self._split_action(action)
        if action_name != "Search" or not isinstance(latest_structured_observation, dict):
            return action
        if latest_structured_observation.get("result_type") != "search_miss":
            return action
        similar_titles = latest_structured_observation.get("similar_titles", []) or []
        for title in similar_titles[:5]:
            if self._normalize_entity_key(title) == self._normalize_entity_key(action_arg):
                return f"Search[{title}]"
        return action

    def _maybe_redirect_finish_action(
        self,
        question,
        action,
        candidate_entries,
        llm_actions,
        latest_observation,
        latest_structured_observation,
        step_index,
    ):
        action_name, answer = self._split_action(action)
        if action_name != "Finish":
            return action
        validation = self._validate_finish_answer(
            question,
            answer,
            latest_observation,
            latest_structured_observation,
        )
        if validation["ok"]:
            return action
        fallback = self._choose_non_finish_fallback(candidate_entries, llm_actions)
        if fallback:
            self.log(
                f"  [FinishGuard] Step {step_index}: rejected Finish[{answer}] because {validation['reason']}; "
                f"fallback -> {fallback}",
                save_log=False,
            )
            return fallback
        return action

    def _validate_finish_answer(self, question, answer, latest_observation, latest_structured_observation):
        normalized_question = self._normalize_text(question)
        normalized_answer = self._normalize_text(answer)
        observation_text = latest_observation or ""
        normalized_observation = self._normalize_text(observation_text)
        answer_tokens = self._tokenize(answer)
        if not normalized_answer:
            return {"ok": False, "reason": "empty answer"}

        year_question = bool(re.search(r"\b(in|what|which)\s+year\b|\bwhat year was\b", normalized_question))
        if year_question:
            if not re.search(r"\b(1[0-9]{3}|20[0-9]{2}|2100)\b", answer):
                return {"ok": False, "reason": "year question needs a 4-digit year"}
            if answer not in observation_text and answer not in normalized_observation:
                return {"ok": False, "reason": "year answer not supported by current observation"}
            return {"ok": True, "reason": None}

        current_term_question = (
            ("what term" in normalized_question or "which term" in normalized_question)
            and "serving" in normalized_question
        )
        if current_term_question:
            has_specific_term = bool(re.search(r"\b(1[0-9]{3}|20[0-9]{2}|2100)\b", answer))
            has_ordinal_term = bool(re.search(r"\b(first|second|third|fourth|fifth|\d+(?:st|nd|rd|th))\b", normalized_answer))
            generic_term_phrase = "term" in normalized_answer and not (has_specific_term or has_ordinal_term)
            if generic_term_phrase or normalized_answer in {"four years", "four year term", "four-year term"}:
                return {"ok": False, "reason": "question asks for the current term, not only term length"}

        who_question = normalized_question.startswith("who ")
        where_question = normalized_question.startswith("where ") or "what city" in normalized_question
        if who_question and re.fullmatch(r"(1[0-9]{3}|20[0-9]{2}|2100)", answer.strip()):
            return {"ok": False, "reason": "who question cannot be answered by a bare year"}
        if where_question and re.search(r"\bterm\b", normalized_answer):
            return {"ok": False, "reason": "location question cannot be answered by a term phrase"}

        if latest_structured_observation.get("result_type") == "lookup_hit":
            if answer_tokens and not any(token in normalized_observation for token in set(answer_tokens)):
                return {"ok": False, "reason": "finish answer not supported by lookup result"}

        return {"ok": True, "reason": None}

    @staticmethod
    def _choose_non_finish_fallback(candidate_entries, llm_actions):
        for entry in candidate_entries or []:
            action = entry.get("action")
            if action and not action.lower().startswith("finish["):
                return action
        for action in llm_actions or []:
            if action and not action.lower().startswith("finish["):
                return action
        return None

    @staticmethod
    def _split_action(action):
        if not action or "[" not in action or not action.endswith("]"):
            return None, None
        index = action.find("[")
        return action[:index].strip().capitalize(), action[index + 1:-1].strip()

    @staticmethod
    def _compact_text(text, limit):
        raw = str(text or "").replace("\n", " ").strip()
        raw = re.sub(r"\s+", " ", raw)
        if len(raw) <= limit:
            return raw
        return raw[:limit].rstrip() + "..."

    @staticmethod
    def _tokenize(text):
        return re.findall(r"[a-z0-9]+", str(text or "").lower())

    @classmethod
    def _normalize_text(cls, text):
        return " ".join(cls._tokenize(text))

    @classmethod
    def _normalize_entity_key(cls, text):
        normalized = cls._normalize_text(text)
        translation = str.maketrans("", "", string.punctuation)
        return normalized.translate(translation).strip()

    def run(self, webthink_simulate=False, skip_done=False, indices=None, split_label=None):
        if indices is None:
            idxs = list(range(self._dataset_size()))
            random.Random(constants.random_seed).shuffle(idxs)
            selected_indices = idxs[:constants.n_samples_to_run]
        else:
            selected_indices = list(indices)

        webthink_examples = Utils.read_json(
            join(constants.prompts_folder, constants.prompt_file)
        ).get('webthink_simple6')
        webthink_prompt = Utils.join_prompt(
            PromptTemplates.REACT_INSTRUCTION, webthink_examples, PromptTemplates.PROMPT_INSTRUCTION
        )

        rewards = []
        infos = []
        old_time = time.time()

        for i in selected_indices:
            self.current_index = i
            current_dir_path = join(self.base_traj_path, str(self.current_index))

            log_path = join(current_dir_path, "log.txt")
            if skip_done:
                if os.path.exists(log_path):
                    self.log(f"[SKIP] Index {i} already done", save_log=False)
                    continue

            Utils.delete_file(log_path)

            try:
                info = self.webthink(
                    i, prompt=webthink_prompt, to_print=True,
                    n=constants.n_steps_to_run, simulate=webthink_simulate,
                )

            except ZeroDivisionError:
                self.log("[ERROR] ZeroDivisionError, skipping sample", save_log=False)
                Utils.delete_dir(current_dir_path, nested=True)
                continue

            except Exception as e:
                error_type = self.llm.classify_error(e)
                if error_type == "client":
                    self.log(
                        f"[ERROR] Client error, sleeping {constants.client_error_sleep_time}s: {e}",
                        save_log=False,
                    )
                    Utils.delete_dir(current_dir_path, nested=True)
                    time.sleep(constants.client_error_sleep_time)
                    continue
                if error_type == "server":
                    self.log(
                        f"[ERROR] Server error, sleeping {constants.server_error_sleep_time}s: {e}",
                        save_log=False,
                    )
                    Utils.delete_dir(current_dir_path, nested=True)
                    time.sleep(constants.server_error_sleep_time)
                    continue
                Utils.delete_dir(current_dir_path, nested=True)
                raise e

            rewards.append(info['em'])
            infos.append(info)

            avg_reward = sum(rewards) / len(rewards)
            avg_time = (time.time() - old_time) / len(rewards)
            self.log(
                f"\n  [Progress] {len(rewards)} samples done | "
                f"Total reward: {sum(rewards)} | "
                f"Avg reward: {avg_reward:.4f} | "
                f"Avg time/sample: {avg_time:.1f}s"
            )

            normal_observations_dict = self.env.normal_trajectory_dict
            sim_observations_dict = self.env.sim_trajectory_dict
            Utils.save_json(normal_observations_dict, join(current_dir_path, "normalobs.json"))
            Utils.save_json(sim_observations_dict, join(current_dir_path, "simobs.json"))
            try:
                metric_dict = Metrics.get_action_metrics(
                    normal_observations_dict, sim_observations_dict, sparse=False
                )
            except ZeroDivisionError:
                self.log("[WARN] ZeroDivisionError in metrics, skipping this sample", save_log=False)
                Utils.delete_dir(current_dir_path, nested=True)
                continue
            self.log(f"  [Metrics]  idx={self.current_index}  {metric_dict}", save_log=False)
            Utils.save_json(metric_dict, join(current_dir_path, "metrics.json"))

        self.env.write()
        summary = {
            "run_tag": self.run_tag,
            "model_name": self.model_name,
            "guess_model_name": self.guess_model_name,
            "output_tag": self.output_tag,
            "hotpot_split": self.hotpot_split,
            "index_split_label": split_label or "unspecified",
            "num_requested_indices": len(selected_indices),
            "requested_indices": list(selected_indices),
            "simulate_enabled": webthink_simulate,
            "normal_policy_mode": self.normal_policy_mode,
            "normal_use_selector": self.normal_use_selector,
            "spec_execution_mode": self.spec_execution_mode,
            "structured_observation_mode": self.structured_observation_mode,
            "num_completed": len(rewards),
            "total_reward": sum(rewards),
            "avg_reward": (sum(rewards) / len(rewards)) if rewards else 0,
            "avg_time_per_sample": ((time.time() - old_time) / len(rewards)) if rewards else None,
        }
        if infos:
            promotion_hits = 0
            selector_enabled = None
            selection_mode = None
            spec_gate_open_steps = 0
            spec_gate_skipped_steps = 0
            env_promotion_hits = 0
            env_exact_promotion_hits = 0
            env_fuzzy_promotion_hits = 0
            spec_exec_steps = 0
            spec_exec_actions = 0
            spec_timeout_steps = 0
            spec_tool_submitted_steps = 0
            spec_tool_submitted_actions = 0
            spec_tool_ready_steps = 0
            spec_tool_empty_steps = 0
            spec_candidate_records = 0
            spec_candidate_executed = 0
            spec_candidate_ready = 0
            spec_candidate_matches = 0
            spec_candidate_fuzzy_matches = 0
            spec_candidate_hits = 0
            spec_candidate_fuzzy_hits = 0
            timing_debug_totals = {}
            spec_monitor_stats = self._new_spec_monitor_stats()
            adaptive_controller_stats = {}
            spec_gate_diagnostics = {
                "matched_rules": 0,
                "filtered_action_type": 0,
                "filtered_non_executable_action": 0,
                "filtered_confidence": 0,
                "qualifying_rules": 0,
                "filtered_empty_arg": 0,
                "filtered_low_information_literal": 0,
                "filtered_arg_length": 0,
                "filtered_literal_arg_length": 0,
                "filtered_repeat_last": 0,
                "filtered_duplicate": 0,
                "filtered_relevance": 0,
                "generated_sibling_candidates": 0,
                "kept_candidates": 0,
                "skipped_no_candidate_steps": 0,
                "arg_gate_disabled": 0,
                "confidence_gate_disabled": 0,
                "action_gate_disabled": 0,
                "relevance_gate_disabled": 0,
                "merged_normal_hint_candidates": 0,
                "adaptive_step_closed": 0,
                "adaptive_step_enter": 0,
                "adaptive_step_top_k": 0,
                "adaptive_step_wait_timeout_ms": 0,
            }
            for info in infos:
                pattern_stats = info.get("pattern_stats")
                if not pattern_stats:
                    pattern_stats = {}
                promotion_hits += pattern_stats.get("promotion_hits", 0)
                selector_enabled = pattern_stats.get("selector_enabled", selector_enabled)
                selection_mode = pattern_stats.get("selection_mode", selection_mode)
                gate_stats = info.get("spec_gate_stats") or {}
                spec_gate_open_steps += gate_stats.get("open_steps", 0)
                spec_gate_skipped_steps += gate_stats.get("skipped_steps", 0)
                for key, value in (gate_stats.get("diagnostics") or {}).items():
                    spec_gate_diagnostics[key] = spec_gate_diagnostics.get(key, 0) + value
                exec_stats = info.get("spec_execution_stats") or {}
                env_promotion_hits += exec_stats.get("env_promotion_hits", 0)
                env_exact_promotion_hits += exec_stats.get("env_exact_promotion_hits", 0)
                env_fuzzy_promotion_hits += exec_stats.get("env_fuzzy_promotion_hits", 0)
                spec_exec_steps += exec_stats.get("exec_steps", 0)
                spec_exec_actions += exec_stats.get("exec_actions", 0)
                spec_timeout_steps += exec_stats.get("timeout_steps", 0)
                spec_tool_submitted_steps += exec_stats.get("tool_submitted_steps", 0)
                spec_tool_submitted_actions += exec_stats.get("tool_submitted_actions", 0)
                spec_tool_ready_steps += exec_stats.get("tool_ready_steps", 0)
                spec_tool_empty_steps += exec_stats.get("tool_empty_steps", 0)
                spec_candidate_records += exec_stats.get("candidate_records", 0)
                spec_candidate_executed += exec_stats.get("candidate_executed", 0)
                spec_candidate_ready += exec_stats.get("candidate_ready", 0)
                spec_candidate_matches += exec_stats.get("candidate_matches", 0)
                spec_candidate_fuzzy_matches += exec_stats.get("candidate_fuzzy_matches", 0)
                spec_candidate_hits += exec_stats.get("candidate_hits", 0)
                spec_candidate_fuzzy_hits += exec_stats.get("candidate_fuzzy_hits", 0)
                for key, value in (info.get("timing_debug_stats") or {}).items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        timing_debug_totals[key] = timing_debug_totals.get(key, 0.0) + value
                self._merge_spec_monitor_stats(
                    spec_monitor_stats,
                    info.get("spec_monitor_stats") or {},
                )
                if info.get("adaptive_controller_stats"):
                    adaptive_controller_stats = info.get("adaptive_controller_stats")
            summary["promotion_hits"] = promotion_hits
            summary["env_promotion_hits"] = env_promotion_hits
            summary["env_exact_promotion_hits"] = env_exact_promotion_hits
            summary["env_fuzzy_promotion_hits"] = env_fuzzy_promotion_hits
            summary["spec_exec_steps"] = spec_exec_steps
            summary["spec_exec_actions"] = spec_exec_actions
            summary["spec_timeout_steps"] = spec_timeout_steps
            summary["spec_tool_submitted_steps"] = spec_tool_submitted_steps
            summary["spec_tool_submitted_actions"] = spec_tool_submitted_actions
            summary["spec_tool_ready_steps"] = spec_tool_ready_steps
            summary["spec_tool_empty_steps"] = spec_tool_empty_steps
            summary["spec_candidate_records"] = spec_candidate_records
            summary["spec_candidate_executed"] = spec_candidate_executed
            summary["spec_candidate_ready"] = spec_candidate_ready
            summary["spec_candidate_matches"] = spec_candidate_matches
            summary["spec_candidate_fuzzy_matches"] = spec_candidate_fuzzy_matches
            summary["spec_candidate_hits"] = spec_candidate_hits
            summary["spec_candidate_fuzzy_hits"] = spec_candidate_fuzzy_hits
            summary["spec_candidate_match_rate"] = (
                spec_candidate_matches / spec_candidate_records
                if spec_candidate_records
                else 0
            )
            summary["spec_candidate_hit_rate"] = (
                spec_candidate_hits / spec_candidate_records
                if spec_candidate_records
                else 0
            )
            summary["spec_candidate_ready_rate"] = (
                spec_candidate_ready / spec_candidate_executed
                if spec_candidate_executed
                else 0
            )
            summary["timing_debug_totals"] = timing_debug_totals
            summary["timing_debug_avg_per_sample"] = {
                key: value / len(infos)
                for key, value in timing_debug_totals.items()
            } if infos else {}
            summary["selector_enabled"] = selector_enabled
            summary["selection_mode"] = selection_mode
            summary["spec_gate_enabled"] = bool(constants.pattern_pre_spec_gate)
            summary["spec_gate_open_steps"] = spec_gate_open_steps
            summary["spec_gate_skipped_steps"] = spec_gate_skipped_steps
            summary["spec_gate_diagnostics"] = spec_gate_diagnostics
            summary["spec_monitor_stats"] = self._finalize_spec_monitor_stats(spec_monitor_stats)
            summary["adaptive_controller_stats"] = adaptive_controller_stats
            if constants.spec_adaptive_experiment_tuner_enabled:
                summary["adaptive_tuner_recommendation"] = (
                    self.adaptive_controller.recommend(summary)
                )
        if self.draft_trace_collector is not None:
            draft_manifest = self.draft_trace_collector.build_manifest(summary)
            summary["draft_manifest_path"] = self.draft_trace_collector.manifest_path
            summary["draft_dataset_path"] = draft_manifest.get("train_dataset_path")
            summary["draft_dataset_examples"] = draft_manifest.get("dataset_examples", 0)
            summary["draft_action_dataset_path"] = draft_manifest.get("action_dataset_path")
            summary["draft_action_dataset_examples"] = draft_manifest.get("action_dataset_examples", 0)
            summary["draft_toolcall_dataset_path"] = draft_manifest.get("toolcall_dataset_path")
            summary["draft_toolcall_dataset_examples"] = draft_manifest.get("toolcall_dataset_examples", 0)
        Utils.save_json(summary, join(self.base_traj_path, "run_summary.json"))
        return summary
