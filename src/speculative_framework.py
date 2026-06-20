from __future__ import annotations

import time
from dataclasses import dataclass, field
from concurrent.futures import TimeoutError
from typing import Callable, Iterable

from . import constants


class CandidateGenerator:
    """Interface for lightweight patterns, normal hints, LLM guesses, or branch beams."""

    def generate(self, context: "SpeculativeStepContext"):
        raise NotImplementedError


class ExecutionSubstrate:
    """Interface for running speculation on cache, snapshots, forked envs, or real tools."""

    def submit(self, actions, snapshot):
        raise NotImplementedError

    @staticmethod
    def collect_ready(handle, timeout):
        raise NotImplementedError


class PromotionPolicy:
    """Interface for deciding whether a committed action can consume speculative work."""

    def find_ready_result(self, ready_results, action_key):
        raise NotImplementedError


@dataclass
class SpeculativeStepContext:
    """Runtime state visible to the speculative control plane at one agent step."""

    step_index: int
    env_steps: int
    env_epoch: int
    env_snapshot: dict
    history_length: int = 0
    step_decision: object | None = None
    normal_hint_candidates: list[dict] = field(default_factory=list)


@dataclass
class SpeculativePlan:
    """A shallow, lightweight speculation plan.

    The same shape can later represent heavier B-PASTE-like branch plans by
    replacing `pre_spec_candidates` with subgraph nodes while keeping the
    execution and promotion interfaces stable.
    """

    enter: bool
    gate_open: bool
    gate_diag: dict
    pre_spec_actions: list[str]
    pre_spec_candidates: list[dict]
    pre_spec_diag: dict
    wait_timeout: float
    step_decision: dict | None = None

    def to_legacy_dict(self):
        return {
            "enter": self.enter,
            "gate_open": self.gate_open,
            "gate_diag": self.gate_diag,
            "pre_spec_actions": list(self.pre_spec_actions),
            "pre_spec_candidates": list(self.pre_spec_candidates),
            "pre_spec_diag": dict(self.pre_spec_diag),
            "wait_timeout": self.wait_timeout,
            "step_decision": self.step_decision,
        }


@dataclass
class SpeculativeFuture:
    kind: str
    future: object
    submitted_perf: float
    num_actions: int
    actions: list[str] = field(default_factory=list)

    def done(self):
        return bool(self.future.done())


class PatternSpeculativePlanner(CandidateGenerator):
    """Compatibility adapter around the existing dynamic pattern scheduler."""

    def __init__(
        self,
        scheduler_getter: Callable[[], object | None],
        *,
        dedupe_actions: Callable[[Iterable[str]], list[str]],
        is_executable_action: Callable[[str], bool],
    ):
        self._scheduler_getter = scheduler_getter
        self._dedupe_actions = dedupe_actions
        self._is_executable_action = is_executable_action

    def plan(self, context: SpeculativeStepContext) -> SpeculativePlan:
        step_decision = context.step_decision
        if step_decision is not None and not step_decision.enter:
            return SpeculativePlan(
                enter=False,
                gate_open=False,
                gate_diag={"adaptive_step_closed": 1},
                pre_spec_actions=[],
                pre_spec_candidates=[],
                pre_spec_diag={
                    "skipped_no_candidate_steps": 1,
                    "adaptive_step_enter": 0,
                    "adaptive_step_top_k": step_decision.max_candidates,
                    "adaptive_step_wait_timeout_ms": int(step_decision.wait_timeout * 1000),
                },
                wait_timeout=step_decision.wait_timeout,
                step_decision=dict(step_decision.__dict__),
            )

        gate_open, gate_diag, _ = self.should_open(context)
        scheduler = self._scheduler_getter()
        use_pattern_gate = bool(constants.pattern_pre_spec_gate and scheduler is not None)
        enter_speculative_branch = (not use_pattern_gate) or gate_open
        wait_timeout = (
            step_decision.wait_timeout
            if step_decision is not None
            else constants.spec_pre_tool_wait_timeout
        )
        step_decision_payload = (
            dict(step_decision.__dict__) if step_decision is not None else None
        )
        if not enter_speculative_branch:
            return SpeculativePlan(
                enter=False,
                gate_open=False,
                gate_diag=gate_diag,
                pre_spec_actions=[],
                pre_spec_candidates=[],
                pre_spec_diag={"skipped_no_candidate_steps": 1},
                wait_timeout=wait_timeout,
                step_decision=step_decision_payload,
            )

        pre_spec_actions, pre_spec_candidates, pre_spec_diag = self.pre_spec_hints(
            context.normal_hint_candidates,
            step_decision=step_decision,
        )
        if not pre_spec_actions and not constants.spec_llm_guess_enabled:
            pre_spec_diag = dict(pre_spec_diag)
            pre_spec_diag["skipped_no_candidate_steps"] = (
                pre_spec_diag.get("skipped_no_candidate_steps", 0) + 1
            )
            return SpeculativePlan(
                enter=False,
                gate_open=True,
                gate_diag=gate_diag,
                pre_spec_actions=[],
                pre_spec_candidates=[],
                pre_spec_diag=pre_spec_diag,
                wait_timeout=wait_timeout,
                step_decision=step_decision_payload,
            )

        return SpeculativePlan(
            enter=True,
            gate_open=True,
            gate_diag=gate_diag,
            pre_spec_actions=pre_spec_actions,
            pre_spec_candidates=pre_spec_candidates,
            pre_spec_diag=pre_spec_diag,
            wait_timeout=wait_timeout,
            step_decision=step_decision_payload,
        )

    def generate(self, context: SpeculativeStepContext):
        return self.plan(context)

    def should_open(self, context: SpeculativeStepContext):
        scheduler = self._scheduler_getter()
        step_decision = context.step_decision
        allowed_actions = (
            step_decision.allowed_action_names
            if step_decision is not None
            else constants.pattern_pre_spec_allowed_actions
        )
        if scheduler is None or not constants.pattern_pre_spec_gate:
            return True, {
                "matched_rules": 0,
                "filtered_action_type": 0,
                "filtered_non_executable_action": 0,
                "filtered_confidence": 0,
                "qualifying_rules": 0,
                "arg_gate_disabled": int(not constants.pattern_pre_spec_arg_gate),
                "confidence_gate_disabled": int(not constants.pattern_pre_spec_confidence_gate),
                "action_gate_disabled": int(not constants.pattern_pre_spec_action_gate),
                "relevance_gate_disabled": int(not constants.pattern_pre_spec_relevance_gate),
                "merged_normal_hint_candidates": 0,
            }, []
        return scheduler.should_open_speculative_branch(
            min_confidence=max(
                constants.pattern_scheduler_min_confidence,
                constants.pattern_pre_spec_min_confidence,
            ),
            allowed_action_names=allowed_actions,
            apply_confidence_gate=constants.pattern_pre_spec_confidence_gate,
            apply_action_gate=constants.pattern_pre_spec_action_gate,
        )

    def pre_spec_hints(self, normal_hint_candidates=None, *, step_decision=None):
        candidates, diagnostics = self.pattern_candidates(step_decision=step_decision)
        merged_hints = 0
        if constants.pattern_pre_spec_include_normal_hints:
            scheduler = self._scheduler_getter()
            seen = {self._cache_action_key(candidate.get("action")) for candidate in candidates}
            for candidate in normal_hint_candidates or []:
                action = candidate.get("action")
                if not action or not self._is_executable_action(action):
                    continue
                action_key = self._cache_action_key(action)
                if action_key in seen:
                    continue
                merged_candidate = dict(candidate)
                merged_candidate["source"] = "normal_hint"
                if scheduler is not None:
                    merged_candidate = scheduler.score_pre_spec_candidate(merged_candidate)
                candidates.append(merged_candidate)
                seen.add(action_key)
                merged_hints += 1
                if merged_hints >= max(0, int(constants.pattern_pre_spec_max_normal_hints)):
                    break
        if merged_hints:
            diagnostics["merged_normal_hint_candidates"] = (
                diagnostics.get("merged_normal_hint_candidates", 0) + merged_hints
            )
            diagnostics["kept_candidates"] = diagnostics.get("kept_candidates", 0) + merged_hints
        else:
            diagnostics.setdefault("merged_normal_hint_candidates", 0)
        actions = [candidate.get("action") for candidate in candidates if candidate.get("action")]
        return self._dedupe_actions(actions), candidates, diagnostics

    def pattern_candidates(self, *, step_decision=None):
        scheduler = self._scheduler_getter()
        max_candidates = (
            step_decision.max_candidates
            if step_decision is not None
            else constants.pattern_pre_spec_top_k
        )
        allowed_actions = (
            step_decision.allowed_action_names
            if step_decision is not None
            else constants.pattern_pre_spec_allowed_actions
        )
        if scheduler is None or not constants.pattern_pre_spec_gate:
            return [], {
                "matched_rules": 0,
                "filtered_action_type": 0,
                "filtered_confidence": 0,
                "filtered_empty_arg": 0,
                "filtered_low_information_literal": 0,
                "filtered_arg_length": 0,
                "filtered_literal_arg_length": 0,
                "filtered_repeat_last": 0,
                "filtered_duplicate": 0,
                "filtered_relevance": 0,
                "generated_sibling_candidates": 0,
                "kept_candidates": 0,
                "arg_gate_disabled": int(not constants.pattern_pre_spec_arg_gate),
                "confidence_gate_disabled": int(not constants.pattern_pre_spec_confidence_gate),
                "action_gate_disabled": int(not constants.pattern_pre_spec_action_gate),
                "relevance_gate_disabled": int(not constants.pattern_pre_spec_relevance_gate),
                "merged_normal_hint_candidates": 0,
                "adaptive_step_enter": int(step_decision.enter) if step_decision is not None else 1,
                "adaptive_step_top_k": max_candidates,
            }
        candidates, diagnostics = scheduler.collect_pre_spec_candidates(
            min_confidence=max(
                constants.pattern_scheduler_min_confidence,
                constants.pattern_pre_spec_min_confidence,
            ),
            max_candidates=max_candidates,
            allowed_action_names=allowed_actions,
            max_arg_tokens=constants.pattern_pre_spec_max_arg_tokens,
            max_literal_arg_tokens=constants.pattern_pre_spec_max_literal_arg_tokens,
            apply_arg_gates=constants.pattern_pre_spec_arg_gate,
            apply_confidence_gate=constants.pattern_pre_spec_confidence_gate,
            apply_action_gate=constants.pattern_pre_spec_action_gate,
            apply_relevance_gate=constants.pattern_pre_spec_relevance_gate,
            execution_action_names=(
                allowed_actions
                if step_decision is not None
                else constants.pattern_speculative_allowed_actions
            ),
            min_expected_gain=(
                step_decision.min_expected_gain
                if step_decision is not None
                else constants.spec_min_expected_gain
            ),
        )
        if step_decision is not None:
            diagnostics["adaptive_step_enter"] = int(step_decision.enter)
            diagnostics["adaptive_step_top_k"] = step_decision.max_candidates
            diagnostics["adaptive_step_wait_timeout_ms"] = int(step_decision.wait_timeout * 1000)
        return candidates, diagnostics

    @staticmethod
    def _cache_action_key(action):
        return str(action or "").strip().lower()


class SnapshotToolExecutionSubstrate(ExecutionSubstrate):
    """Executes lightweight speculative tool previews against immutable snapshots."""

    def __init__(
        self,
        env,
        tool_executor,
        *,
        normalize_actions: Callable[[Iterable[str]], list[str]],
    ):
        self.env = env
        self.tool_executor = tool_executor
        self.normalize_actions = normalize_actions

    def submit(self, actions, snapshot) -> SpeculativeFuture | None:
        exec_actions = self.normalize_actions(actions)
        if not exec_actions:
            return None
        snapshot = dict(snapshot or {})
        snapshot["submitted_perf"] = time.perf_counter()
        future = self.tool_executor.submit(
            self.env.execute_speculative_actions_from_snapshot,
            exec_actions,
            snapshot,
        )
        return SpeculativeFuture(
            kind="pre_tool",
            future=future,
            submitted_perf=time.perf_counter(),
            num_actions=len(exec_actions),
            actions=list(exec_actions),
        )

    @staticmethod
    def collect_ready(handle: SpeculativeFuture | None, timeout):
        if handle is None:
            return {}, 0.0, False
        wait_start = time.perf_counter()
        try:
            results = handle.future.result(timeout=timeout)
        except TimeoutError:
            return {}, time.perf_counter() - wait_start, False
        return results or {}, time.perf_counter() - wait_start, True


class ActionPromotionPolicy(PromotionPolicy):
    """Exact-first, optional fuzzy action-equivalence policy for speculative cache reuse."""

    def __init__(self, *, fuzzy_score_fn, fuzzy_enabled_fn=lambda: True):
        self.fuzzy_score_fn = fuzzy_score_fn
        self.fuzzy_enabled_fn = fuzzy_enabled_fn

    def find_ready_result(self, ready_results, action_key):
        if action_key in ready_results:
            return ready_results[action_key], action_key, "exact", 1.0
        if not self.fuzzy_enabled_fn():
            return None, None, None, 0.0
        best_key = None
        best_score = 0.0
        for candidate_key in ready_results:
            score = self.fuzzy_score_fn(candidate_key, action_key)
            if score > best_score:
                best_key = candidate_key
                best_score = score
        if best_key is None or best_score <= 0:
            return None, None, None, 0.0
        return ready_results[best_key], best_key, "fuzzy", best_score


class SpeculativeControlPlane:
    """Thin orchestration facade binding generation, execution, and promotion.

    This is intentionally small: lightweight HotPotQA search speculation and
    heavier future branch speculation should share the facade, while swapping
    only the generator/substrate/policy implementations.
    """

    def __init__(
        self,
        *,
        candidate_generator: CandidateGenerator,
        execution_substrate: ExecutionSubstrate | None = None,
        promotion_policy: PromotionPolicy | None = None,
    ):
        self.candidate_generator = candidate_generator
        self.execution_substrate = execution_substrate
        self.promotion_policy = promotion_policy

    def plan(self, context: SpeculativeStepContext):
        return self.candidate_generator.generate(context)

    def submit(self, plan: SpeculativePlan, snapshot):
        if self.execution_substrate is None:
            return None
        return self.execution_substrate.submit(plan.pre_spec_actions, snapshot)

    def find_ready_result(self, ready_results, action_key):
        if self.promotion_policy is None:
            return None, None, None, 0.0
        return self.promotion_policy.find_ready_result(ready_results, action_key)
