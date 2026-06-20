from __future__ import annotations

from dataclasses import dataclass, field
import random
import re

from . import constants
from .pattern_miner import build_signature, parse_action, extract_similar_titles
from .pattern_selector import PatternSelectionModel
from .pattern_store import PatternStore, resolve_rule_arguments


@dataclass
class SchedulerState:
    question: str = ""
    events: list[dict] = field(default_factory=list)
    active_candidates: list[dict] = field(default_factory=list)
    promotion_hits: int = 0


class PatternAwareScheduler:
    def __init__(
        self,
        pattern_store: PatternStore,
        max_candidates=3,
        min_confidence=0.25,
        selection_mode="greedy",
        selection_temperature=1.0,
        random_seed=0,
        selector_model: PatternSelectionModel | None = None,
        adaptive_controller=None,
    ):
        self.pattern_store = pattern_store
        self.max_candidates = max_candidates
        self.min_confidence = min_confidence
        self.selection_mode = selection_mode
        self.selection_temperature = max(selection_temperature, 1e-6)
        self.rng = random.Random(random_seed)
        self.selector_model = selector_model
        self.adaptive_controller = adaptive_controller
        self.state = SchedulerState()
        self.online_stats = {
            "rule": {},
            "mapper": {},
            "action_type": {},
        }
        self._last_pre_spec_filter_records = []

    def reset(self, question=""):
        self.state = SchedulerState(question=question)
        self._last_pre_spec_filter_records = []

    def observe_authoritative(self, action, observation, done):
        signature = build_signature(action, observation, done)
        action_name, action_arg = parse_action(action)
        if signature is None:
            return
        self.state.events.append(
            {
                "signature": signature,
                "action": action,
                "action_name": action_name,
                "action_arg": action_arg,
                "observation": observation,
                "similar_titles": extract_similar_titles(observation),
                "done": done,
            }
        )

    def propose_actions(
        self,
        min_confidence=None,
        max_candidates=None,
        allowed_action_names=None,
        remember_state=True,
        return_candidates=False,
    ):
        effective_min_confidence = (
            self.min_confidence if min_confidence is None else max(min_confidence, 0.0)
        )
        effective_max_candidates = (
            self.max_candidates if max_candidates is None else max(1, int(max_candidates))
        )
        allowed_action_names = {
            str(name).lower() for name in (allowed_action_names or []) if str(name).strip()
        } or None
        history = [event["signature"] for event in self.state.events]
        matched_rules = self.pattern_store.match(history, limit=effective_max_candidates * 8)
        candidate_pool = []
        seen = set()
        for rule in matched_rules:
            if rule.confidence < effective_min_confidence:
                continue
            if allowed_action_names is not None and str(rule.target).lower() not in allowed_action_names:
                continue
            previous_event = self.state.events[-1] if self.state.events else None
            arguments = resolve_rule_arguments(
                rule,
                previous_event=previous_event,
                max_values=effective_max_candidates,
            )
            for argument in arguments:
                if argument is None:
                    continue
                action = f"{rule.target}[{argument}]"
                if self.state.events and action.lower() == self.state.events[-1]["action"].lower():
                    continue
                if action in seen:
                    continue
                seen.add(action)
                candidate = {
                    "rule": rule,
                    "action": action,
                    "action_name": rule.target,
                    "action_arg": argument,
                    "question": self.state.question,
                    "previous_event": previous_event,
                    "similar_titles": (previous_event or {}).get("similar_titles", []),
                    "confidence": rule.confidence,
                    "context": list(rule.context),
                    "mapper": rule.arg_mapper.kind,
                    "rule_level": rule.rule_level,
                    "source": "pattern",
                }
                if not self._passes_relevance_gate(candidate):
                    continue
                candidate_pool.append(candidate)
        if self.selector_model is not None:
            candidate_pool = self.selector_model.score_candidates(candidate_pool)
        proposals = self._select_candidates(candidate_pool)
        selected_candidates = proposals[:effective_max_candidates]
        if remember_state:
            self.state.active_candidates = selected_candidates
        if return_candidates:
            return list(selected_candidates)
        return [proposal["action"] for proposal in selected_candidates]

    def collect_pre_spec_candidates(
        self,
        *,
        min_confidence,
        max_candidates,
        allowed_action_names=None,
        max_arg_tokens=None,
        max_literal_arg_tokens=None,
        apply_arg_gates=True,
        apply_confidence_gate=True,
        apply_action_gate=True,
        apply_relevance_gate=True,
        execution_action_names=None,
        min_expected_gain=None,
    ):
        allowed_action_names = (
            {str(name).lower() for name in (allowed_action_names or []) if str(name).strip()}
            if apply_action_gate
            else None
        ) or None
        execution_action_names = {
            str(name).lower() for name in (execution_action_names or []) if str(name).strip()
        } or None
        self._last_pre_spec_filter_records = []
        diagnostics = {
            "matched_rules": 0,
            "filtered_action_type": 0,
            "filtered_non_executable_action": 0,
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
            "arg_gate_disabled": int(not apply_arg_gates),
            "confidence_gate_disabled": int(not apply_confidence_gate),
            "action_gate_disabled": int(not apply_action_gate),
            "relevance_gate_disabled": int(not apply_relevance_gate),
        }
        history = [event["signature"] for event in self.state.events]
        previous_event = self.state.events[-1] if self.state.events else None
        matched_rules = self.pattern_store.match(history, limit=None)
        diagnostics["matched_rules"] = len(matched_rules)
        candidate_pool = []
        seen = set()

        def record_filter(reason, rule=None, argument=None, action=None, extra=None):
            mapper = getattr(rule, "arg_mapper", None) if rule is not None else None
            action_name = getattr(rule, "target", None) if rule is not None else None
            normalized_argument = None if argument is None else str(argument).strip()
            action_value = action
            if action_value is None and action_name and normalized_argument:
                action_value = f"{action_name}[{normalized_argument}]"
            record = {
                "event_type": "filter",
                "filter_reason": reason,
                "action": action_value,
                "action_type": action_name,
                "action_arg": normalized_argument,
                "mapper": getattr(mapper, "kind", None) if mapper is not None else None,
                "mapper_value": getattr(mapper, "value", None) if mapper is not None else None,
                "mapper_index": getattr(mapper, "index", None) if mapper is not None else None,
                "rule_key": self._rule_key(rule) if rule is not None else None,
                "rule_confidence": getattr(rule, "confidence", None) if rule is not None else None,
                "rule_support": getattr(rule, "support", None) if rule is not None else None,
                "rule_level": getattr(rule, "rule_level", None) if rule is not None else None,
            }
            if extra:
                record.update(extra)
            self._last_pre_spec_filter_records.append(record)

        for rule in matched_rules:
            if allowed_action_names is not None and str(rule.target).lower() not in allowed_action_names:
                diagnostics["filtered_action_type"] += 1
                record_filter("action_type_gate", rule=rule)
                continue
            if execution_action_names is not None and str(rule.target).lower() not in execution_action_names:
                diagnostics["filtered_non_executable_action"] += 1
                record_filter("non_executable_action", rule=rule)
                continue
            if apply_confidence_gate and rule.confidence < max(min_confidence, 0.0):
                diagnostics["filtered_confidence"] += 1
                record_filter(
                    "confidence_gate",
                    rule=rule,
                    extra={"min_confidence": max(min_confidence, 0.0)},
                )
                continue

            arguments = resolve_rule_arguments(
                rule,
                previous_event=previous_event,
                max_values=max(1, int(max_candidates)) * 2,
            )
            for argument in arguments:
                if argument is None:
                    diagnostics["filtered_empty_arg"] += 1
                    record_filter("empty_arg", rule=rule, argument=argument)
                    continue
                normalized_argument = str(argument).strip()
                if not normalized_argument:
                    diagnostics["filtered_empty_arg"] += 1
                    record_filter("empty_arg", rule=rule, argument=argument)
                    continue
                arg_tokens = re.findall(r"[a-z0-9]+", normalized_argument.lower())
                if not arg_tokens:
                    diagnostics["filtered_empty_arg"] += 1
                    record_filter("empty_arg", rule=rule, argument=argument)
                    continue
                if apply_arg_gates and max_arg_tokens is not None and len(arg_tokens) > int(max_arg_tokens):
                    diagnostics["filtered_arg_length"] += 1
                    record_filter(
                        "arg_length_gate",
                        rule=rule,
                        argument=argument,
                        extra={"arg_token_count": len(arg_tokens), "max_arg_tokens": int(max_arg_tokens)},
                    )
                    continue
                mapper_kind = str(rule.arg_mapper.kind or "").strip().lower()
                if (
                    constants.spec_block_low_information_literals
                    and mapper_kind == "literal"
                    and self._is_low_information_literal(normalized_argument)
                ):
                    diagnostics["filtered_low_information_literal"] += 1
                    record_filter("low_information_literal", rule=rule, argument=argument)
                    continue
                if (
                    apply_arg_gates
                    and mapper_kind == "literal"
                    and max_literal_arg_tokens is not None
                    and len(arg_tokens) > int(max_literal_arg_tokens)
                ):
                    diagnostics["filtered_literal_arg_length"] += 1
                    record_filter(
                        "literal_arg_length_gate",
                        rule=rule,
                        argument=argument,
                        extra={
                            "arg_token_count": len(arg_tokens),
                            "max_literal_arg_tokens": int(max_literal_arg_tokens),
                        },
                    )
                    continue

                action = f"{rule.target}[{normalized_argument}]"
                if self.state.events and action.lower() == self.state.events[-1]["action"].lower():
                    diagnostics["filtered_repeat_last"] += 1
                    record_filter("repeat_last", rule=rule, argument=argument, action=action)
                    continue
                if action in seen:
                    diagnostics["filtered_duplicate"] += 1
                    record_filter("duplicate", rule=rule, argument=argument, action=action)
                    continue
                seen.add(action)
                candidate = {
                    "rule": rule,
                    "action": action,
                    "action_name": rule.target,
                    "action_arg": normalized_argument,
                    "question": self.state.question,
                    "previous_event": previous_event,
                    "similar_titles": (previous_event or {}).get("similar_titles", []),
                    "confidence": rule.confidence,
                    "context": list(rule.context),
                    "mapper": rule.arg_mapper.kind,
                    "rule_level": rule.rule_level,
                }
                if apply_relevance_gate and not self._passes_relevance_gate(candidate):
                    diagnostics["filtered_relevance"] += 1
                    record_filter(
                        "relevance_gate",
                        rule=rule,
                        argument=argument,
                        action=action,
                        extra=self._relevance_debug_payload(candidate),
                    )
                    continue
                candidate_pool.append(candidate)
                sibling = self._build_lookup_search_sibling(candidate)
                if sibling is not None and sibling["action"] not in seen:
                    if apply_relevance_gate and not self._passes_relevance_gate(sibling):
                        diagnostics["filtered_relevance"] += 1
                        self._last_pre_spec_filter_records.append(
                            self._candidate_filter_record(
                                sibling,
                                "relevance_gate",
                                extra=self._relevance_debug_payload(sibling),
                            )
                        )
                        continue
                    seen.add(sibling["action"])
                    candidate_pool.append(sibling)
                    diagnostics["generated_sibling_candidates"] += 1

        if self.selector_model is not None:
            candidate_pool = self.selector_model.score_candidates(candidate_pool)
        if constants.spec_cost_aware_scheduler:
            proposals = self._select_pre_spec_candidates(
                candidate_pool,
                max(1, int(max_candidates)),
                min_expected_gain=min_expected_gain,
            )
        else:
            proposals = self._select_candidates(candidate_pool)
        selected_candidates = proposals[: max(1, int(max_candidates))]
        for rank, candidate in enumerate(selected_candidates, start=1):
            candidate["selected_rank"] = rank
        diagnostics["kept_candidates"] = len(selected_candidates)
        return list(selected_candidates), diagnostics

    def should_open_speculative_branch(
        self,
        *,
        min_confidence,
        allowed_action_names=None,
        apply_confidence_gate=True,
        apply_action_gate=True,
    ):
        allowed_action_names = (
            {str(name).lower() for name in (allowed_action_names or []) if str(name).strip()}
            if apply_action_gate
            else None
        ) or None
        diagnostics = {
            "matched_rules": 0,
            "filtered_action_type": 0,
            "filtered_confidence": 0,
            "qualifying_rules": 0,
            "confidence_gate_disabled": int(not apply_confidence_gate),
            "action_gate_disabled": int(not apply_action_gate),
        }
        history = [event["signature"] for event in self.state.events]
        matched_rules = self.pattern_store.match(history, limit=None)
        diagnostics["matched_rules"] = len(matched_rules)
        qualifying_rules = []

        for rule in matched_rules:
            if allowed_action_names is not None and str(rule.target).lower() not in allowed_action_names:
                diagnostics["filtered_action_type"] += 1
                continue
            if apply_confidence_gate and rule.confidence < max(min_confidence, 0.0):
                diagnostics["filtered_confidence"] += 1
                continue
            qualifying_rules.append(rule)

        diagnostics["qualifying_rules"] = len(qualifying_rules)
        return bool(qualifying_rules), diagnostics, qualifying_rules

    def merge_with_llm_actions(self, pattern_actions, llm_actions):
        merged = []
        seen = set()
        ordered_actions = []
        if self.selector_model is None and llm_actions:
            ordered_actions.extend(list(llm_actions[:1]))
            ordered_actions.extend(list(pattern_actions))
            ordered_actions.extend(list(llm_actions[1:]))
        else:
            ordered_actions.extend(list(pattern_actions))
            ordered_actions.extend(list(llm_actions))
        for action in ordered_actions:
            if not action or action in seen:
                continue
            seen.add(action)
            merged.append(action)
            if len(merged) >= self.max_candidates:
                break
        return merged

    def promote(self, authoritative_action):
        for candidate in self.state.active_candidates:
            if candidate["action"].lower() == authoritative_action.lower():
                self.state.promotion_hits += 1
                return candidate
        return None

    def get_stats(self):
        return {
            "num_events": len(self.state.events),
            "promotion_hits": self.state.promotion_hits,
            "selection_mode": self.selection_mode,
            "selector_enabled": self.selector_model is not None,
            "cost_aware_enabled": bool(constants.spec_cost_aware_scheduler),
            "online_learning_enabled": bool(constants.spec_online_learning_enabled),
            "cost_aware_filter_enabled": bool(constants.spec_cost_aware_filter_candidates),
            "online_scoring_enabled": bool(constants.spec_online_update_affects_scoring),
        }

    def get_active_candidates(self):
        return list(self.state.active_candidates)

    def remember_active_candidates(self, candidates):
        self.state.active_candidates = list(candidates or [])

    def get_candidate_score(self, candidate):
        return self._candidate_base_score(candidate)

    def observe_spec_outcomes(self, records):
        if not constants.spec_online_learning_enabled:
            return
        for record in records or []:
            if not record.get("executed"):
                continue
            matched = bool(record.get("candidate_match"))
            self._update_online_bucket("rule", record.get("rule_key"), matched)
            self._update_online_bucket("mapper", record.get("mapper"), matched)
            self._update_online_bucket("action_type", record.get("action_type"), matched)

    def _update_online_bucket(self, namespace, key, matched):
        if key is None:
            return
        key = str(key)
        bucket = self.online_stats.setdefault(namespace, {}).setdefault(
            key,
            {"executed": 0, "hits": 0},
        )
        bucket["executed"] += 1
        if matched:
            bucket["hits"] += 1

    def _online_hit_rate(self, namespace, key):
        if not constants.spec_online_update_affects_scoring or key is None:
            return self._prior_hit_rate()
        bucket = self.online_stats.get(namespace, {}).get(str(key), {})
        hits = bucket.get("hits", 0)
        executed = bucket.get("executed", 0)
        alpha = constants.spec_online_prior_hits
        beta = constants.spec_online_prior_misses
        return (hits + alpha) / (executed + alpha + beta)

    def _online_executions(self, namespace, key):
        if key is None:
            return 0
        return self.online_stats.get(namespace, {}).get(str(key), {}).get("executed", 0)

    @staticmethod
    def _prior_hit_rate():
        alpha = constants.spec_online_prior_hits
        beta = constants.spec_online_prior_misses
        return alpha / (alpha + beta)

    def _candidate_rule_key(self, candidate):
        rule = candidate.get("rule")
        if rule is None:
            return candidate.get("rule_key")
        return self._rule_key(rule)

    @staticmethod
    def _rule_key(rule):
        mapper = getattr(rule, "arg_mapper", None)
        mapper_key = ""
        if mapper is not None:
            mapper_key = f"{mapper.kind}:{mapper.value}:{mapper.index}"
        return "|".join(
            [
                ",".join(getattr(rule, "context", []) or []),
                str(getattr(rule, "target", "")),
                mapper_key,
                str(getattr(rule, "rule_level", "")),
            ]
        )

    def _candidate_filter_record(self, candidate, reason, extra=None):
        record = {
            "event_type": "filter",
            "filter_reason": reason,
            "action": candidate.get("action"),
            "action_type": candidate.get("action_name"),
            "action_arg": candidate.get("action_arg"),
            "mapper": candidate.get("mapper"),
            "rule_key": self._candidate_rule_key(candidate),
            "rule_confidence": candidate.get("confidence"),
            "selector_probability": candidate.get("selector_probability"),
            "selector_logit": candidate.get("selector_logit"),
            "p_hit": candidate.get("p_hit"),
            "expected_gain": candidate.get("expected_gain"),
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
        }
        rule = candidate.get("rule")
        if rule is not None:
            record["rule_support"] = getattr(rule, "support", None)
            record["rule_level"] = getattr(rule, "rule_level", None)
        if extra:
            record.update(extra)
        return record

    def _select_pre_spec_candidates(self, candidates, max_candidates, min_expected_gain=None):
        effective_min_expected_gain = (
            constants.spec_min_expected_gain
            if min_expected_gain is None
            else float(min_expected_gain)
        )
        scored = []
        for candidate in candidates:
            score_payload = self._score_pre_spec_candidate(candidate)
            candidate.update(score_payload)
            if score_payload["suppressed"]:
                self._last_pre_spec_filter_records.append(
                    self._candidate_filter_record(candidate, "online_rule_suppressed")
                )
                continue
            if (
                constants.spec_cost_aware_filter_candidates
                and score_payload["expected_gain"] < effective_min_expected_gain
            ):
                self._last_pre_spec_filter_records.append(
                    self._candidate_filter_record(
                        candidate,
                        "cost_expected_gain",
                        extra={"min_expected_gain": effective_min_expected_gain},
                    )
                )
                continue
            if (
                constants.spec_bpaste_scheduler_enabled
                and constants.spec_bpaste_filter_on_score
                and score_payload.get("bpaste_score", score_payload["expected_gain"])
                < constants.spec_bpaste_min_score
            ):
                self._last_pre_spec_filter_records.append(
                    self._candidate_filter_record(
                        candidate,
                        "bpaste_score",
                        extra={"min_bpaste_score": constants.spec_bpaste_min_score},
                    )
                )
                continue
            scored.append(candidate)
        scored.sort(
            key=lambda candidate: (
                candidate.get("bpaste_score", candidate.get("expected_gain", 0.0)),
                candidate.get("expected_gain", 0.0),
                candidate.get("p_hit", 0.0),
                candidate.get("selector_probability", 0.0) or 0.0,
                candidate.get("confidence", 0.0),
            ),
            reverse=True,
        )
        return scored[:max_candidates]

    def score_pre_spec_candidate(self, candidate):
        score_payload = self._score_pre_spec_candidate(candidate)
        candidate.update(score_payload)
        return candidate

    def _relevance_debug_payload(self, candidate):
        action_arg = str(candidate.get("action_arg") or "")
        question = str(candidate.get("question") or "")
        previous_event = candidate.get("previous_event") or {}
        previous_observation = str(previous_event.get("observation") or "")
        similar_titles = candidate.get("similar_titles", []) or []
        arg_tokens = sorted(self._significant_search_tokens(action_arg))
        context_tokens = (
            self._significant_search_tokens(question)
            | self._significant_search_tokens(previous_observation)
        )
        for title in similar_titles:
            context_tokens |= self._significant_search_tokens(title)
        overlap = sorted(set(arg_tokens) & context_tokens)
        return {
            "arg_tokens": arg_tokens,
            "overlap_tokens": overlap,
            "context_overlap_count": len(overlap),
            "context_overlap_ratio": len(overlap) / max(len(arg_tokens), 1),
        }

    def _score_pre_spec_candidate(self, candidate):
        rule_key = self._candidate_rule_key(candidate)
        mapper = str(candidate.get("mapper") or "")
        action_type = str(candidate.get("action_name") or "").capitalize()
        confidence = max(float(candidate.get("confidence") or 0.0), 0.0)
        selector_probability = candidate.get("selector_probability")
        if selector_probability is None:
            selector_probability = confidence
        selector_probability = max(float(selector_probability or 0.0), 0.0)

        rule_hit_rate = self._online_hit_rate("rule", rule_key)
        mapper_hit_rate = self._online_hit_rate("mapper", mapper)
        action_hit_rate = self._online_hit_rate("action_type", action_type)

        selector_weight = constants.spec_selector_weight
        confidence_weight = constants.spec_confidence_weight
        action_type_lower = action_type.lower()
        if action_type_lower == "lookup" and mapper == "literal":
            selector_weight = constants.spec_literal_lookup_selector_weight
            confidence_weight = constants.spec_literal_lookup_confidence_weight

        p_hit = (
            selector_weight * selector_probability
            + confidence_weight * confidence
            + constants.spec_rule_hit_weight * rule_hit_rate
            + constants.spec_mapper_hit_weight * mapper_hit_rate
            + constants.spec_action_hit_weight * action_hit_rate
        )
        total_weight = (
            selector_weight
            + confidence_weight
            + constants.spec_rule_hit_weight
            + constants.spec_mapper_hit_weight
            + constants.spec_action_hit_weight
        )
        if total_weight > 0:
            p_hit /= total_weight
        p_hit = max(0.0, min(1.0, p_hit))
        action_arg = str(candidate.get("action_arg") or "")
        saved_latency = constants.spec_lookup_saved_latency
        waste_cost = constants.spec_lookup_cost
        if action_type_lower == "search":
            saved_latency = constants.spec_search_saved_latency
            waste_cost = constants.spec_search_cost

        penalty = 0.0
        if mapper == "literal":
            penalty += constants.spec_literal_mapper_penalty
            if action_type_lower == "lookup":
                penalty += constants.spec_literal_lookup_penalty
        previous_event = candidate.get("previous_event") or {}
        if action_type_lower == "lookup" and not previous_event.get("observation"):
            penalty += constants.spec_lookup_without_page_penalty
        question_tokens = set(self._tokenize(candidate.get("question") or ""))
        observation_tokens = set(self._tokenize(previous_event.get("observation") or ""))
        arg_tokens = self._tokenize(action_arg)
        significant_arg_tokens = [
            token for token in arg_tokens
            if token not in _COMMON_TOKENS and token not in _GENERIC_RELATION_TOKENS
        ]
        if mapper == "literal" and not significant_arg_tokens:
            penalty += constants.spec_generic_literal_penalty
        if mapper == "literal" and significant_arg_tokens:
            overlap = sum(
                1
                for token in set(significant_arg_tokens)
                if token in question_tokens or token in observation_tokens
            )
            if overlap == 0:
                penalty += constants.spec_low_overlap_penalty
        if action_type_lower == "lookup" and mapper == "literal":
            p_hit = min(p_hit, constants.spec_literal_lookup_max_p_hit)
            if previous_event.get("done"):
                penalty += constants.spec_lookup_finish_risk_penalty
        rule = candidate.get("rule")
        support = getattr(rule, "support", candidate.get("support", 0)) if rule is not None else candidate.get("support", 0)
        if support is not None and int(support or 0) < constants.spec_low_support_threshold:
            penalty += constants.spec_low_support_penalty

        expected_gain = p_hit * saved_latency - (1.0 - p_hit) * waste_cost - penalty
        if action_type_lower == "search":
            expected_gain += constants.spec_search_candidate_bonus
        rule_executions = self._online_executions("rule", rule_key)
        suppressed = (
            rule_executions >= constants.spec_disable_rule_min_executions
            and rule_hit_rate < constants.spec_disable_rule_below_hit_rate
        )
        payload = {
            "rule_key": rule_key,
            "p_hit": p_hit,
            "expected_gain": expected_gain,
            "rule_hit_rate": rule_hit_rate,
            "mapper_hit_rate": mapper_hit_rate,
            "action_type_hit_rate": action_hit_rate,
            "estimated_saved_latency": saved_latency,
            "estimated_spec_cost": waste_cost,
            "risk_penalty": penalty,
            "suppressed": suppressed,
        }
        if self.adaptive_controller is not None:
            payload = self.adaptive_controller.score_candidate(candidate, payload)
        if constants.spec_bpaste_scheduler_enabled:
            payload.update(self._bpaste_candidate_score(candidate, payload))
        return payload

    def _bpaste_candidate_score(self, candidate, score_payload):
        action_type = str(candidate.get("action_name") or "").lower()
        tool_class = self._tool_weight_class(action_type)
        p_hit = max(0.0, min(1.0, float(score_payload.get("p_hit") or 0.0)))
        saved_latency = max(0.0, float(score_payload.get("estimated_saved_latency") or 0.0))
        spec_cost = max(0.0, float(score_payload.get("estimated_spec_cost") or 0.0))
        base_gain = float(score_payload.get("expected_gain") or 0.0)

        readiness = self._bpaste_readiness_probability(action_type, saved_latency)
        critical_path_reduction = p_hit * saved_latency * readiness
        unlock_value = self._bpaste_unlock_value(candidate, score_payload)
        interference = self._bpaste_interference(candidate, score_payload, tool_class)
        safety_penalty = self._bpaste_safety_penalty(candidate, tool_class)
        class_bonus = self._bpaste_tool_class_bonus(tool_class, action_type)

        score = (
            base_gain
            + constants.spec_bpaste_critical_path_weight * critical_path_reduction
            + constants.spec_bpaste_unlock_value_weight * unlock_value
            - constants.spec_bpaste_interference_weight * interference
            - constants.spec_bpaste_safety_penalty_weight * safety_penalty
            + class_bonus
        )
        return {
            "bpaste_score": score,
            "bpaste_tool_class": tool_class,
            "bpaste_ready_probability": readiness,
            "bpaste_critical_path_reduction": critical_path_reduction,
            "bpaste_unlock_value": unlock_value,
            "bpaste_interference": interference,
            "bpaste_safety_penalty": safety_penalty,
            "bpaste_class_bonus": class_bonus,
            "bpaste_branch_depth": self._bpaste_branch_depth(candidate),
            "bpaste_scheduler_enabled": True,
        }

    def _bpaste_readiness_probability(self, action_type, estimated_latency):
        if estimated_latency <= 0:
            return 1.0
        commit_window = max(0.0, float(constants.spec_bpaste_normal_commit_window))
        wait_window = max(0.0, float(constants.spec_pre_tool_wait_timeout))
        budget = commit_window + wait_window
        if action_type == "lookup":
            budget *= 1.25
        return max(0.05, min(1.0, budget / max(estimated_latency, 1e-6)))

    def _bpaste_unlock_value(self, candidate, score_payload):
        action_type = str(candidate.get("action_name") or "").lower()
        mapper = str(candidate.get("mapper") or "").lower()
        source = str(candidate.get("source") or "pattern").lower()
        previous_event = candidate.get("previous_event") or {}
        previous_observation = str(previous_event.get("observation") or "")
        value = 0.0

        if action_type == "search":
            # A Search can load a page and unlock later Lookup/Finish steps.
            value += 0.18
            if "could not find" in previous_observation.lower():
                value += 0.08
            if candidate.get("similar_titles"):
                value += 0.04
        elif action_type == "lookup":
            # Lookup is only useful when a page has already been loaded.
            value += 0.10 if previous_observation else 0.0
            if mapper in {"previous_arg", "previous_title", "title"}:
                value += 0.04

        if source == "normal_hint":
            value += 0.10
        elif source == "lookup_search_sibling":
            value += 0.05

        branch_depth = self._bpaste_branch_depth(candidate)
        if branch_depth > constants.spec_bpaste_branch_depth_limit:
            value *= 0.5
        return max(0.0, value)

    def _bpaste_interference(self, candidate, score_payload, tool_class):
        mapper = str(candidate.get("mapper") or "").lower()
        action_type = str(candidate.get("action_name") or "").lower()
        spec_cost = max(0.0, float(score_payload.get("estimated_spec_cost") or 0.0))
        penalty = spec_cost

        if mapper == "literal":
            penalty += 0.04
        if action_type == "search":
            # Search consumes remote latency and competes with other Search candidates.
            penalty += 0.06
        if tool_class == "heavy":
            penalty += constants.spec_bpaste_heavy_tool_penalty
        elif tool_class == "medium":
            penalty += 0.03

        branch_depth = self._bpaste_branch_depth(candidate)
        if branch_depth > 1:
            penalty += 0.03 * (branch_depth - 1)
        return max(0.0, penalty)

    def _bpaste_safety_penalty(self, candidate, tool_class):
        action_type = str(candidate.get("action_name") or "").lower()
        mapper = str(candidate.get("mapper") or "").lower()
        previous_event = candidate.get("previous_event") or {}
        penalty = 0.0

        if action_type in {str(name).lower() for name in constants.spec_tool_side_effect_actions}:
            penalty += 1.0
        if action_type in {str(name).lower() for name in constants.spec_tool_stateful_actions}:
            penalty += constants.spec_bpaste_stateful_tool_penalty
        if action_type == "lookup" and not previous_event.get("observation"):
            penalty += 0.20
        if mapper == "literal" and action_type == "lookup":
            penalty += 0.06
        if tool_class == "heavy":
            penalty += constants.spec_bpaste_heavy_tool_penalty
        return max(0.0, penalty)

    def _bpaste_tool_class_bonus(self, tool_class, action_type):
        bonus = 0.0
        if tool_class == "light":
            bonus += constants.spec_bpaste_light_tool_bonus
        if action_type in {str(name).lower() for name in constants.spec_tool_cacheable_actions}:
            bonus += constants.spec_bpaste_cacheable_bonus
        return bonus

    def _tool_weight_class(self, action_type):
        action_type = str(action_type or "").lower()
        if action_type in {str(name).lower() for name in constants.spec_tool_heavy_actions}:
            return "heavy"
        if action_type in {str(name).lower() for name in constants.spec_tool_light_actions}:
            return "light"
        if action_type in {str(name).lower() for name in constants.spec_tool_medium_actions}:
            return "medium"
        return "unknown"

    def _bpaste_branch_depth(self, candidate):
        rule_level = candidate.get("rule_level")
        try:
            if rule_level is not None:
                return max(1, int(rule_level))
        except (TypeError, ValueError):
            pass
        context = candidate.get("context") or []
        if isinstance(context, (list, tuple)):
            return max(1, len(context))
        return 1

    def _build_lookup_search_sibling(self, candidate):
        if not constants.spec_generate_lookup_search_siblings:
            return None
        action_name = str(candidate.get("action_name") or "").lower()
        mapper = str(candidate.get("mapper") or "").lower()
        action_arg = str(candidate.get("action_arg") or "").strip()
        if action_name != "lookup" or mapper != "literal" or not action_arg:
            return None
        arg_tokens = [
            token for token in self._tokenize(action_arg)
            if token not in _COMMON_TOKENS and token not in _GENERIC_RELATION_TOKENS
        ]
        if len(arg_tokens) < 2:
            return None
        if self._is_low_information_literal(action_arg):
            return None
        sibling = dict(candidate)
        sibling["action"] = f"Search[{action_arg}]"
        sibling["action_name"] = "Search"
        sibling["mapper"] = "literal_lookup_to_search"
        sibling["source"] = "lookup_search_sibling"
        sibling["source_action_name"] = candidate.get("action_name")
        sibling["source_mapper"] = candidate.get("mapper")
        sibling["confidence"] = (
            float(candidate.get("confidence") or 0.0)
            * constants.spec_lookup_search_sibling_confidence_scale
        )
        return sibling

    def _is_low_information_literal(self, text):
        tokens = self._tokenize(text)
        if not tokens:
            return True
        if len(tokens) == 1:
            return tokens[0] in _GENERIC_RELATION_TOKENS
        significant = [
            token for token in tokens
            if token not in _COMMON_TOKENS and token not in _GENERIC_RELATION_TOKENS
        ]
        if not significant:
            return True
        if len(significant) == 1 and len(tokens) <= 2:
            return significant[0] in _LOW_INFORMATION_LITERAL_TOKENS
        return False

    def _select_candidates(self, candidates):
        if len(candidates) <= self.max_candidates:
            return candidates
        if self.selection_mode != "sample":
            return sorted(
                candidates,
                key=self._candidate_priority,
                reverse=True,
            )[:self.max_candidates]

        remaining = list(candidates)
        chosen = []
        while remaining and len(chosen) < self.max_candidates:
            weights = [self._proposal_weight(candidate) for candidate in remaining]
            total = sum(weights)
            if total <= 0:
                chosen.extend(remaining[: self.max_candidates - len(chosen)])
                break
            threshold = self.rng.random() * total
            cumulative = 0.0
            selected_index = len(remaining) - 1
            for index, weight in enumerate(weights):
                cumulative += weight
                if cumulative >= threshold:
                    selected_index = index
                    break
            chosen.append(remaining.pop(selected_index))
        return chosen

    def _proposal_weight(self, candidate):
        base_score = max(self._candidate_base_score(candidate), 1e-6)
        return base_score ** (1.0 / self.selection_temperature)

    def _candidate_base_score(self, candidate):
        if self.selector_model is not None:
            return max(candidate.get("selector_probability", 0.0), 1e-6)
        return max(candidate.get("confidence", 0.0), 1e-6)

    def _candidate_priority(self, candidate):
        if self.selector_model is not None:
            return (
                candidate.get("selector_probability", 0.0),
                candidate.get("selector_logit", 0.0),
                candidate.get("confidence", 0.0),
            )
        return (
            candidate.get("confidence", 0.0),
            0.0,
            0.0,
        )

    def _passes_relevance_gate(self, candidate):
        if not constants.pattern_relevance_gate:
            return True

        mapper = candidate.get("mapper")
        if mapper in {"previous_arg", "previous_similar_title"}:
            return True

        action_name = str(candidate.get("action_name", "") or "").lower()
        action_arg = str(candidate.get("action_arg", "") or "")
        normalized_arg = self._normalize_text(action_arg)
        if not normalized_arg:
            return False

        question = str(candidate.get("question", "") or "")
        previous_event = candidate.get("previous_event") or {}
        previous_observation = str(previous_event.get("observation", "") or "")
        similar_titles = candidate.get("similar_titles", []) or []

        if (
            constants.spec_strict_literal_search_relevance
            and action_name == "search"
            and str(mapper or "").lower() in {"literal", "literal_lookup_to_search"}
        ):
            return self._passes_strict_literal_search_relevance(
                action_arg=action_arg,
                question=question,
                previous_observation=previous_observation,
                similar_titles=similar_titles,
            )

        normalized_question = self._normalize_text(question)
        normalized_observation = self._normalize_text(previous_observation)
        if normalized_arg in normalized_question or normalized_arg in normalized_observation:
            return True
        for title in similar_titles:
            if normalized_arg == self._normalize_text(title):
                return True

        arg_tokens = self._tokenize(action_arg)
        question_tokens = set(self._tokenize(question))
        observation_tokens = set(self._tokenize(previous_observation))
        if not arg_tokens:
            return False

        if action_name == "lookup":
            return any(token in question_tokens or token in observation_tokens for token in arg_tokens)

        significant_tokens = [
            token for token in arg_tokens
            if token not in _COMMON_TOKENS and token not in _GENERIC_RELATION_TOKENS
        ]
        if not significant_tokens:
            return False

        overlap_with_question = sum(1 for token in set(significant_tokens) if token in question_tokens)
        overlap_with_observation = sum(1 for token in set(significant_tokens) if token in observation_tokens)
        return max(overlap_with_question, overlap_with_observation) >= 2

    def _passes_strict_literal_search_relevance(
        self,
        *,
        action_arg,
        question,
        previous_observation,
        similar_titles,
    ):
        arg_tokens = self._significant_search_tokens(action_arg)
        if not arg_tokens:
            return False
        context_tokens = (
            self._significant_search_tokens(question)
            | self._significant_search_tokens(previous_observation)
        )
        title_tokens = set()
        for title in similar_titles or []:
            title_tokens |= self._significant_search_tokens(title)
        context_tokens |= title_tokens
        if not context_tokens:
            return False

        overlap = arg_tokens & context_tokens
        non_numeric_overlap = {token for token in overlap if not token.isdigit()}
        if len(overlap) < constants.spec_literal_search_min_overlap_tokens:
            return False
        if len(non_numeric_overlap) < constants.spec_literal_search_min_non_numeric_overlap:
            return False
        overlap_ratio = len(overlap) / max(len(arg_tokens), 1)
        return overlap_ratio >= constants.spec_literal_search_min_overlap_ratio

    @staticmethod
    def _tokenize(text):
        if not text:
            return []
        return re.findall(r"[a-z0-9]+", str(text).lower())

    @classmethod
    def _normalize_text(cls, text):
        return " ".join(cls._tokenize(text))

    @classmethod
    def _significant_search_tokens(cls, text):
        return {
            token for token in cls._tokenize(text)
            if token not in _COMMON_TOKENS
            and token not in _GENERIC_RELATION_TOKENS
            and token not in _LOW_INFORMATION_LITERAL_TOKENS
        }


_COMMON_TOKENS = {
    "a", "an", "and", "are", "as", "at", "by", "did", "do", "does", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "that", "the", "their", "this",
    "to", "was", "were", "what", "when", "where", "which", "who", "whose",
}

_GENERIC_RELATION_TOKENS = {
    "album", "birth", "born", "built", "completed", "completion", "date", "death",
    "died", "film", "name", "nickname", "opened", "profession", "released", "series",
    "show", "singer", "song", "university", "year",
}

_LOW_INFORMATION_LITERAL_TOKENS = {
    "appearance", "appearances", "award", "awards", "character", "characters",
    "coach", "coached", "captain", "component", "director", "episode", "father",
    "leader", "length", "live", "lived", "location", "mother", "nationality",
    "office", "performance", "rehearsal", "remix", "remixed", "term", "transmitter",
}
