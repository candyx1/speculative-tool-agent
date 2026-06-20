from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

from . import constants


def _safe_float(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default=0):
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass
class OnlineBucket:
    hits: float = 0.0
    misses: float = 0.0
    matches: float = 0.0
    ready: float = 0.0
    executed: float = 0.0
    saved_time: float = 0.0
    wasted_time: float = 0.0

    def hit_rate(self, prior_hits=1.0, prior_misses=3.0):
        return (self.hits + prior_hits) / (
            self.hits + self.misses + prior_hits + prior_misses
        )

    def ready_rate(self):
        if self.executed <= 0:
            return 0.0
        return self.ready / self.executed

    def net_time(self):
        return self.saved_time - self.wasted_time


class CandidateLevelLearner:
    """Online utility model for individual speculative candidates.

    The learner treats each candidate as a feature bundle and learns simple
    posterior hit/waste estimates by rule, mapper, action type, and source. It
    intentionally stays lightweight so it can run in the hot path.
    """

    def __init__(self):
        self.buckets = {
            "rule": {},
            "mapper": {},
            "action_type": {},
            "source": {},
        }
        self.global_bucket = OnlineBucket()

    def _bucket(self, namespace, key):
        key = str(key or "unknown")
        return self.buckets[namespace].setdefault(key, OnlineBucket())

    def score_candidate(self, candidate, base_score):
        if not constants.spec_adaptive_candidate_learner_enabled:
            return dict(base_score)

        action_type = str(candidate.get("action_name") or candidate.get("action_type") or "").capitalize()
        mapper = str(candidate.get("mapper") or "unknown")
        source = str(candidate.get("source") or "pattern")
        rule_key = str(base_score.get("rule_key") or candidate.get("rule_key") or "unknown")

        priors = [
            self.global_bucket.hit_rate(
                constants.spec_adaptive_prior_hits,
                constants.spec_adaptive_prior_misses,
            ),
            self._bucket("rule", rule_key).hit_rate(
                constants.spec_adaptive_prior_hits,
                constants.spec_adaptive_prior_misses,
            ),
            self._bucket("mapper", mapper).hit_rate(
                constants.spec_adaptive_prior_hits,
                constants.spec_adaptive_prior_misses,
            ),
            self._bucket("action_type", action_type).hit_rate(
                constants.spec_adaptive_prior_hits,
                constants.spec_adaptive_prior_misses,
            ),
            self._bucket("source", source).hit_rate(
                constants.spec_adaptive_prior_hits,
                constants.spec_adaptive_prior_misses,
            ),
        ]
        learned_p_hit = sum(priors) / len(priors)
        base_p_hit = _safe_float(base_score.get("p_hit"))
        blend = max(0.0, min(1.0, constants.spec_adaptive_candidate_blend))
        p_hit = (1.0 - blend) * base_p_hit + blend * learned_p_hit

        saved_latency = _safe_float(base_score.get("estimated_saved_latency"))
        waste_cost = _safe_float(base_score.get("estimated_spec_cost"))
        risk_penalty = _safe_float(base_score.get("risk_penalty"))
        expected_gain = p_hit * saved_latency - (1.0 - p_hit) * waste_cost - risk_penalty
        if action_type.lower() == "search":
            expected_gain += constants.spec_search_candidate_bonus

        observed_net = self._observed_net_bias(rule_key, mapper, action_type, source)
        expected_gain += constants.spec_adaptive_observed_net_weight * observed_net

        payload = dict(base_score)
        payload.update({
            "p_hit": max(0.0, min(1.0, p_hit)),
            "expected_gain": expected_gain,
            "adaptive_base_p_hit": base_p_hit,
            "adaptive_learned_p_hit": learned_p_hit,
            "adaptive_observed_net_bias": observed_net,
            "adaptive_learner_enabled": True,
        })
        return payload

    def _observed_net_bias(self, rule_key, mapper, action_type, source):
        buckets = [
            self.global_bucket,
            self._bucket("rule", rule_key),
            self._bucket("mapper", mapper),
            self._bucket("action_type", action_type),
            self._bucket("source", source),
        ]
        values = []
        for bucket in buckets:
            total = bucket.hits + bucket.misses
            if total > 0:
                values.append(bucket.net_time() / max(total, 1.0))
        if not values:
            return 0.0
        return sum(values) / len(values)

    def observe(self, records):
        if not constants.spec_adaptive_candidate_learner_enabled:
            return
        for record in records or []:
            if record.get("event_type") == "filter":
                continue
            if not record.get("executed"):
                continue
            action_type = str(record.get("action_type") or "unknown").capitalize()
            mapper = str(record.get("mapper") or "unknown")
            source = str(record.get("source") or "pattern")
            rule_key = str(record.get("rule_key") or "unknown")
            hit = bool(record.get("hit") or record.get("env_promoted"))
            matched = bool(record.get("candidate_match"))
            ready = bool(record.get("ready_at_commit"))
            saved = _safe_float(record.get("saved_time_estimate"))
            wasted = _safe_float(record.get("tool_time")) if record.get("wasted") else 0.0
            for bucket in (
                self.global_bucket,
                self._bucket("rule", rule_key),
                self._bucket("mapper", mapper),
                self._bucket("action_type", action_type),
                self._bucket("source", source),
            ):
                bucket.executed += 1.0
                bucket.ready += 1.0 if ready else 0.0
                bucket.matches += 1.0 if matched else 0.0
                bucket.hits += 1.0 if hit else 0.0
                bucket.misses += 0.0 if hit else 1.0
                bucket.saved_time += saved
                bucket.wasted_time += wasted

    def snapshot(self, limit=20):
        def serialize_bucket(bucket):
            return {
                "hits": bucket.hits,
                "misses": bucket.misses,
                "executed": bucket.executed,
                "ready": bucket.ready,
                "hit_rate": bucket.hit_rate(
                    constants.spec_adaptive_prior_hits,
                    constants.spec_adaptive_prior_misses,
                ),
                "ready_rate": bucket.ready_rate(),
                "saved_time": bucket.saved_time,
                "wasted_time": bucket.wasted_time,
                "net_time": bucket.net_time(),
            }

        output = {"global": serialize_bucket(self.global_bucket)}
        for namespace, buckets in self.buckets.items():
            ranked = sorted(
                buckets.items(),
                key=lambda item: (item[1].net_time(), item[1].hits, -item[1].wasted_time),
                reverse=True,
            )[:limit]
            output[namespace] = {key: serialize_bucket(bucket) for key, bucket in ranked}
        return output


@dataclass
class StepDecision:
    enter: bool
    max_candidates: int
    allowed_action_names: tuple[str, ...]
    min_expected_gain: float
    wait_timeout: float
    reason: str
    mode: str


class StepLevelController:
    """Adaptive per-step budget controller.

    It consumes recent candidate outcomes and adjusts how aggressive speculative
    execution should be on the next step.
    """

    def __init__(self):
        self.recent_records = deque(maxlen=max(1, constants.spec_adaptive_step_window))
        self.decisions = []

    def plan(self, *, step_index, history_length):
        base_top_k = max(1, int(constants.pattern_pre_spec_top_k))
        allowed_actions = tuple(constants.pattern_pre_spec_allowed_actions)
        wait_timeout = float(constants.spec_pre_tool_wait_timeout)
        min_expected_gain = float(constants.spec_min_expected_gain)
        mode = "steady"
        reason = "default"

        if not constants.spec_adaptive_step_controller_enabled:
            return StepDecision(
                enter=True,
                max_candidates=base_top_k,
                allowed_action_names=allowed_actions,
                min_expected_gain=min_expected_gain,
                wait_timeout=wait_timeout,
                reason="disabled",
                mode="static",
            )

        stats = self._recent_stats()
        max_candidates = base_top_k
        enter = True

        if stats["executed"] >= constants.spec_adaptive_min_records_for_control:
            if stats["hit_rate"] < constants.spec_adaptive_low_hit_rate:
                max_candidates = max(constants.spec_adaptive_min_top_k, base_top_k - 1)
                min_expected_gain += constants.spec_adaptive_gain_floor_step
                mode = "conserve"
                reason = "recent_hit_rate_low"
            elif stats["hit_rate"] >= constants.spec_adaptive_high_hit_rate and stats["net_time"] >= 0:
                max_candidates = min(constants.spec_adaptive_max_top_k, base_top_k + 1)
                mode = "expand"
                reason = "recent_net_gain_positive"

            if stats["ready_rate"] < constants.spec_adaptive_low_ready_rate:
                wait_timeout = min(
                    constants.spec_adaptive_max_wait_timeout,
                    wait_timeout + constants.spec_adaptive_wait_timeout_step,
                )
                if mode == "steady":
                    mode = "wait_for_ready"
                    reason = "recent_ready_rate_low"

            search = stats["by_action"].get("Search", {})
            lookup = stats["by_action"].get("Lookup", {})
            if (
                search.get("executed", 0) >= constants.spec_adaptive_min_records_for_control
                and search.get("hit_rate", 0.0) < constants.spec_adaptive_search_disable_hit_rate
                and search.get("wasted_time", 0.0) > search.get("saved_time", 0.0)
            ):
                allowed_actions = tuple(
                    action for action in allowed_actions if str(action).lower() != "search"
                ) or ("lookup",)
                mode = "lookup_only"
                reason = "recent_search_waste_high"
            elif (
                lookup.get("executed", 0) >= constants.spec_adaptive_min_records_for_control
                and lookup.get("hit_rate", 0.0) < constants.spec_adaptive_lookup_disable_hit_rate
                and lookup.get("wasted_time", 0.0) > lookup.get("saved_time", 0.0)
            ):
                allowed_actions = tuple(
                    action for action in allowed_actions if str(action).lower() != "lookup"
                ) or ("search",)
                mode = "search_only"
                reason = "recent_lookup_waste_high"

            if stats["executed"] >= constants.spec_adaptive_min_records_for_control * 2:
                if stats["hit_rate"] == 0.0 and stats["net_time"] < 0:
                    enter = bool(constants.spec_adaptive_keep_exploring_on_zero_hits)
                    mode = "explore" if enter else "closed"
                    reason = "zero_hits_net_negative"

        decision = StepDecision(
            enter=enter,
            max_candidates=max_candidates,
            allowed_action_names=allowed_actions,
            min_expected_gain=min_expected_gain,
            wait_timeout=wait_timeout,
            reason=reason,
            mode=mode,
        )
        self.decisions.append({
            "step": step_index,
            "history_length": history_length,
            "enter": decision.enter,
            "max_candidates": decision.max_candidates,
            "allowed_action_names": list(decision.allowed_action_names),
            "min_expected_gain": decision.min_expected_gain,
            "wait_timeout": decision.wait_timeout,
            "reason": decision.reason,
            "mode": decision.mode,
            "recent": stats,
        })
        return decision

    def observe(self, records):
        if not constants.spec_adaptive_step_controller_enabled:
            return
        for record in records or []:
            if record.get("event_type") == "filter":
                continue
            if record.get("executed"):
                self.recent_records.append(record)

    def _recent_stats(self):
        records = list(self.recent_records)
        executed = len(records)
        hits = sum(1 for record in records if record.get("hit") or record.get("env_promoted"))
        ready = sum(1 for record in records if record.get("ready_at_commit"))
        saved = sum(_safe_float(record.get("saved_time_estimate")) for record in records)
        wasted = sum(
            _safe_float(record.get("tool_time"))
            for record in records
            if record.get("wasted")
        )
        by_action = {}
        for record in records:
            action = str(record.get("action_type") or "unknown").capitalize()
            bucket = by_action.setdefault(
                action,
                {"executed": 0, "hits": 0, "ready": 0, "saved_time": 0.0, "wasted_time": 0.0},
            )
            bucket["executed"] += 1
            bucket["hits"] += 1 if record.get("hit") or record.get("env_promoted") else 0
            bucket["ready"] += 1 if record.get("ready_at_commit") else 0
            bucket["saved_time"] += _safe_float(record.get("saved_time_estimate"))
            if record.get("wasted"):
                bucket["wasted_time"] += _safe_float(record.get("tool_time"))
        for bucket in by_action.values():
            bucket["hit_rate"] = bucket["hits"] / bucket["executed"] if bucket["executed"] else 0.0
            bucket["ready_rate"] = bucket["ready"] / bucket["executed"] if bucket["executed"] else 0.0
        return {
            "executed": executed,
            "hits": hits,
            "ready": ready,
            "hit_rate": hits / executed if executed else 0.0,
            "ready_rate": ready / executed if executed else 0.0,
            "saved_time": saved,
            "wasted_time": wasted,
            "net_time": saved - wasted,
            "by_action": by_action,
        }

    def snapshot(self):
        return {
            "recent": self._recent_stats(),
            "decisions": list(self.decisions[-constants.spec_adaptive_decision_log_limit:]),
        }


class ExperimentLevelAutoTuner:
    """Summary-level model-selection tuner.

    The tuner builds a compact empirical model from telemetry and evaluates a
    grid of candidate configs with an uncertainty-penalized utility estimate.
    This avoids hard action-type switches driven by one threshold and makes the
    recommendation a small counterfactual search problem.
    """

    def recommend(self, summary):
        monitor = summary.get("spec_monitor_stats") or {}
        lifecycle = monitor.get("lifecycle") or {}
        calibration = monitor.get("expected_gain_calibration") or {}
        by_action = monitor.get("by_action_type") or {}
        by_mapper = monitor.get("by_mapper") or {}
        timing = summary.get("timing_debug_avg_per_sample") or {}

        candidate_records = _safe_int(summary.get("spec_candidate_records"))
        hit_rate = _safe_float(summary.get("spec_candidate_hit_rate"))
        ready_rate = _safe_float(summary.get("spec_candidate_ready_rate"))
        avg_time = _safe_float(summary.get("avg_time_per_sample"))
        net_tool = _safe_float(timing.get("spec_net_tool_time_estimate"))
        actual_hit_rate = _safe_float(calibration.get("actual_hit_rate"), hit_rate)
        avg_p_hit = _safe_float(calibration.get("avg_p_hit"))
        calibration_gap = avg_p_hit - actual_hit_rate

        action_models = self._build_action_models(by_action)
        mapper_models = self._build_group_models(by_mapper)
        candidates = self._candidate_configs(action_models, calibration_gap)
        scored = [
            self._score_config(
                config,
                action_models=action_models,
                mapper_models=mapper_models,
                observed={
                    "candidate_records": candidate_records,
                    "hit_rate": hit_rate,
                    "ready_rate": ready_rate,
                    "net_tool": net_tool,
                    "avg_time": avg_time,
                    "calibration_gap": calibration_gap,
                },
            )
            for config in candidates
        ]
        scored.sort(key=lambda item: item["utility"], reverse=True)
        best = scored[0] if scored else {"config": self._current_config(), "utility": 0.0, "rationale": []}
        current = self._current_config()
        patch = {
            key: value
            for key, value in best["config"].items()
            if current.get(key) != value
        }
        confidence = self._recommendation_confidence(best, scored, candidate_records)
        rationale = best.get("rationale") or ["no_change_recommended"]

        return {
            "enabled": bool(constants.spec_adaptive_experiment_tuner_enabled),
            "algorithm": "counterfactual_config_search_v1",
            "confidence": confidence,
            "config_patch": patch,
            "rationale": rationale,
            "candidate_ranking": scored[: constants.spec_adaptive_autotune_max_candidates],
            "empirical_action_models": action_models,
            "empirical_mapper_models": mapper_models,
            "observed": {
                "candidate_records": candidate_records,
                "candidate_hit_rate": hit_rate,
                "candidate_ready_rate": ready_rate,
                "avg_time_per_sample": avg_time,
                "net_tool_time_per_sample": net_tool,
                "lifecycle": lifecycle,
                "calibration_gap": calibration_gap,
            },
        }

    def _current_config(self):
        return {
            "pattern_pre_spec_top_k": int(constants.pattern_pre_spec_top_k),
            "spec_min_expected_gain": float(constants.spec_min_expected_gain),
            "spec_pre_tool_wait_timeout": float(constants.spec_pre_tool_wait_timeout),
            "pattern_pre_spec_allowed_actions": [
                str(action).lower() for action in constants.pattern_pre_spec_allowed_actions
            ],
            "spec_adaptive_candidate_blend": float(constants.spec_adaptive_candidate_blend),
        }

    def _build_action_models(self, by_action):
        models = {}
        for action_name in ("Search", "Lookup"):
            stats = by_action.get(action_name) or by_action.get(action_name.lower()) or {}
            selected = _safe_float(stats.get("selected"))
            executed = _safe_float(stats.get("executed"))
            generated = _safe_float(stats.get("records"))
            hits = _safe_float(stats.get("hit"))
            matches = _safe_float(stats.get("matched"))
            ready = _safe_float(stats.get("ready"))
            saved = _safe_float(stats.get("saved_time_sum"))
            wasted = _safe_float(stats.get("wasted_tool_time_sum"))
            denom = max(executed, selected, 0.0)
            hit_rate = self._posterior_mean(hits, denom - hits, 1.0, 4.0)
            match_rate = self._posterior_mean(matches, denom - matches, 1.0, 4.0)
            ready_rate = self._posterior_mean(ready, max(executed - ready, 0.0), 2.0, 2.0)
            avg_saved = saved / max(hits, 1.0)
            avg_waste = wasted / max(max(ready - hits, 0.0), 1.0)
            selected_rate = selected / max(generated, 1.0)
            uncertainty = self._uncertainty(denom)
            models[action_name.lower()] = {
                "generated": generated,
                "selected": selected,
                "executed": executed,
                "hits": hits,
                "matches": matches,
                "ready": ready,
                "hit_rate": hit_rate,
                "match_rate": match_rate,
                "ready_rate": ready_rate,
                "avg_saved_time": avg_saved,
                "avg_waste_time": avg_waste,
                "net_time": saved - wasted,
                "selected_rate": selected_rate,
                "uncertainty": uncertainty,
            }
        return models

    def _build_group_models(self, groups):
        models = {}
        for key, stats in groups.items():
            selected = _safe_float(stats.get("selected"))
            executed = _safe_float(stats.get("executed"))
            hits = _safe_float(stats.get("hit"))
            ready = _safe_float(stats.get("ready"))
            saved = _safe_float(stats.get("saved_time_sum"))
            wasted = _safe_float(stats.get("wasted_tool_time_sum"))
            denom = max(executed, selected, 0.0)
            if denom <= 0:
                continue
            models[str(key)] = {
                "executed": executed,
                "hit_rate": self._posterior_mean(hits, denom - hits, 1.0, 4.0),
                "ready_rate": self._posterior_mean(ready, max(executed - ready, 0.0), 2.0, 2.0),
                "net_time": saved - wasted,
                "uncertainty": self._uncertainty(denom),
            }
        return models

    def _candidate_configs(self, action_models, calibration_gap):
        current = self._current_config()
        top_ks = sorted({
            constants.spec_adaptive_min_top_k,
            current["pattern_pre_spec_top_k"],
            max(constants.spec_adaptive_min_top_k, current["pattern_pre_spec_top_k"] - 1),
            min(constants.spec_adaptive_max_top_k, current["pattern_pre_spec_top_k"] + 1),
            constants.spec_adaptive_max_top_k,
        })
        gain_floors = sorted({
            round(current["spec_min_expected_gain"], 4),
            round(current["spec_min_expected_gain"] + constants.spec_adaptive_gain_floor_step, 4),
            round(max(0.0, current["spec_min_expected_gain"] - constants.spec_adaptive_gain_floor_step), 4),
        })
        wait_timeouts = sorted({
            round(current["spec_pre_tool_wait_timeout"], 4),
            round(min(
                constants.spec_adaptive_max_wait_timeout,
                current["spec_pre_tool_wait_timeout"] + constants.spec_adaptive_wait_timeout_step,
            ), 4),
            round(max(0.0, current["spec_pre_tool_wait_timeout"] - constants.spec_adaptive_wait_timeout_step), 4),
        })
        blend_delta = 0.1 if calibration_gap > 0 else -0.1
        blends = sorted({
            round(current["spec_adaptive_candidate_blend"], 4),
            round(max(0.0, min(1.0, current["spec_adaptive_candidate_blend"] + blend_delta)), 4),
        })
        action_sets = [
            ["search", "lookup"],
            ["search"],
            ["lookup"],
        ]
        configs = []
        for top_k in top_ks:
            for gain_floor in gain_floors:
                for wait_timeout in wait_timeouts:
                    for blend in blends:
                        for allowed in action_sets:
                            if not self._action_set_has_support(allowed, action_models):
                                continue
                            configs.append({
                                "pattern_pre_spec_top_k": top_k,
                                "spec_min_expected_gain": gain_floor,
                                "spec_pre_tool_wait_timeout": wait_timeout,
                                "pattern_pre_spec_allowed_actions": allowed,
                                "spec_adaptive_candidate_blend": blend,
                            })
        return configs

    def _action_set_has_support(self, allowed, action_models):
        for action in allowed:
            model = action_models.get(str(action).lower()) or {}
            if model.get("generated", 0.0) > 0:
                return True
        return True

    def _score_config(self, config, *, action_models, mapper_models, observed):
        allowed = [str(action).lower() for action in config["pattern_pre_spec_allowed_actions"]]
        top_k = max(1, int(config["pattern_pre_spec_top_k"]))
        gain_floor = float(config["spec_min_expected_gain"])
        wait_timeout = float(config["spec_pre_tool_wait_timeout"])
        blend = float(config["spec_adaptive_candidate_blend"])

        action_scores = []
        for action in allowed:
            model = action_models.get(action, {})
            if not model:
                continue
            action_scores.append(self._action_utility(action, model, gain_floor, blend))
        if not action_scores:
            action_scores.append({
                "action": "none",
                "utility": -1.0,
                "expected_hit_rate": 0.0,
                "expected_ready_rate": 0.0,
                "expected_net_time": -1.0,
                "uncertainty": 1.0,
            })

        action_scores.sort(key=lambda item: item["utility"], reverse=True)
        selected_action_scores = action_scores[: min(len(action_scores), max(1, top_k))]
        expected_hit_rate = sum(item["expected_hit_rate"] for item in selected_action_scores) / len(selected_action_scores)
        expected_ready_rate = self._wait_adjusted_ready_rate(
            sum(item["expected_ready_rate"] for item in selected_action_scores) / len(selected_action_scores),
            wait_timeout,
        )
        expected_net_time = sum(item["expected_net_time"] for item in selected_action_scores)
        uncertainty = sum(item["uncertainty"] for item in selected_action_scores) / len(selected_action_scores)
        exploration = self._exploration_bonus(action_scores)
        top_k_penalty = 0.02 * max(0, top_k - len(selected_action_scores))

        utility = (
            constants.spec_adaptive_autotune_objective_latency_weight * expected_net_time
            + constants.spec_adaptive_autotune_objective_hit_weight * expected_hit_rate
            + constants.spec_adaptive_autotune_objective_ready_weight * expected_ready_rate
            + constants.spec_adaptive_autotune_objective_explore_weight * exploration
            - constants.spec_adaptive_autotune_uncertainty_weight * uncertainty
            - top_k_penalty
        )

        rationale = self._config_rationale(
            config,
            action_scores,
            expected_hit_rate,
            expected_ready_rate,
            expected_net_time,
            observed,
        )
        return {
            "config": config,
            "utility": utility,
            "expected_hit_rate": expected_hit_rate,
            "expected_ready_rate": expected_ready_rate,
            "expected_net_time": expected_net_time,
            "uncertainty": uncertainty,
            "exploration_bonus": exploration,
            "action_scores": action_scores,
            "rationale": rationale,
        }

    def _action_utility(self, action, model, gain_floor, blend):
        hit_rate = _safe_float(model.get("hit_rate"))
        ready_rate = _safe_float(model.get("ready_rate"))
        avg_saved = _safe_float(model.get("avg_saved_time"))
        avg_waste = _safe_float(model.get("avg_waste_time"))
        net_time = hit_rate * avg_saved - (1.0 - hit_rate) * ready_rate * avg_waste
        gain_penalty = max(0.0, gain_floor) * (1.0 - hit_rate)
        blend_penalty = 0.05 * abs(blend - constants.spec_adaptive_candidate_blend)
        uncertainty = _safe_float(model.get("uncertainty"))
        utility = (
            net_time
            + 0.5 * hit_rate
            + 0.1 * ready_rate
            - gain_penalty
            - blend_penalty
            - 0.2 * uncertainty
        )
        return {
            "action": action,
            "utility": utility,
            "expected_hit_rate": hit_rate,
            "expected_ready_rate": ready_rate,
            "expected_net_time": net_time,
            "uncertainty": uncertainty,
            "gain_penalty": gain_penalty,
        }

    def _wait_adjusted_ready_rate(self, ready_rate, wait_timeout):
        base_wait = max(float(constants.spec_pre_tool_wait_timeout), 1e-6)
        if wait_timeout <= base_wait:
            return ready_rate
        lift = 1.0 - math.exp(-(wait_timeout - base_wait) / max(base_wait, 1e-6))
        return min(1.0, ready_rate + (1.0 - ready_rate) * 0.35 * lift)

    def _exploration_bonus(self, action_scores):
        if not action_scores:
            return 0.0
        return sum(item["uncertainty"] for item in action_scores) / len(action_scores)

    def _config_rationale(self, config, action_scores, hit_rate, ready_rate, net_time, observed):
        rationale = []
        allowed = config["pattern_pre_spec_allowed_actions"]
        if len(allowed) == 1:
            rationale.append(f"best_counterfactual_action_set_{allowed[0]}")
        if config["pattern_pre_spec_top_k"] > constants.pattern_pre_spec_top_k:
            rationale.append("counterfactual_utility_prefers_more_candidates")
        elif config["pattern_pre_spec_top_k"] < constants.pattern_pre_spec_top_k:
            rationale.append("counterfactual_utility_prefers_fewer_candidates")
        if config["spec_pre_tool_wait_timeout"] > constants.spec_pre_tool_wait_timeout:
            rationale.append("ready_rate_utility_supports_more_wait")
        if config["spec_min_expected_gain"] > constants.spec_min_expected_gain:
            rationale.append("gain_floor_reduces_low_utility_candidates")
        if config["spec_adaptive_candidate_blend"] > constants.spec_adaptive_candidate_blend:
            rationale.append("online_calibration_should_have_more_weight")
        elif config["spec_adaptive_candidate_blend"] < constants.spec_adaptive_candidate_blend:
            rationale.append("base_score_should_have_more_weight")
        if net_time >= observed.get("net_tool", 0.0):
            rationale.append("expected_net_time_not_worse_than_observed")
        if not rationale:
            rationale.append("current_config_near_best_counterfactual")
        return rationale

    def _recommendation_confidence(self, best, scored, candidate_records):
        candidate_records = _safe_float(candidate_records)
        if not scored or candidate_records < max(5, constants.spec_adaptive_autotune_min_candidates / 2):
            return "low"
        if len(scored) == 1:
            return "medium"
        utility_gap = _safe_float(scored[0].get("utility")) - _safe_float(scored[1].get("utility"))
        uncertainty = _safe_float(best.get("uncertainty"))
        if candidate_records >= constants.spec_adaptive_autotune_min_candidates and utility_gap > 0.2 and uncertainty < 0.25:
            return "high"
        if utility_gap > 0.05:
            return "medium"
        return "low"

    @staticmethod
    def _posterior_mean(successes, failures, prior_successes, prior_failures):
        successes = max(0.0, _safe_float(successes))
        failures = max(0.0, _safe_float(failures))
        return (successes + prior_successes) / (
            successes + failures + prior_successes + prior_failures
        )

    @staticmethod
    def _uncertainty(count):
        return 1.0 / math.sqrt(max(_safe_float(count), 0.0) + 1.0)


class AdaptiveSpecController:
    def __init__(self):
        self.candidate_learner = CandidateLevelLearner()
        self.step_controller = StepLevelController()
        self.experiment_tuner = ExperimentLevelAutoTuner()

    def score_candidate(self, candidate, base_score):
        return self.candidate_learner.score_candidate(candidate, base_score)

    def plan_step(self, *, step_index, history_length):
        return self.step_controller.plan(step_index=step_index, history_length=history_length)

    def observe_step(self, records):
        self.candidate_learner.observe(records)
        self.step_controller.observe(records)

    def snapshot(self):
        return {
            "candidate_learner": self.candidate_learner.snapshot(),
            "step_controller": self.step_controller.snapshot(),
        }

    def recommend(self, summary):
        return self.experiment_tuner.recommend(summary)
