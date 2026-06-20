from __future__ import annotations

import math
import os
import random
import re

from .pattern_miner import build_events_from_trajectory, infer_arg_mapper
from .pattern_store import PatternRule, PatternStore, resolve_rule_arguments
from .utils import Utils


FEATURE_NAMES = [
    "bias",
    "rule_confidence",
    "rule_support_log",
    "context_support_log",
    "context_len",
    "target_search",
    "target_lookup",
    "target_finish",
    "mapper_literal",
    "mapper_previous_arg",
    "mapper_previous_similar_title",
    "arg_token_count_log",
    "question_arg_overlap_ratio",
    "previous_observation_arg_overlap_ratio",
    "arg_in_question",
    "arg_in_previous_observation",
    "arg_in_similar_titles",
    "arg_equals_previous_arg",
    "previous_action_search",
    "previous_action_lookup",
    "previous_action_finish",
    "previous_status_ok",
    "previous_status_miss",
    "previous_status_done",
]


class PatternSelectionModel:
    DEFAULT_HIDDEN_DIM = 16

    def __init__(
        self,
        architecture="mlp",
        weights=None,
        hidden_dim=None,
        w1=None,
        b1=None,
        w2=None,
        b2=0.0,
        random_seed=0,
    ):
        self.architecture = architecture or "mlp"
        self.hidden_dim = int(hidden_dim or self.DEFAULT_HIDDEN_DIM)
        self.random_seed = random_seed
        if self.architecture == "linear":
            self.weights = list(weights or [0.0] * len(FEATURE_NAMES))
            self.w1 = None
            self.b1 = None
            self.w2 = None
            self.b2 = 0.0
            return

        self.weights = None
        if w1 is not None and b1 is not None and w2 is not None:
            self.w1 = [list(row) for row in w1]
            self.b1 = list(b1)
            self.w2 = list(w2)
            self.b2 = float(b2)
        else:
            self.w1, self.b1, self.w2, self.b2 = self._init_mlp_params(
                self.hidden_dim,
                random_seed=self.random_seed,
            )

    def to_dict(self):
        payload = {
            "feature_names": list(FEATURE_NAMES),
            "architecture": self.architecture,
        }
        if self.architecture == "linear":
            payload["weights"] = list(self.weights)
            return payload
        payload.update(
            {
                "hidden_dim": self.hidden_dim,
                "w1": [list(row) for row in self.w1],
                "b1": list(self.b1),
                "w2": list(self.w2),
                "b2": self.b2,
            }
        )
        return payload

    @classmethod
    def from_dict(cls, data):
        architecture = data.get("architecture")
        if architecture is None and "weights" in data:
            weights = data.get("weights", [0.0] * len(FEATURE_NAMES))
            if len(weights) < len(FEATURE_NAMES):
                weights = list(weights) + [0.0] * (len(FEATURE_NAMES) - len(weights))
            elif len(weights) > len(FEATURE_NAMES):
                weights = list(weights[: len(FEATURE_NAMES)])
            return cls(architecture="linear", weights=weights)
        if architecture == "linear":
            weights = data.get("weights", [0.0] * len(FEATURE_NAMES))
            if len(weights) < len(FEATURE_NAMES):
                weights = list(weights) + [0.0] * (len(FEATURE_NAMES) - len(weights))
            elif len(weights) > len(FEATURE_NAMES):
                weights = list(weights[: len(FEATURE_NAMES)])
            return cls(architecture="linear", weights=weights)
        hidden_dim = int(data.get("hidden_dim", cls.DEFAULT_HIDDEN_DIM))
        return cls(
            architecture="mlp",
            hidden_dim=hidden_dim,
            w1=data.get("w1"),
            b1=data.get("b1"),
            w2=data.get("w2"),
            b2=data.get("b2", 0.0),
        )

    def save(self, path):
        Utils.save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path):
        return cls.from_dict(Utils.read_json(path))

    def clone(self):
        if self.architecture == "linear":
            return PatternSelectionModel(architecture="linear", weights=list(self.weights))
        return PatternSelectionModel(
            architecture="mlp",
            hidden_dim=self.hidden_dim,
            w1=[list(row) for row in self.w1],
            b1=list(self.b1),
            w2=list(self.w2),
            b2=self.b2,
            random_seed=self.random_seed,
        )

    def score_rule(self, rule: PatternRule):
        features = self.featurize({"rule": rule})
        return self.score_features(features)

    def score_features(self, features):
        if self.architecture == "linear":
            return sum(weight * value for weight, value in zip(self.weights, features))
        _, _, logit = self._forward(features)
        return logit

    def score_candidates(self, candidates):
        if not candidates:
            return []
        logits = [self.score_features(self.featurize(candidate)) for candidate in candidates]
        probs = self._softmax(logits)
        scored = []
        for candidate, probability, logit in zip(candidates, probs, logits):
            updated = dict(candidate)
            updated["selector_probability"] = probability
            updated["selector_logit"] = logit
            scored.append(updated)
        return scored

    def zero_grads(self):
        if self.architecture == "linear":
            return {"weights": [0.0] * len(FEATURE_NAMES)}
        return {
            "w1": [[0.0] * len(FEATURE_NAMES) for _ in range(self.hidden_dim)],
            "b1": [0.0] * self.hidden_dim,
            "w2": [0.0] * self.hidden_dim,
            "b2": 0.0,
        }

    def grad_logit(self, features):
        if self.architecture == "linear":
            return {"weights": list(features)}

        x, hidden, _ = self._forward(features)
        grads = self.zero_grads()
        for hidden_index in range(self.hidden_dim):
            grads["w2"][hidden_index] = hidden[hidden_index]
        grads["b2"] = 1.0

        for hidden_index in range(self.hidden_dim):
            delta = self.w2[hidden_index] * self._tanh_grad_from_output(hidden[hidden_index])
            grads["b1"][hidden_index] = delta
            for feature_index, feature_value in enumerate(x):
                grads["w1"][hidden_index][feature_index] = delta * feature_value
        return grads

    def add_scaled_grads(self, target, source, scale):
        if self.architecture == "linear":
            for index, value in enumerate(source["weights"]):
                target["weights"][index] += scale * value
            return target
        for hidden_index in range(self.hidden_dim):
            target["b1"][hidden_index] += scale * source["b1"][hidden_index]
            target["w2"][hidden_index] += scale * source["w2"][hidden_index]
            for feature_index in range(len(FEATURE_NAMES)):
                target["w1"][hidden_index][feature_index] += scale * source["w1"][hidden_index][feature_index]
        target["b2"] += scale * source["b2"]
        return target

    def apply_grads(self, grads, learning_rate, ascent=False):
        direction = 1.0 if ascent else -1.0
        if self.architecture == "linear":
            for index, gradient in enumerate(grads["weights"]):
                self.weights[index] += direction * learning_rate * gradient
            return
        for hidden_index in range(self.hidden_dim):
            self.b1[hidden_index] += direction * learning_rate * grads["b1"][hidden_index]
            self.w2[hidden_index] += direction * learning_rate * grads["w2"][hidden_index]
            for feature_index in range(len(FEATURE_NAMES)):
                self.w1[hidden_index][feature_index] += (
                    direction * learning_rate * grads["w1"][hidden_index][feature_index]
                )
        self.b2 += direction * learning_rate * grads["b2"]

    def _forward(self, features):
        x = list(features)
        hidden = []
        for hidden_index in range(self.hidden_dim):
            pre_activation = self.b1[hidden_index]
            pre_activation += sum(
                weight * value for weight, value in zip(self.w1[hidden_index], x)
            )
            hidden.append(math.tanh(pre_activation))
        logit = self.b2 + sum(weight * value for weight, value in zip(self.w2, hidden))
        return x, hidden, logit

    @staticmethod
    def _tanh_grad_from_output(output):
        return 1.0 - output * output

    @staticmethod
    def _init_mlp_params(hidden_dim, random_seed=0):
        rng = random.Random(random_seed)
        feature_dim = len(FEATURE_NAMES)
        scale = 0.08
        w1 = [
            [rng.uniform(-scale, scale) for _ in range(feature_dim)]
            for _ in range(hidden_dim)
        ]
        b1 = [0.0] * hidden_dim
        w2 = [rng.uniform(-scale, scale) for _ in range(hidden_dim)]
        b2 = 0.0
        return w1, b1, w2, b2

    @staticmethod
    def featurize(candidate):
        rule = candidate["rule"]
        target = rule.target.lower()
        mapper = rule.arg_mapper.kind
        action = candidate.get("action") or candidate.get("proposed_action") or ""
        action_arg = candidate.get("action_arg")
        if action_arg is None:
            _, parsed_arg = _parse_action(action)
            action_arg = parsed_arg or ""
        question = candidate.get("question", "")
        previous_event = candidate.get("previous_event") or {}
        previous_observation = previous_event.get("observation", "")
        previous_arg = previous_event.get("action_arg", "")
        previous_action_name = str(previous_event.get("action_name", "") or "").lower()
        previous_status = _event_status(previous_event)
        similar_titles = candidate.get("similar_titles")
        if similar_titles is None:
            similar_titles = previous_event.get("similar_titles", [])

        arg_tokens = _tokenize(action_arg)
        question_tokens = _tokenize(question)
        previous_observation_tokens = _tokenize(previous_observation)
        overlap_question = _overlap_ratio(arg_tokens, question_tokens)
        overlap_observation = _overlap_ratio(arg_tokens, previous_observation_tokens)
        action_arg_normalized = _normalize_text(action_arg)
        question_normalized = _normalize_text(question)
        previous_observation_normalized = _normalize_text(previous_observation)
        similar_title_match = _matches_any_title(action_arg_normalized, similar_titles)
        return [
            1.0,
            float(rule.confidence),
            math.log1p(max(rule.support, 0)),
            math.log1p(max(rule.context_support, 0)),
            float(len(rule.context)),
            1.0 if target == "search" else 0.0,
            1.0 if target == "lookup" else 0.0,
            1.0 if target == "finish" else 0.0,
            1.0 if mapper == "literal" else 0.0,
            1.0 if mapper == "previous_arg" else 0.0,
            1.0 if mapper == "previous_similar_title" else 0.0,
            math.log1p(len(arg_tokens)),
            overlap_question,
            overlap_observation,
            1.0 if action_arg_normalized and action_arg_normalized in question_normalized else 0.0,
            1.0
            if action_arg_normalized and action_arg_normalized in previous_observation_normalized
            else 0.0,
            1.0 if similar_title_match else 0.0,
            1.0 if action_arg_normalized and action_arg_normalized == _normalize_text(previous_arg) else 0.0,
            1.0 if previous_action_name == "search" else 0.0,
            1.0 if previous_action_name == "lookup" else 0.0,
            1.0 if previous_action_name == "finish" else 0.0,
            1.0 if previous_status == "ok" else 0.0,
            1.0 if previous_status == "miss" else 0.0,
            1.0 if previous_status == "done" else 0.0,
        ]

    @staticmethod
    def _softmax(logits):
        max_logit = max(logits)
        shifted = [math.exp(logit - max_logit) for logit in logits]
        total = sum(shifted)
        if total <= 0:
            return [1.0 / len(logits)] * len(logits)
        return [value / total for value in shifted]


def resolve_action_for_event(rule: PatternRule, previous_event):
    arguments = resolve_rule_arguments(rule, previous_event=previous_event, max_values=1)
    if not arguments:
        return None
    argument = arguments[0]
    return f"{rule.target}[{argument}]"


def resolve_actions_for_event(rule: PatternRule, previous_event, max_actions=3):
    return [
        f"{rule.target}[{argument}]"
        for argument in resolve_rule_arguments(rule, previous_event=previous_event, max_values=max_actions)
        if argument is not None
    ]


def build_selector_training_examples(base_path, pattern_store: PatternStore):
    examples = []
    for folder_name in os.listdir(base_path):
        normal_path = os.path.join(base_path, folder_name, "normalobs.json")
        if not os.path.exists(normal_path):
            continue
        normal_obs = Utils.read_json(normal_path)
        question = extract_question_from_prompt(normal_obs.get("prompt", ""))
        events = build_events_from_trajectory(normal_obs)
        if len(events) < 2:
            continue

        for target_idx in range(1, len(events)):
            previous_event = events[target_idx - 1]
            target_event = events[target_idx]
            history = [event["signature"] for event in events[:target_idx]]
            matched_rules = pattern_store.match(history, limit=32)
            if not matched_rules:
                continue

            labeled_mapper = infer_arg_mapper(
                previous_event["action"],
                previous_event["observation"],
                target_event["action"],
            )
            candidates = []
            positive_index = None
            for rule in matched_rules:
                proposed_actions = resolve_actions_for_event(rule, previous_event, max_actions=3)
                if not proposed_actions:
                    proposed_actions = [None]
                for proposed_action in proposed_actions:
                    candidate = {
                        "rule": rule,
                        "proposed_action": proposed_action,
                        "action": proposed_action,
                        "question": question,
                        "previous_event": previous_event,
                        "similar_titles": previous_event.get("similar_titles", []),
                    }
                    candidates.append(candidate)
                    if (
                        proposed_action is not None
                        and proposed_action.lower() == target_event["action"].lower()
                        and (
                            rule.rule_level != "full"
                            or (
                                rule.arg_mapper.kind == labeled_mapper.kind
                                and rule.arg_mapper.value == labeled_mapper.value
                                and rule.arg_mapper.index == labeled_mapper.index
                            )
                        )
                    ):
                        positive_index = len(candidates) - 1

            if positive_index is None:
                continue
            examples.append(
                {
                    "candidates": candidates,
                    "positive_index": positive_index,
                }
            )
    return examples


def train_pattern_selector(
    base_path,
    pattern_store: PatternStore,
    epochs=20,
    learning_rate=0.1,
    algorithm="supervised",
    clip_epsilon=0.2,
):
    if algorithm == "supervised":
        return train_pattern_selector_supervised(
            base_path,
            pattern_store,
            epochs=epochs,
            learning_rate=learning_rate,
        )
    if algorithm in {"ppo", "gppo"}:
        return train_pattern_selector_ppo(
            base_path,
            pattern_store,
            epochs=epochs,
            learning_rate=learning_rate,
            clip_epsilon=clip_epsilon,
            algorithm=algorithm,
        )
    raise ValueError(f"Unsupported selector algorithm: {algorithm}")


def train_pattern_selector_supervised(
    base_path,
    pattern_store: PatternStore,
    epochs=20,
    learning_rate=0.1,
):
    examples = build_selector_training_examples(base_path, pattern_store)
    model = PatternSelectionModel()
    if not examples:
        return model, {
            "num_examples": 0,
            "avg_loss": None,
            "algorithm": "supervised",
            "selector_architecture": model.architecture,
            "selector_hidden_dim": model.hidden_dim if model.architecture != "linear" else None,
        }

    total_loss = 0.0
    total_steps = 0
    for _ in range(max(1, epochs)):
        for example in examples:
            candidates = example["candidates"]
            positive_index = example["positive_index"]
            feature_matrix = [PatternSelectionModel.featurize(candidate) for candidate in candidates]
            logits = [model.score_features(features) for features in feature_matrix]
            probabilities = PatternSelectionModel._softmax(logits)
            total_loss += -math.log(max(probabilities[positive_index], 1e-9))
            total_steps += 1

            step_grads = model.zero_grads()
            for index, (features, probability) in enumerate(zip(feature_matrix, probabilities)):
                gradient_scale = probability - (1.0 if index == positive_index else 0.0)
                logit_grads = model.grad_logit(features)
                model.add_scaled_grads(step_grads, logit_grads, gradient_scale)
            model.apply_grads(step_grads, learning_rate, ascent=False)

    stats = {
        "num_examples": len(examples),
        "avg_loss": total_loss / max(total_steps, 1),
        "epochs": max(1, epochs),
        "learning_rate": learning_rate,
        "algorithm": "supervised",
        "selector_architecture": model.architecture,
        "selector_hidden_dim": model.hidden_dim if model.architecture != "linear" else None,
    }
    return model, stats


def train_pattern_selector_ppo(
    base_path,
    pattern_store: PatternStore,
    epochs=20,
    learning_rate=0.1,
    clip_epsilon=0.2,
    algorithm="ppo",
):
    examples = build_selector_training_examples(base_path, pattern_store)
    model = PatternSelectionModel()
    if not examples:
        return model, {
            "num_examples": 0,
            "avg_objective": None,
            "algorithm": algorithm,
            "selector_architecture": model.architecture,
            "selector_hidden_dim": model.hidden_dim if model.architecture != "linear" else None,
        }

    total_objective = 0.0
    total_steps = 0
    for _ in range(max(1, epochs)):
        old_model = model.clone()
        for example in examples:
            candidates = example["candidates"]
            feature_matrix = [PatternSelectionModel.featurize(candidate) for candidate in candidates]
            positive_index = example["positive_index"]

            old_logits = [old_model.score_features(features) for features in feature_matrix]
            new_logits = [model.score_features(features) for features in feature_matrix]
            old_probs = PatternSelectionModel._softmax(old_logits)
            new_probs = PatternSelectionModel._softmax(new_logits)

            rewards = [0.0] * len(candidates)
            rewards[positive_index] = 1.0
            advantages = _compute_advantages(rewards, algorithm)

            expected_logit_grads = model.zero_grads()
            for features, probability in zip(feature_matrix, new_probs):
                model.add_scaled_grads(
                    expected_logit_grads,
                    model.grad_logit(features),
                    probability,
                )

            step_gradient = model.zero_grads()
            step_objective = 0.0

            for index, (features, advantage) in enumerate(zip(feature_matrix, advantages)):
                old_prob = max(old_probs[index], 1e-9)
                new_prob = max(new_probs[index], 1e-9)
                ratio = new_prob / old_prob
                clipped_ratio = min(max(ratio, 1.0 - clip_epsilon), 1.0 + clip_epsilon)
                unclipped = ratio * advantage
                clipped = clipped_ratio * advantage
                surrogate = min(unclipped, clipped)
                step_objective += surrogate

                if unclipped <= clipped:
                    coeff = ratio * advantage
                    centered_grad = model.zero_grads()
                    model.add_scaled_grads(centered_grad, model.grad_logit(features), 1.0)
                    model.add_scaled_grads(centered_grad, expected_logit_grads, -1.0)
                    model.add_scaled_grads(step_gradient, centered_grad, coeff)

            scale = 1.0 / max(len(candidates), 1)
            model.apply_grads(step_gradient, learning_rate * scale, ascent=True)

            total_objective += step_objective * scale
            total_steps += 1

    stats = {
        "num_examples": len(examples),
        "avg_objective": total_objective / max(total_steps, 1),
        "epochs": max(1, epochs),
        "learning_rate": learning_rate,
        "clip_epsilon": clip_epsilon,
        "algorithm": algorithm,
        "selector_architecture": model.architecture,
        "selector_hidden_dim": model.hidden_dim if model.architecture != "linear" else None,
    }
    return model, stats


def _compute_advantages(rewards, algorithm):
    mean_reward = sum(rewards) / max(len(rewards), 1)
    centered = [reward - mean_reward for reward in rewards]
    if algorithm != "gppo":
        return centered
    variance = sum(value * value for value in centered) / max(len(centered), 1)
    std = math.sqrt(max(variance, 1e-9))
    return [value / std for value in centered]


def extract_question_from_prompt(prompt):
    if not prompt:
        return ""
    marker = "Question:"
    index = prompt.rfind(marker)
    if index < 0:
        return ""
    tail = prompt[index + len(marker):]
    return tail.splitlines()[0].strip()


def _parse_action(action):
    if not action or "[" not in action or not action.endswith("]"):
        return None, None
    index = action.find("[")
    return action[:index].strip().lower(), action[index + 1:-1].strip()


def _tokenize(text):
    if not text:
        return []
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _normalize_text(text):
    return " ".join(_tokenize(text))


def _overlap_ratio(left_tokens, right_tokens):
    if not left_tokens:
        return 0.0
    right = set(right_tokens)
    if not right:
        return 0.0
    overlap = sum(1 for token in set(left_tokens) if token in right)
    return overlap / max(len(set(left_tokens)), 1)


def _matches_any_title(action_arg, titles):
    if not action_arg:
        return False
    for title in titles or []:
        if action_arg == _normalize_text(title):
            return True
    return False


def _event_status(event):
    signature = event.get("signature", "")
    if ":" in signature:
        return signature.rsplit(":", 1)[-1].lower()
    if event.get("done"):
        return "done"
    return "ok"
