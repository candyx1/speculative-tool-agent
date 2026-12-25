"""Discrete hazards for survival, first reuse and normal task end."""

import gzip
import itertools
import json
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import CHECKPOINT
from .state import NAMES, facts

ALLOWED = {
    "task",
    "history",
    "step_idx",
    "reserved_images",
    "candidate_environment",
    "readiness_verified_by_prior_execution",
}
DEFAULT_EDGES = [0, 5, 10, 15, 20, 30, 45, 60, 90, 120]


def tokens(text):
    text = re.sub(r"projects/[^/\s]+", "projects/PROJECT", str(text))
    return re.findall(r"[a-z_][a-z0-9_.-]*|[\u4e00-\u9fff]", text.lower())


def features(data):
    if set(data) - ALLOWED:
        raise ValueError("Unapproved causal feature")
    result = Counter()

    def segment(role, text):
        words = tokens(text)
        result.update(role + ":" + word for word in words)
        result.update(role + ":" + left + " " + right for left, right in itertools.pairwise(words))

    segment(
        "task", data["task"] + "\nRetention candidate environment: " + data["candidate_environment"]
    )
    for alias in data["reserved_images"]:
        result["reserved:" + alias] = 1
    result["reserved_count:" + str(len(data["reserved_images"]))] = 1
    ordinary, memory = [], None
    for raw in data["history"]:
        try:
            event = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("tool") == "working_memory":
            try:
                candidate = json.loads(event.get("observation", "{}"))
                if isinstance(candidate, dict):
                    memory = candidate
            except (ValueError, TypeError):
                result["memory:invalid"] = 1
        else:
            ordinary.append(event)
    for age, event in enumerate(reversed(ordinary[-3:])):
        role = "recent" + str(age)
        segment(role, str(event.get("tool", "")) + " " + str(event.get("status", "")))
        segment(role, str(event.get("observation", ""))[:2000])
    if memory is not None:
        result["memory:valid"] = 1
        for document in memory.get("documents", {}).values():
            segment("document", document)
        changes = memory.get("changes", [])[-2:]
        checks = memory.get("checks", [])[-2:]
        for age, change in enumerate(reversed(changes)):
            segment(
                "edit" + str(age), str(change.get("path", "")) + "\n" + str(change.get("diff", ""))
            )
        for age, check in enumerate(reversed(checks)):
            segment("check" + str(age), check.get("tool", ""))
            segment("check_args" + str(age), json.dumps(check.get("args", {}), sort_keys=True))
            segment("check_result" + str(age), check.get("output", ""))
            result[f"check_status{age}:{check.get('tool', '')}:{bool(check.get('ok'))}"] = 1
        # Cross-features are public progress facts, not mapped environment
        # targets. Their predictive sign and magnitude are learned from data.
        if changes and checks:
            suffix = str(changes[-1].get("path", "")).rsplit(".", 1)[-1]
            check = checks[-1]
            result[f"edit_check:{suffix}:{check.get('tool', '')}:{bool(check.get('ok'))}"] = 1
        result["has_edit:" + str(bool(changes))] = 1
        result["has_check:" + str(bool(checks))] = 1
    return result


@dataclass
class ProgressVectorizer:
    vocab: list
    idf: list

    def __post_init__(self):
        self.index = {v: i for i, v in enumerate(self.vocab)}

    def transform(self, rows):
        index = self.index
        x = np.zeros((len(rows), len(index) + 1), np.float32)
        for i, row in enumerate(rows):
            for key, count in features(row).items():
                if key in index:
                    x[i, index[key]] = (1 + np.log(count)) * self.idf[index[key]]
        x /= np.maximum(np.linalg.norm(x, axis=1)[:, None], 1e-12)
        x[:, -1] = 1
        return x


def softmax(logits, temperature=1.0):
    values = logits / temperature
    values = values - values.max(axis=-1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=-1, keepdims=True)


def reuse_probability(hazards):
    """A request in bin k requires survival through all preceding bins."""
    if not np.isfinite(hazards).all():
        raise ValueError("Non-finite hazards")
    surviving = np.cumprod(np.r_[1.0, hazards[:-1, 0]])
    return float(surviving @ hazards[:, 1])


def state_matrix(rows):
    return np.asarray([[r["state"][k] for k in NAMES] for r in rows], dtype=np.float32)


def design_matrix(vectorizer, rows, mean, std):
    text = vectorizer.transform([r["features"] for r in rows])
    state = state_matrix(rows)
    normalized = np.clip((state - mean) / std, -5, 5) / np.sqrt(len(NAMES))
    return np.concatenate((text, normalized), axis=1)


class StatePredictor:
    def __init__(self, path=CHECKPOINT):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        self.vectorizer = ProgressVectorizer(data["vocab"], data["idf"])
        self.weights = np.asarray(data["weights"], dtype=np.float32)
        self.mean = np.asarray(data["state_mean"])
        self.std = np.asarray(data["state_std"])
        self.temperature = data["temperature"]
        if (
            data["schema"] != "competing_first_event_with_state_v1"
            or data["classes"] != ["survive", "request", "end"]
            or data["edges_seconds"] != DEFAULT_EDGES
            or data["state_feature_names"] != NAMES
            or self.weights.shape
            != (len(DEFAULT_EDGES) - 1, len(data["vocab"]) + 1 + len(NAMES), 3)
            or self.temperature <= 0
            or not np.all(self.std > 0)
        ):
            raise ValueError("Invalid state checkpoint")

    def logits(self, rows):
        x = design_matrix(self.vectorizer, rows, self.mean, self.std)
        return np.einsum("nf,kfc->nkc", x, self.weights)

    def predict(self, context, events, cutoff):
        state = facts(events, cutoff, context["candidate_environment"])
        return self.probability({"features": context, "state": state})

    def probability(self, row):
        logits = self.logits([row])
        hazards = softmax(logits, self.temperature)[0]
        return reuse_probability(hazards)
