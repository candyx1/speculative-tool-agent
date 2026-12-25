"""Task-balanced hazard training and held-out temperature calibration."""

import gzip
import itertools
import json
from collections import Counter

import numpy as np

from . import DEVELOPMENT
from .model import (
    DEFAULT_EDGES,
    ProgressVectorizer,
    StatePredictor,
    design_matrix,
    features,
    softmax,
    state_matrix,
)
from .state import NAMES


def targets(rows, edges):
    y = np.full((len(rows), len(edges) - 1), -1, dtype=int)
    for i, row in enumerate(rows):
        seconds, event = row["target"]["seconds"], row["target"]["event"]
        if seconds < 0 or event not in ("request", "end", "censored"):
            raise ValueError("Invalid first event")
        for k, (left, right) in enumerate(itertools.pairwise(edges)):
            if seconds >= right:
                y[i, k] = 0
            elif event != "censored" and left <= seconds < right:
                y[i, k] = 1 if event == "request" else 2
                break
            else:
                break  # Partial censored bin cannot be labeled survive.
    return y


def row_weights(rows):
    # Each task equal; then each trajectory equal; then causal snapshot equal.
    keys = [(r["provenance"]["task_id"], r["provenance"]["repeat"]) for r in rows]
    counts = Counter(keys)
    repeats = Counter(task for task, repeat in counts)
    values = np.array([1 / (repeats[t] * counts[t, r]) for t, r in keys])
    return values / values.sum()


def nll(logits, truth, sample_weights, temperature):
    p = softmax(logits, temperature)
    observed = truth >= 0
    picked = np.take_along_axis(p, np.maximum(truth, 0)[..., None], axis=2)[..., 0]
    return float(np.sum(-np.log(np.maximum(picked, 1e-12)) * observed * sample_weights[:, None]))


def fit(train, calibration, steps=800):
    if not train or not calibration:
        raise ValueError("Missing train/calibration observations")
    projects = [{r["provenance"]["project"] for r in group} for group in (train, calibration)]
    if projects[0] & projects[1]:
        raise ValueError("Project leakage")
    if any(
        r["provenance"]["split"] != split
        for group, split in ((train, "train"), (calibration, "calibration"))
        for r in group
    ):
        raise ValueError("Invalid development split")
    frequency = Counter()
    for row in train:
        frequency.update(features(row["features"]).keys())
    vocab = [k for k, count in sorted(frequency.items(), key=lambda v: (-v[1], v[0]))[:2400]]
    vectorizer = ProgressVectorizer(
        vocab, [float(np.log((1 + len(train)) / (1 + frequency[k])) + 1) for k in vocab]
    )

    states = state_matrix(train)
    mean, std = states.mean(axis=0), np.maximum(states.std(axis=0), 1.0)
    x = design_matrix(vectorizer, train, mean, std)
    y = targets(train, DEFAULT_EDGES)
    mask, sw = y >= 0, row_weights(train)
    weights = np.zeros((y.shape[1], x.shape[1], 3), np.float32)
    bias = len(vocab)
    weights[:, : bias + 1] = np.random.default_rng(20261010).normal(
        0, 0.001, (y.shape[1], bias + 1, 3)
    )
    for k in range(y.shape[1]):
        prior = np.bincount(y[mask[:, k], k], weights=sw[mask[:, k]], minlength=3) + 0.01
        weights[k, bias] = np.log(prior / prior.sum())
    labels = np.eye(3, dtype=np.float32)[np.maximum(y, 0)]
    for _ in range(steps):
        logits = np.einsum("nf,kfc->nkc", x, weights)
        error = (softmax(logits) - labels) * mask[..., None] * sw[:, None, None]
        regularizer = 0.002 * weights
        regularizer[:, bias] = 0
        weights -= 0.7 * (np.einsum("nf,nkc->kfc", x, error) + regularizer)
    cx = design_matrix(vectorizer, calibration, mean, std)
    cy, cw = targets(calibration, DEFAULT_EDGES), row_weights(calibration)
    logits = np.einsum("nf,kfc->nkc", cx, weights)
    temperature = min((0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0), key=lambda t: nll(logits, cy, cw, t))
    return {
        "schema": "competing_first_event_with_state_v1",
        "vocab": vocab,
        "idf": vectorizer.idf,
        "weights": weights.tolist(),
        "temperature": temperature,
        "edges_seconds": DEFAULT_EDGES,
        "classes": ["survive", "request", "end"],
        "state_feature_names": NAMES,
        "state_mean": mean.tolist(),
        "state_std": std.tolist(),
        "steps": steps,
    }


def development(path=DEVELOPMENT):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return tuple(
        [r for r in rows if r["provenance"]["split"] == split] for split in ("train", "calibration")
    )


def evaluate(path, calibration):
    model = StatePredictor(path)
    logits = model.logits(calibration)
    truth = targets(calibration, DEFAULT_EDGES)
    return {
        "calibration_rows": len(calibration),
        "temperature": model.temperature,
        "weighted_nll": nll(logits, truth, row_weights(calibration), model.temperature),
    }
