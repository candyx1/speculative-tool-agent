from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
NONE_LABEL = "__none__"


@dataclass
class ToolcallExample:
    example_id: str
    session_id: str
    step_idx: int
    task: str
    thought: str
    history: List[str]
    tool_posterior: Dict[str, float]
    label_tool: str
    label_image: str
    source_trace: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "session_id": self.session_id,
            "step_idx": self.step_idx,
            "task": self.task,
            "thought": self.thought,
            "history": self.history,
            "tool_posterior": self.tool_posterior,
            "label_tool": self.label_tool,
            "label_image": self.label_image,
            "source_trace": self.source_trace,
        }

    @classmethod
    def from_json(cls, payload: Dict[str, Any]) -> "ToolcallExample":
        return cls(
            example_id=str(payload["example_id"]),
            session_id=str(payload["session_id"]),
            step_idx=int(payload.get("step_idx", 0)),
            task=str(payload.get("task", "")),
            thought=str(payload.get("thought", "")),
            history=[str(item) for item in payload.get("history", [])],
            tool_posterior={str(k): float(v) for k, v in payload.get("tool_posterior", {}).items()},
            label_tool=str(payload.get("label_tool", "")),
            label_image=str(payload.get("label_image", NONE_LABEL)),
            source_trace=str(payload.get("source_trace", "")),
        )


@dataclass
class Vectorizer:
    vocab: List[str]
    posterior_tools: List[str]
    use_posterior: bool = True

    def to_json(self) -> Dict[str, Any]:
        return {
            "vocab": self.vocab,
            "posterior_tools": self.posterior_tools,
            "use_posterior": self.use_posterior,
        }

    @classmethod
    def from_json(cls, payload: Dict[str, Any]) -> "Vectorizer":
        return cls(
            vocab=[str(item) for item in payload["vocab"]],
            posterior_tools=[str(item) for item in payload["posterior_tools"]],
            use_posterior=bool(payload.get("use_posterior", True)),
        )

    @property
    def dim(self) -> int:
        posterior_dim = len(self.posterior_tools) if self.use_posterior else 0
        return len(self.vocab) + posterior_dim + 4

    def transform_one(self, example: ToolcallExample) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        vocab_index = {token: idx for idx, token in enumerate(self.vocab)}
        for token in tokens_for_example(example, use_posterior=self.use_posterior):
            idx = vocab_index.get(token)
            if idx is not None:
                vector[idx] += 1.0
        offset = len(self.vocab)
        posterior_index = {tool: idx for idx, tool in enumerate(self.posterior_tools)}
        if self.use_posterior:
            for tool, probability in example.tool_posterior.items():
                idx = posterior_index.get(tool)
                if idx is not None:
                    vector[offset + idx] = float(probability)
        numeric_offset = offset + (len(self.posterior_tools) if self.use_posterior else 0)
        vector[numeric_offset] = min(1.0, len(example.history) / 8.0)
        vector[numeric_offset + 1] = min(1.0, example.step_idx / 8.0)
        vector[numeric_offset + 2] = max(example.tool_posterior.values(), default=0.0) if self.use_posterior else 0.0
        vector[numeric_offset + 3] = 1.0
        norm = float(np.linalg.norm(vector[:-1]))
        if norm > 0:
            vector[:-1] /= norm
        return vector

    def transform(self, examples: Sequence[ToolcallExample]) -> np.ndarray:
        if not examples:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.zeros((len(examples), self.dim), dtype=np.float32)
        vocab_index = {token: idx for idx, token in enumerate(self.vocab)}
        posterior_offset = len(self.vocab)
        numeric_offset = posterior_offset + (len(self.posterior_tools) if self.use_posterior else 0)
        posterior_index = {tool: idx for idx, tool in enumerate(self.posterior_tools)} if self.use_posterior else {}

        for row_idx, example in enumerate(examples):
            row = matrix[row_idx]
            for token in tokens_for_example(example, use_posterior=self.use_posterior):
                idx = vocab_index.get(token)
                if idx is not None:
                    row[idx] += 1.0
            if self.use_posterior:
                for tool, probability in example.tool_posterior.items():
                    idx = posterior_index.get(tool)
                    if idx is not None:
                        row[posterior_offset + idx] = float(probability)
            row[numeric_offset] = min(1.0, len(example.history) / 8.0)
            row[numeric_offset + 1] = min(1.0, example.step_idx / 8.0)
            row[numeric_offset + 2] = max(example.tool_posterior.values(), default=0.0) if self.use_posterior else 0.0
            row[numeric_offset + 3] = 1.0

        norms = np.linalg.norm(matrix[:, :-1], axis=1)
        nonzero = norms > 0
        matrix[nonzero, :-1] /= norms[nonzero, None]
        return matrix


@dataclass
class MLPModel:
    labels: List[str]
    vectorizer: Vectorizer
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    target_label: str = "tool"
    model_kind: str = "bow_mlp"

    def to_json(self) -> Dict[str, Any]:
        return {
            "schema": "docker_toolcall_mlp_v2",
            "target_label": self.target_label,
            "model_kind": self.model_kind,
            "labels": self.labels,
            "vectorizer": self.vectorizer.to_json(),
            "weights": {
                "w1": self.w1.tolist(),
                "b1": self.b1.tolist(),
                "w2": self.w2.tolist(),
                "b2": self.b2.tolist(),
            },
        }

    @classmethod
    def from_json(cls, payload: Dict[str, Any]) -> "MLPModel":
        weights = payload["weights"]
        return cls(
            labels=[str(item) for item in payload["labels"]],
            vectorizer=Vectorizer.from_json(payload["vectorizer"]),
            w1=np.asarray(weights["w1"], dtype=np.float32),
            b1=np.asarray(weights["b1"], dtype=np.float32),
            w2=np.asarray(weights["w2"], dtype=np.float32),
            b2=np.asarray(weights["b2"], dtype=np.float32),
            target_label=str(payload.get("target_label", "image")),
            model_kind=str(payload.get("model_kind", "bow_mlp")),
        )

    def predict_proba_matrix(self, x: np.ndarray) -> np.ndarray:
        hidden = np.maximum(0.0, x @ self.w1 + self.b1)
        logits = hidden @ self.w2 + self.b2
        return softmax(logits)

    def predict_one(self, example: ToolcallExample) -> Dict[str, float]:
        x = self.vectorizer.transform([example])
        probs = self.predict_proba_matrix(x)[0]
        return {label: float(prob) for label, prob in zip(self.labels, probs)}


@dataclass
class TorchSequenceModel:
    labels: List[str]
    token_to_id: Dict[str, int]
    weights: Dict[str, Any]
    target_label: str = "tool"
    model_kind: str = "transformer"
    max_len: int = 96
    d_model: int = 128
    nhead: int = 4
    layers: int = 2
    dropout: float = 0.1

    def to_json(self) -> Dict[str, Any]:
        return {
            "schema": "docker_toolcall_torch_sequence_v1",
            "target_label": self.target_label,
            "model_kind": self.model_kind,
            "labels": self.labels,
            "token_to_id": self.token_to_id,
            "max_len": self.max_len,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "layers": self.layers,
            "dropout": self.dropout,
            "weights": self.weights,
        }

    @classmethod
    def from_json(cls, payload: Dict[str, Any]) -> "TorchSequenceModel":
        return cls(
            labels=[str(item) for item in payload["labels"]],
            token_to_id={str(key): int(value) for key, value in payload["token_to_id"].items()},
            weights=payload["weights"],
            target_label=str(payload.get("target_label", "tool")),
            model_kind=str(payload.get("model_kind", "transformer")),
            max_len=int(payload.get("max_len", 96)),
            d_model=int(payload.get("d_model", 128)),
            nhead=int(payload.get("nhead", 4)),
            layers=int(payload.get("layers", 2)),
            dropout=float(payload.get("dropout", 0.1)),
        )

    def predict_proba_matrix(self, x: Any) -> np.ndarray:
        torch, _ = require_torch()
        net = build_torch_classifier(
            vocab_size=len(self.token_to_id),
            label_count=len(self.labels),
            d_model=self.d_model,
            nhead=self.nhead,
            layers=self.layers,
            dropout=self.dropout,
        )
        net.load_state_dict({key: torch.tensor(value) for key, value in self.weights.items()})
        net.eval()
        with torch.no_grad():
            ids = torch.tensor(x, dtype=torch.long)
            probs = torch.softmax(net(ids), dim=1)
        return probs.cpu().numpy()

    def predict_one(self, example: ToolcallExample) -> Dict[str, float]:
        x = encode_examples_for_sequence([example], self.token_to_id, self.max_len)
        probs = self.predict_proba_matrix(x)[0]
        return {label: float(prob) for label, prob in zip(self.labels, probs)}

    @property
    def vectorizer(self) -> "TorchSequenceModel":
        return self

    def transform(self, examples: Sequence[ToolcallExample]) -> np.ndarray:
        return encode_examples_for_sequence(examples, self.token_to_id, self.max_len)


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def load_runtime_mapping(path: Path) -> Dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(tool): str(image) for tool, image in payload.get("tool_to_image", {}).items()}


def load_image_aliases(path: Path) -> List[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [str(item["alias"]) for item in payload.get("images", [])]


def normalize_tool_posterior(payload: Any) -> Dict[str, float]:
    if not isinstance(payload, dict):
        return {}
    result = {}
    for key, value in payload.items():
        try:
            probability = float(value)
        except (TypeError, ValueError):
            continue
        if probability > 0:
            result[str(key)] = probability
    return result


def build_examples_from_runtime_trace(
    trace_path: Path,
    runtime_config_path: Path,
    include_none: bool,
) -> List[ToolcallExample]:
    tool_to_image = load_runtime_mapping(runtime_config_path)
    pending_by_session: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    examples: List[ToolcallExample] = []

    for event_index, event in enumerate(iter_jsonl(trace_path), start=1):
        event_type = str(event.get("type", ""))
        session_id = str(event.get("session_id", "unknown"))

        if event_type == "thinking_step":
            metadata = event.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            pending_by_session[session_id].append(
                {
                    "step_idx": int(metadata.get("step_idx", len(pending_by_session[session_id]) + 1)),
                    "task": str(metadata.get("task", "")),
                    "thought": str(metadata.get("thought", "")),
                    "history": [str(item) for item in event.get("history", [])],
                    "tool_posterior": normalize_tool_posterior(event.get("tool_posterior", {})),
                    "source": "thinking_step",
                    "event_index": event_index,
                }
            )
            continue

        if event_type == "speculation" and not pending_by_session[session_id]:
            metadata = event.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            tool_name = str(event.get("tool_name", ""))
            pending_by_session[session_id].append(
                {
                    "step_idx": int(metadata.get("step_idx", 0)),
                    "task": str(metadata.get("task", "")),
                    "thought": str(metadata.get("thought", "")),
                    "history": [],
                    "tool_posterior": {tool_name: float(event.get("score", 0.0))} if tool_name else {},
                    "source": "legacy_speculation",
                    "event_index": event_index,
                }
            )
            continue

        if event_type != "before_tool_call":
            continue

        label_tool = str(event.get("tool_name", ""))
        label_image = str(event.get("image_alias") or tool_to_image.get(label_tool) or NONE_LABEL)

        pending = pending_by_session[session_id]
        if pending:
            features = pending.pop(0)
        else:
            features = {
                "step_idx": 0,
                "task": "",
                "thought": "",
                "history": [],
                "tool_posterior": {},
                "source": "before_only",
                "event_index": event_index,
            }

        if label_image == NONE_LABEL and not include_none:
            continue

        examples.append(
            ToolcallExample(
                example_id=f"{trace_path.stem}:{session_id}:{features['event_index']}:{event_index}",
                session_id=session_id,
                step_idx=int(features["step_idx"]),
                task=str(features["task"]),
                thought=str(features["thought"]),
                history=list(features["history"]),
                tool_posterior=dict(features["tool_posterior"]),
                label_tool=label_tool,
                label_image=label_image,
                source_trace=str(trace_path),
            )
        )

    return examples


def token_pattern() -> re.Pattern[str]:
    return re.compile(r"[a-zA-Z_][a-zA-Z0-9_./:-]*")


def tokenize(text: str) -> List[str]:
    return [match.group(0).lower() for match in token_pattern().finditer(text)]


def tokens_for_example(example: ToolcallExample, use_posterior: bool = True) -> List[str]:
    tokens: List[str] = []
    tokens.extend(f"task:{token}" for token in tokenize(example.task))
    tokens.extend(f"thought:{token}" for token in tokenize(example.thought))
    for item in example.history[-6:]:
        tokens.extend(f"hist:{token}" for token in tokenize(item))
    if use_posterior:
        for tool, probability in example.tool_posterior.items():
            if probability > 0:
                bucket = int(min(9, max(0, math.floor(probability * 10))))
                tokens.append(f"post:{tool.lower()}")
                tokens.append(f"post:{tool.lower()}:{bucket}")
    return tokens


def sequence_tokens_for_example(example: ToolcallExample, use_posterior: bool = True) -> List[str]:
    tokens: List[str] = ["[CLS]"]
    tokens.extend(f"task:{token}" for token in tokenize(example.task))
    tokens.append("[THOUGHT]")
    tokens.extend(f"thought:{token}" for token in tokenize(example.thought))
    tokens.append("[HISTORY]")
    for item in example.history[-8:]:
        tokens.extend(f"hist:{token}" for token in tokenize(item))
    if use_posterior:
        tokens.append("[POSTERIOR]")
        for tool, probability in sorted(example.tool_posterior.items(), key=lambda item: item[1], reverse=True):
            if probability > 0:
                bucket = int(min(9, max(0, math.floor(probability * 10))))
                tokens.append(f"post:{tool.lower()}:{bucket}")
    tokens.append(f"step:{min(8, max(0, int(example.step_idx)))}")
    return tokens


def build_sequence_vocab(
    examples: Sequence[ToolcallExample],
    max_vocab: int,
    min_count: int,
    use_posterior: bool,
) -> Dict[str, int]:
    counter: collections.Counter[str] = collections.Counter()
    for example in examples:
        counter.update(sequence_tokens_for_example(example, use_posterior=use_posterior))
    token_to_id = {"[PAD]": 0, "[UNK]": 1}
    for token, count in counter.most_common(max_vocab):
        if count < min_count or token in token_to_id:
            continue
        token_to_id[token] = len(token_to_id)
    return token_to_id


def encode_examples_for_sequence(
    examples: Sequence[ToolcallExample],
    token_to_id: Dict[str, int],
    max_len: int,
    use_posterior: Optional[bool] = None,
) -> np.ndarray:
    rows = np.zeros((len(examples), max_len), dtype=np.int64)
    inferred_use_posterior = any(token.startswith("post:") for token in token_to_id)
    resolved_use_posterior = inferred_use_posterior if use_posterior is None else use_posterior
    unk = token_to_id.get("[UNK]", 1)
    for row_idx, example in enumerate(examples):
        tokens = sequence_tokens_for_example(example, use_posterior=resolved_use_posterior)[:max_len]
        rows[row_idx, : len(tokens)] = [token_to_id.get(token, unk) for token in tokens]
    return rows


def require_torch() -> Tuple[Any, Any]:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PyTorch is required for transformer/rl predictors. Install torch or use --model-kind bow_mlp."
        ) from exc
    return torch, nn


def resolve_torch_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(requested)


def build_torch_classifier(
    *,
    vocab_size: int,
    label_count: int,
    d_model: int,
    nhead: int,
    layers: int,
    dropout: float,
) -> Any:
    torch, nn = require_torch()

    class TransformerClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.position = nn.Embedding(512, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, label_count)

        def forward(self, ids: Any) -> Any:
            length = ids.shape[1]
            positions = torch.arange(length, device=ids.device).unsqueeze(0)
            hidden = self.embedding(ids) + self.position(positions)
            mask = ids.eq(0)
            encoded = self.encoder(hidden, src_key_padding_mask=mask)
            cls = self.norm(encoded[:, 0, :])
            return self.head(cls)

    return TransformerClassifier()


def build_vectorizer(
    examples: Sequence[ToolcallExample],
    max_vocab: int,
    min_count: int,
    use_posterior: bool = True,
) -> Vectorizer:
    counter: collections.Counter[str] = collections.Counter()
    posterior_tools = set()
    for example in examples:
        counter.update(tokens_for_example(example, use_posterior=use_posterior))
        if use_posterior:
            posterior_tools.update(example.tool_posterior)
    vocab = [
        token
        for token, count in counter.most_common(max_vocab)
        if count >= min_count
    ]
    return Vectorizer(vocab=vocab, posterior_tools=sorted(posterior_tools), use_posterior=use_posterior)


def label_for_example(example: ToolcallExample, target_label: str) -> str:
    if target_label == "tool":
        return NONE_LABEL if example.label_image == NONE_LABEL else example.label_tool
    if target_label == "image":
        return example.label_image
    raise ValueError(f"Unknown target label: {target_label}")


def label_array(examples: Sequence[ToolcallExample], labels: Sequence[str], target_label: str) -> np.ndarray:
    index = {label: idx for idx, label in enumerate(labels)}
    return np.asarray([index[label_for_example(example, target_label)] for example in examples], dtype=np.int64)


def split_examples(
    examples: Sequence[ToolcallExample],
    dev_ratio: float,
    seed: int,
) -> Tuple[List[ToolcallExample], List[ToolcallExample]]:
    train: List[ToolcallExample] = []
    dev: List[ToolcallExample] = []
    for example in examples:
        key = f"{seed}:{example.session_id}"
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        value = int(digest[:8], 16) / 0xFFFFFFFF
        if value < dev_ratio:
            dev.append(example)
        else:
            train.append(example)
    if not train and dev:
        train.append(dev.pop())
    if not dev and len(train) > 1:
        dev.append(train.pop())
    return train, dev


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def train_mlp(
    train_examples: Sequence[ToolcallExample],
    dev_examples: Sequence[ToolcallExample],
    hidden_size: int,
    epochs: int,
    learning_rate: float,
    seed: int,
    max_vocab: int,
    min_count: int,
    target_label: str,
    use_posterior: bool = True,
) -> MLPModel:
    if not train_examples:
        raise ValueError("No training examples.")

    vectorizer = build_vectorizer(
        train_examples,
        max_vocab=max_vocab,
        min_count=min_count,
        use_posterior=use_posterior,
    )
    labels = sorted({label_for_example(example, target_label) for example in train_examples})
    if NONE_LABEL in labels:
        labels = [NONE_LABEL] + [label for label in labels if label != NONE_LABEL]

    x_train = vectorizer.transform(train_examples)
    y_train = label_array(train_examples, labels, target_label)
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, 0.05, size=(vectorizer.dim, hidden_size)).astype(np.float32)
    b1 = np.zeros(hidden_size, dtype=np.float32)
    w2 = rng.normal(0.0, 0.05, size=(hidden_size, len(labels))).astype(np.float32)
    b2 = np.zeros(len(labels), dtype=np.float32)

    class_counts = np.bincount(y_train, minlength=len(labels)).astype(np.float32)
    class_weights = np.where(class_counts > 0, len(y_train) / (len(labels) * class_counts), 0.0)

    for epoch in range(max(1, epochs)):
        hidden_pre = x_train @ w1 + b1
        hidden = np.maximum(0.0, hidden_pre)
        logits = hidden @ w2 + b2
        probs = softmax(logits)
        grad_logits = probs
        grad_logits[np.arange(len(y_train)), y_train] -= 1.0
        grad_logits *= class_weights[y_train, None]
        grad_logits /= len(y_train)

        grad_w2 = hidden.T @ grad_logits
        grad_b2 = np.sum(grad_logits, axis=0)
        grad_hidden = grad_logits @ w2.T
        grad_hidden[hidden_pre <= 0] = 0.0
        grad_w1 = x_train.T @ grad_hidden
        grad_b1 = np.sum(grad_hidden, axis=0)

        w1 -= learning_rate * grad_w1
        b1 -= learning_rate * grad_b1
        w2 -= learning_rate * grad_w2
        b2 -= learning_rate * grad_b2

    return MLPModel(
        labels=labels,
        vectorizer=vectorizer,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        target_label=target_label,
        model_kind="bow_mlp",
    )


def train_transformer(
    train_examples: Sequence[ToolcallExample],
    dev_examples: Sequence[ToolcallExample],
    epochs: int,
    learning_rate: float,
    seed: int,
    max_vocab: int,
    min_count: int,
    target_label: str,
    use_posterior: bool = True,
    max_len: int = 96,
    d_model: int = 128,
    nhead: int = 4,
    layers: int = 2,
    batch_size: int = 128,
    dropout: float = 0.1,
    model_kind: str = "transformer",
    device: str = "auto",
    data_parallel: bool = False,
) -> TorchSequenceModel:
    if not train_examples:
        raise ValueError("No training examples.")
    torch, nn = require_torch()
    torch_device = resolve_torch_device(torch, device)
    torch.manual_seed(seed)
    token_to_id = build_sequence_vocab(train_examples, max_vocab=max_vocab, min_count=min_count, use_posterior=use_posterior)
    labels = sorted({label_for_example(example, target_label) for example in train_examples})
    if NONE_LABEL in labels:
        labels = [NONE_LABEL] + [label for label in labels if label != NONE_LABEL]
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    x_train = torch.tensor(
        encode_examples_for_sequence(train_examples, token_to_id, max_len, use_posterior=use_posterior),
        dtype=torch.long,
        device=torch_device,
    )
    y_train = torch.tensor(
        [label_to_id[label_for_example(example, target_label)] for example in train_examples],
        dtype=torch.long,
        device=torch_device,
    )
    net = build_torch_classifier(
        vocab_size=len(token_to_id),
        label_count=len(labels),
        d_model=d_model,
        nhead=nhead,
        layers=layers,
        dropout=dropout,
    ).to(torch_device)
    train_net = net
    if data_parallel and torch_device.type == "cuda" and torch.cuda.device_count() > 1:
        train_net = torch.nn.DataParallel(net)
    optimizer = torch.optim.AdamW(train_net.parameters(), lr=learning_rate, weight_decay=0.01)
    counts = torch.bincount(y_train, minlength=len(labels)).float()
    weights = torch.where(counts > 0, len(y_train) / (len(labels) * counts), torch.zeros_like(counts))
    criterion = nn.CrossEntropyLoss(weight=weights)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(train_examples))
    net.train()
    for _ in range(max(1, epochs)):
        rng.shuffle(indices)
        for start in range(0, len(indices), max(1, batch_size)):
            batch_idx = torch.tensor(indices[start : start + batch_size], dtype=torch.long, device=torch_device)
            logits = train_net(x_train[batch_idx])
            loss = criterion(logits, y_train[batch_idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    weights_payload = {key: value.detach().cpu().tolist() for key, value in net.state_dict().items()}
    return TorchSequenceModel(
        labels=labels,
        token_to_id=token_to_id,
        weights=weights_payload,
        target_label=target_label,
        model_kind=model_kind,
        max_len=max_len,
        d_model=d_model,
        nhead=nhead,
        layers=layers,
        dropout=dropout,
    )


def train_rl(
    train_examples: Sequence[ToolcallExample],
    dev_examples: Sequence[ToolcallExample],
    epochs: int,
    learning_rate: float,
    seed: int,
    max_vocab: int,
    min_count: int,
    target_label: str,
    use_posterior: bool = True,
    max_len: int = 96,
    d_model: int = 128,
    nhead: int = 4,
    layers: int = 2,
    batch_size: int = 128,
    dropout: float = 0.1,
    warmup_epochs: int = 2,
    tool_to_image: Optional[Dict[str, str]] = None,
    reward_exact: float = 0.35,
    reward_image_hit: float = 1.0,
    reward_heavy_gate: float = 0.25,
    penalty_false_positive: float = 0.35,
    penalty_false_negative: float = 0.65,
    penalty_wrong_image: float = 0.25,
    device: str = "auto",
    data_parallel: bool = False,
) -> TorchSequenceModel:
    model = train_transformer(
        train_examples=train_examples,
        dev_examples=dev_examples,
        epochs=max(1, warmup_epochs),
        learning_rate=learning_rate,
        seed=seed,
        max_vocab=max_vocab,
        min_count=min_count,
        target_label=target_label,
        use_posterior=use_posterior,
        max_len=max_len,
        d_model=d_model,
        nhead=nhead,
        layers=layers,
        batch_size=batch_size,
        dropout=dropout,
        model_kind="rl",
        device=device,
        data_parallel=data_parallel,
    )
    torch, _ = require_torch()
    torch_device = resolve_torch_device(torch, device)
    torch.manual_seed(seed + 17)
    label_to_id = {label: idx for idx, label in enumerate(model.labels)}
    tool_to_image = dict(tool_to_image or {})
    label_to_image = {
        label: image_for_primary_label(label, target_label, tool_to_image)
        for label in model.labels
    }
    true_images = [example.label_image for example in train_examples]
    x_train = torch.tensor(
        encode_examples_for_sequence(train_examples, model.token_to_id, model.max_len, use_posterior=use_posterior),
        dtype=torch.long,
        device=torch_device,
    )
    y_train = torch.tensor(
        [label_to_id[label_for_example(example, target_label)] for example in train_examples],
        dtype=torch.long,
        device=torch_device,
    )
    net = build_torch_classifier(
        vocab_size=len(model.token_to_id),
        label_count=len(model.labels),
        d_model=d_model,
        nhead=nhead,
        layers=layers,
        dropout=dropout,
    ).to(torch_device)
    net.load_state_dict({key: torch.tensor(value) for key, value in model.weights.items()})
    train_net = net
    if data_parallel and torch_device.type == "cuda" and torch.cuda.device_count() > 1:
        train_net = torch.nn.DataParallel(net)
    optimizer = torch.optim.AdamW(train_net.parameters(), lr=learning_rate * 0.35, weight_decay=0.005)
    rng = np.random.default_rng(seed + 17)
    indices = np.arange(len(train_examples))
    baseline = 0.0
    net.train()
    for _ in range(max(1, epochs)):
        rng.shuffle(indices)
        for start in range(0, len(indices), max(1, batch_size)):
            batch_indices_np = indices[start : start + batch_size]
            batch_idx = torch.tensor(batch_indices_np, dtype=torch.long, device=torch_device)
            logits = train_net(x_train[batch_idx])
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            reward_values: List[float] = []
            for local_idx, action_idx in enumerate(actions.detach().cpu().tolist()):
                example_idx = int(batch_indices_np[local_idx])
                pred_label = model.labels[int(action_idx)]
                true_label = model.labels[int(y_train[batch_idx][local_idx].detach().cpu())]
                pred_image = label_to_image.get(pred_label, NONE_LABEL)
                true_image = true_images[example_idx]
                pred_heavy = pred_image != NONE_LABEL
                true_heavy = true_image != NONE_LABEL
                reward = 0.0
                if pred_label == true_label:
                    reward += reward_exact
                if true_heavy and pred_image == true_image:
                    reward += reward_image_hit
                elif true_heavy and pred_image != true_image:
                    reward -= penalty_wrong_image
                if pred_heavy and true_heavy:
                    reward += reward_heavy_gate
                if pred_heavy and not true_heavy:
                    reward -= penalty_false_positive
                if true_heavy and not pred_heavy:
                    reward -= penalty_false_negative
                reward_values.append(reward)
            rewards = torch.tensor(reward_values, dtype=torch.float32, device=torch_device)
            batch_reward = float(rewards.mean().detach().cpu())
            baseline = 0.9 * baseline + 0.1 * batch_reward
            loss = -((rewards - baseline).detach() * dist.log_prob(actions)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    model.weights = {key: value.detach().cpu().tolist() for key, value in net.state_dict().items()}
    model.model_kind = "rl"
    return model


def train_predictor(
    *,
    model_kind: str,
    train_examples: Sequence[ToolcallExample],
    dev_examples: Sequence[ToolcallExample],
    hidden_size: int,
    epochs: int,
    learning_rate: float,
    seed: int,
    max_vocab: int,
    min_count: int,
    target_label: str,
    use_posterior: bool = True,
    max_len: int = 96,
    d_model: int = 128,
    nhead: int = 4,
    layers: int = 2,
    batch_size: int = 128,
    rl_warmup_epochs: int = 2,
    tool_to_image: Optional[Dict[str, str]] = None,
    reward_exact: float = 0.35,
    reward_image_hit: float = 1.0,
    reward_heavy_gate: float = 0.25,
    penalty_false_positive: float = 0.35,
    penalty_false_negative: float = 0.65,
    penalty_wrong_image: float = 0.25,
    device: str = "auto",
    data_parallel: bool = False,
) -> Any:
    if model_kind == "bow_mlp":
        return train_mlp(
            train_examples=train_examples,
            dev_examples=dev_examples,
            hidden_size=hidden_size,
            epochs=epochs,
            learning_rate=learning_rate,
            seed=seed,
            max_vocab=max_vocab,
            min_count=min_count,
            target_label=target_label,
            use_posterior=use_posterior,
        )
    if model_kind == "transformer":
        return train_transformer(
            train_examples=train_examples,
            dev_examples=dev_examples,
            epochs=epochs,
            learning_rate=learning_rate,
            seed=seed,
            max_vocab=max_vocab,
            min_count=min_count,
            target_label=target_label,
            use_posterior=use_posterior,
            max_len=max_len,
            d_model=d_model,
            nhead=nhead,
            layers=layers,
            batch_size=batch_size,
            device=device,
            data_parallel=data_parallel,
        )
    if model_kind == "rl":
        return train_rl(
            train_examples=train_examples,
            dev_examples=dev_examples,
            epochs=epochs,
            learning_rate=learning_rate,
            seed=seed,
            max_vocab=max_vocab,
            min_count=min_count,
            target_label=target_label,
            use_posterior=use_posterior,
            max_len=max_len,
            d_model=d_model,
            nhead=nhead,
            layers=layers,
            batch_size=batch_size,
            warmup_epochs=rl_warmup_epochs,
            tool_to_image=tool_to_image,
            reward_exact=reward_exact,
            reward_image_hit=reward_image_hit,
            reward_heavy_gate=reward_heavy_gate,
            penalty_false_positive=penalty_false_positive,
            penalty_false_negative=penalty_false_negative,
            penalty_wrong_image=penalty_wrong_image,
            device=device,
            data_parallel=data_parallel,
        )
    raise ValueError(f"Unknown model_kind: {model_kind}")


def image_for_primary_label(label: str, target_label: str, tool_to_image: Dict[str, str]) -> str:
    if label == NONE_LABEL:
        return NONE_LABEL
    if target_label == "image":
        return label
    return tool_to_image.get(label, NONE_LABEL)


def aggregate_image_probs(
    primary_probs: Dict[str, float],
    target_label: str,
    tool_to_image: Dict[str, str],
    image_aliases: Sequence[str],
    normalize: bool = False,
) -> Dict[str, float]:
    values = {alias: 0.0 for alias in image_aliases}
    for label, probability in primary_probs.items():
        image = image_for_primary_label(label, target_label, tool_to_image)
        if image in values:
            values[image] += max(0.0, float(probability))
    if not normalize:
        return values
    total = sum(values.values())
    if total <= 0:
        return values
    return {alias: value / total for alias, value in values.items()}


def evaluate_model(
    model: Any,
    examples: Sequence[ToolcallExample],
    top_k: int = 2,
    tool_to_image: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    if not examples:
        return {"count": 0}
    x = model.vectorizer.transform(examples)
    probs = model.predict_proba_matrix(x)
    label_to_idx = {label: idx for idx, label in enumerate(model.labels)}
    y_true = np.asarray(
        [label_to_idx.get(label_for_example(example, model.target_label), -1) for example in examples],
        dtype=np.int64,
    )
    y_pred = np.argmax(probs, axis=1)

    known_mask = y_true >= 0
    accuracy = float(np.mean(y_pred[known_mask] == y_true[known_mask])) if np.any(known_mask) else 0.0
    top_hits = []
    for idx, true_idx in enumerate(y_true):
        if true_idx < 0:
            continue
        ranked = np.argsort(probs[idx])[::-1][:top_k]
        top_hits.append(true_idx in ranked)
    topk_accuracy = float(np.mean(top_hits)) if top_hits else 0.0

    heavy_labels = {idx for idx, label in enumerate(model.labels) if label != NONE_LABEL}
    true_heavy = np.asarray([idx in heavy_labels for idx in y_true], dtype=bool)
    pred_heavy = np.asarray([idx in heavy_labels for idx in y_pred], dtype=bool)
    tp = int(np.sum(true_heavy & pred_heavy))
    fp = int(np.sum(~true_heavy & pred_heavy))
    fn = int(np.sum(true_heavy & ~pred_heavy))
    tn = int(np.sum(~true_heavy & ~pred_heavy))
    heavy_precision = tp / max(1, tp + fp)
    heavy_recall = tp / max(1, tp + fn)

    confusion: Dict[str, Dict[str, int]] = {}
    for true_idx, pred_idx in zip(y_true, y_pred):
        true_label = "unknown" if true_idx < 0 else model.labels[int(true_idx)]
        pred_label = model.labels[int(pred_idx)]
        confusion.setdefault(true_label, {})
        confusion[true_label][pred_label] = confusion[true_label].get(pred_label, 0) + 1

    metrics: Dict[str, Any] = {
        "count": len(examples),
        "target_label": model.target_label,
        "model_kind": model.model_kind,
        f"{model.target_label}_top1_accuracy": accuracy,
        f"{model.target_label}_topk_accuracy": topk_accuracy,
        "top_k": top_k,
        "heavy_precision": heavy_precision,
        "heavy_recall": heavy_recall,
        "heavy_gate_precision": heavy_precision,
        "heavy_gate_recall": heavy_recall,
        "heavy_gate_confusion": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        },
        "labels": model.labels,
        "confusion": confusion,
    }

    if tool_to_image:
        image_aliases = sorted(set(tool_to_image.values()))
        heavy_image_top1_hits: List[bool] = []
        heavy_image_topk_hits: List[bool] = []
        heavy_image_rows = 0
        for row_idx, example in enumerate(examples):
            true_image = example.label_image
            if true_image == NONE_LABEL:
                continue
            heavy_image_rows += 1
            primary_probs = {label: float(prob) for label, prob in zip(model.labels, probs[row_idx])}
            image_probs = aggregate_image_probs(
                primary_probs=primary_probs,
                target_label=model.target_label,
                tool_to_image=tool_to_image,
                image_aliases=image_aliases,
            )
            ranked_images = sorted(image_probs, key=image_probs.get, reverse=True)
            heavy_image_top1_hits.append(bool(ranked_images and ranked_images[0] == true_image))
            heavy_image_topk_hits.append(true_image in ranked_images[:top_k])
        metrics["heavy_image_count"] = heavy_image_rows
        metrics["heavy_image_top1_accuracy"] = (
            float(np.mean(heavy_image_top1_hits)) if heavy_image_top1_hits else 0.0
        )
        metrics["heavy_image_topk_accuracy"] = (
            float(np.mean(heavy_image_topk_hits)) if heavy_image_topk_hits else 0.0
        )

    return metrics


def load_examples(path: Path) -> List[ToolcallExample]:
    return [ToolcallExample.from_json(row) for row in iter_jsonl(path)]


def save_model(path: Path, model: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_json(), ensure_ascii=True, indent=2), encoding="utf-8")


def load_model(path: Path) -> Any:
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema = str(payload.get("schema", ""))
    if schema == "docker_toolcall_torch_sequence_v1":
        return TorchSequenceModel.from_json(payload)
    return MLPModel.from_json(payload)


def image_posterior_from_model(
    model: MLPModel,
    example: ToolcallExample,
    tool_to_image: Dict[str, str],
    image_aliases: Sequence[str],
) -> Dict[str, float]:
    proba = model.predict_one(example)
    return aggregate_image_probs(
        primary_probs=proba,
        target_label=model.target_label,
        tool_to_image=tool_to_image,
        image_aliases=image_aliases,
    )


def export_benchmark_traces(
    examples: Sequence[ToolcallExample],
    model: MLPModel,
    runtime_config: Path,
    images_file: Path,
    output: Path,
    step_ms: int,
    launch_step: int,
    posterior_repeat: int,
    include_none_labels: bool,
) -> int:
    tool_to_image = load_runtime_mapping(runtime_config)
    image_aliases = [alias for alias in load_image_aliases(images_file) if alias != NONE_LABEL]
    image_alias_set = set(image_aliases)
    kept_examples = [
        example
        for example in examples
        if (example.label_image != NONE_LABEL or include_none_labels)
        and (example.label_image == NONE_LABEL or example.label_image in image_alias_set)
    ]
    if kept_examples:
        x = model.vectorizer.transform(kept_examples)
        proba_matrix = model.predict_proba_matrix(x)
    else:
        proba_matrix = np.zeros((0, len(model.labels)), dtype=np.float32)
    rows: List[Dict[str, Any]] = []
    for row_idx, example in enumerate(kept_examples):
        primary_probs = {
            label: float(probability)
            for label, probability in zip(model.labels, proba_matrix[row_idx])
        }
        image_posterior = aggregate_image_probs(
            primary_probs=primary_probs,
            target_label=model.target_label,
            tool_to_image=tool_to_image,
            image_aliases=image_aliases,
        )
        rows.append(
            {
                "trace_id": example.example_id,
                "step_ms": step_ms,
                "launch_step": launch_step,
                "true_image": example.label_image,
                "true_is_heavy": example.label_image != NONE_LABEL,
                "posteriors": [dict(image_posterior) for _ in range(max(1, posterior_repeat))],
                "label_tool": example.label_tool,
                "session_id": example.session_id,
                "model_target_label": model.target_label,
            }
        )
    write_jsonl(output, rows)
    return len(rows)


def cmd_build_dataset(args: argparse.Namespace) -> None:
    all_examples: List[ToolcallExample] = []
    for trace_path in args.trace:
        all_examples.extend(
            build_examples_from_runtime_trace(
                trace_path=trace_path,
                runtime_config_path=args.runtime_config,
                include_none=args.include_none,
            )
        )
    write_jsonl(args.output, [example.to_json() for example in all_examples])
    image_counts = collections.Counter(example.label_image for example in all_examples)
    tool_counts = collections.Counter(label_for_example(example, "tool") for example in all_examples)
    print(
        json.dumps(
            {"examples": len(all_examples), "tool_label_counts": dict(tool_counts), "image_label_counts": dict(image_counts)},
            ensure_ascii=True,
            indent=2,
        )
    )


def cmd_train(args: argparse.Namespace) -> None:
    examples = load_examples(args.dataset)
    train_examples, dev_examples = split_examples(examples, dev_ratio=args.dev_ratio, seed=args.seed)
    model = train_predictor(
        model_kind=args.model_kind,
        train_examples=train_examples,
        dev_examples=dev_examples,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        max_vocab=args.max_vocab,
        min_count=args.min_count,
        target_label=args.target_label,
        use_posterior=not args.no_posterior_features,
        max_len=args.max_len,
        d_model=args.d_model,
        nhead=args.nhead,
        layers=args.layers,
        batch_size=args.batch_size,
        rl_warmup_epochs=args.rl_warmup_epochs,
        device=args.device,
        data_parallel=args.data_parallel,
        tool_to_image=load_runtime_mapping(args.runtime_config),
        reward_exact=args.reward_exact,
        reward_image_hit=args.reward_image_hit,
        reward_heavy_gate=args.reward_heavy_gate,
        penalty_false_positive=args.penalty_false_positive,
        penalty_false_negative=args.penalty_false_negative,
        penalty_wrong_image=args.penalty_wrong_image,
    )
    save_model(args.model_output, model)
    tool_to_image = load_runtime_mapping(args.runtime_config)
    metrics = {
        "train": evaluate_model(model, train_examples, top_k=args.top_k, tool_to_image=tool_to_image),
        "dev": evaluate_model(model, dev_examples, top_k=args.top_k, tool_to_image=tool_to_image),
        "train_count": len(train_examples),
        "dev_count": len(dev_examples),
        "model_output": str(args.model_output),
    }
    if args.metrics_output:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(json.dumps(metrics, ensure_ascii=True, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=True, indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    examples = load_examples(args.dataset)
    model = load_model(args.model)
    tool_to_image = load_runtime_mapping(args.runtime_config)
    metrics = evaluate_model(model, examples, top_k=args.top_k, tool_to_image=tool_to_image)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, ensure_ascii=True, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=True, indent=2))


def cmd_export_benchmark_traces(args: argparse.Namespace) -> None:
    examples = load_examples(args.dataset)
    model = load_model(args.model)
    count = export_benchmark_traces(
        examples=examples,
        model=model,
        runtime_config=args.runtime_config,
        images_file=args.images_file,
        output=args.output,
        step_ms=args.step_ms,
        launch_step=args.launch_step,
        posterior_repeat=args.posterior_repeat,
        include_none_labels=args.include_none_labels,
    )
    print(json.dumps({"traces": count, "output": str(args.output)}, ensure_ascii=True, indent=2))


def cmd_split(args: argparse.Namespace) -> None:
    examples = load_examples(args.dataset)
    train_examples, dev_examples = split_examples(examples, dev_ratio=args.dev_ratio, seed=args.seed)
    write_jsonl(args.train_output, [example.to_json() for example in train_examples])
    write_jsonl(args.dev_output, [example.to_json() for example in dev_examples])
    print(json.dumps({"train": len(train_examples), "dev": len(dev_examples)}, ensure_ascii=True, indent=2))


def cmd_pipeline(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / f"{args.prefix}.dataset.jsonl"
    model_path = args.output_dir / f"{args.prefix}.mlp.json"
    metrics_path = args.output_dir / f"{args.prefix}.metrics.json"
    benchmark_trace_path = args.output_dir / f"{args.prefix}.benchmark_traces.jsonl"

    examples: List[ToolcallExample] = []
    for trace_path in args.trace:
        examples.extend(
            build_examples_from_runtime_trace(
                trace_path=trace_path,
                runtime_config_path=args.runtime_config,
                include_none=args.include_none,
            )
        )
    write_jsonl(dataset_path, [example.to_json() for example in examples])

    train_examples, dev_examples = split_examples(examples, dev_ratio=args.dev_ratio, seed=args.seed)
    model = train_predictor(
        model_kind=args.model_kind,
        train_examples=train_examples,
        dev_examples=dev_examples,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        max_vocab=args.max_vocab,
        min_count=args.min_count,
        target_label=args.target_label,
        use_posterior=not args.no_posterior_features,
        max_len=args.max_len,
        d_model=args.d_model,
        nhead=args.nhead,
        layers=args.layers,
        batch_size=args.batch_size,
        rl_warmup_epochs=args.rl_warmup_epochs,
        device=args.device,
        data_parallel=args.data_parallel,
        tool_to_image=load_runtime_mapping(args.runtime_config),
        reward_exact=args.reward_exact,
        reward_image_hit=args.reward_image_hit,
        reward_heavy_gate=args.reward_heavy_gate,
        penalty_false_positive=args.penalty_false_positive,
        penalty_false_negative=args.penalty_false_negative,
        penalty_wrong_image=args.penalty_wrong_image,
    )
    save_model(model_path, model)
    tool_to_image = load_runtime_mapping(args.runtime_config)
    metrics = {
        "dataset": str(dataset_path),
        "model": str(model_path),
        "benchmark_traces": str(benchmark_trace_path),
        "target_label": model.target_label,
        "tool_label_counts": dict(collections.Counter(label_for_example(example, "tool") for example in examples)),
        "image_label_counts": dict(collections.Counter(example.label_image for example in examples)),
        "train": evaluate_model(model, train_examples, top_k=args.top_k, tool_to_image=tool_to_image),
        "dev": evaluate_model(model, dev_examples, top_k=args.top_k, tool_to_image=tool_to_image),
    }
    trace_count = export_benchmark_traces(
        examples=examples,
        model=model,
        runtime_config=args.runtime_config,
        images_file=args.images_file,
        output=benchmark_trace_path,
        step_ms=args.step_ms,
        launch_step=args.launch_step,
        posterior_repeat=args.posterior_repeat,
        include_none_labels=False,
    )
    metrics["benchmark_trace_count"] = trace_count
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=True, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=True, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Docker heavy-toolcall data, training, and evaluation framework.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-dataset", help="Convert runtime_trace.jsonl files into supervised examples.")
    build.add_argument("--trace", type=Path, nargs="+", required=True)
    build.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    build.add_argument("--output", type=Path, default=BASE_DIR / "run_metrics/docker_toolcall_dataset.jsonl")
    build.add_argument("--include-none", action="store_true", help="Keep non-Docker tool calls as __none__ labels.")
    build.set_defaults(func=cmd_build_dataset)

    split = subparsers.add_parser("split", help="Create deterministic train/dev JSONL files.")
    split.add_argument("--dataset", type=Path, required=True)
    split.add_argument("--train-output", type=Path, required=True)
    split.add_argument("--dev-output", type=Path, required=True)
    split.add_argument("--dev-ratio", type=float, default=0.25)
    split.add_argument("--seed", type=int, default=248)
    split.set_defaults(func=cmd_split)

    train = subparsers.add_parser("train", help="Train a small MLP next-action predictor.")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--model-output", type=Path, default=BASE_DIR / "run_metrics/docker_toolcall_mlp.json")
    train.add_argument("--metrics-output", type=Path, default=None)
    train.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    train.add_argument("--model-kind", choices=["bow_mlp", "transformer", "rl"], default="bow_mlp")
    train.add_argument("--target-label", choices=["tool", "image"], default="tool")
    train.add_argument("--dev-ratio", type=float, default=0.25)
    train.add_argument("--hidden-size", type=int, default=64)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--learning-rate", type=float, default=0.08)
    train.add_argument("--seed", type=int, default=248)
    train.add_argument("--max-vocab", type=int, default=2000)
    train.add_argument("--min-count", type=int, default=1)
    train.add_argument("--top-k", type=int, default=2)
    train.add_argument("--max-len", type=int, default=96)
    train.add_argument("--d-model", type=int, default=128)
    train.add_argument("--nhead", type=int, default=4)
    train.add_argument("--layers", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--data-parallel", action="store_true")
    train.add_argument("--rl-warmup-epochs", type=int, default=2)
    train.add_argument("--reward-exact", type=float, default=0.35)
    train.add_argument("--reward-image-hit", type=float, default=1.0)
    train.add_argument("--reward-heavy-gate", type=float, default=0.25)
    train.add_argument("--penalty-false-positive", type=float, default=0.35)
    train.add_argument("--penalty-false-negative", type=float, default=0.65)
    train.add_argument("--penalty-wrong-image", type=float, default=0.25)
    train.add_argument(
        "--no-posterior-features",
        action="store_true",
        help="Train from task/thought/history context only; ignore tool_posterior features.",
    )
    train.set_defaults(func=cmd_train)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a trained predictor on a dataset.")
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    evaluate.add_argument("--output", type=Path, default=None)
    evaluate.add_argument("--top-k", type=int, default=2)
    evaluate.set_defaults(func=cmd_evaluate)

    export = subparsers.add_parser(
        "export-benchmark-traces",
        help="Export predicted image posterior traces for speculative_tool_mvp.py.",
    )
    export.add_argument("--dataset", type=Path, required=True)
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    export.add_argument("--images-file", type=Path, default=BASE_DIR / "example_images.json")
    export.add_argument("--output", type=Path, default=BASE_DIR / "run_metrics/docker_predicted_traces.jsonl")
    export.add_argument("--step-ms", type=int, default=300)
    export.add_argument("--launch-step", type=int, default=4)
    export.add_argument("--posterior-repeat", type=int, default=4)
    export.add_argument("--include-none-labels", action="store_true")
    export.set_defaults(func=cmd_export_benchmark_traces)

    pipeline = subparsers.add_parser("pipeline", help="Build dataset, train, evaluate, and export benchmark traces.")
    pipeline.add_argument("--trace", type=Path, nargs="+", required=True)
    pipeline.add_argument("--runtime-config", type=Path, default=BASE_DIR / "example_runtime_config.json")
    pipeline.add_argument("--images-file", type=Path, default=BASE_DIR / "example_images.json")
    pipeline.add_argument("--output-dir", type=Path, default=BASE_DIR / "run_metrics/docker_toolcall_pipeline")
    pipeline.add_argument("--prefix", default="docker_toolcall")
    pipeline.add_argument("--include-none", action="store_true")
    pipeline.add_argument("--model-kind", choices=["bow_mlp", "transformer", "rl"], default="bow_mlp")
    pipeline.add_argument("--target-label", choices=["tool", "image"], default="tool")
    pipeline.add_argument("--dev-ratio", type=float, default=0.25)
    pipeline.add_argument("--hidden-size", type=int, default=64)
    pipeline.add_argument("--epochs", type=int, default=300)
    pipeline.add_argument("--learning-rate", type=float, default=0.08)
    pipeline.add_argument("--seed", type=int, default=248)
    pipeline.add_argument("--max-vocab", type=int, default=2000)
    pipeline.add_argument("--min-count", type=int, default=1)
    pipeline.add_argument("--top-k", type=int, default=2)
    pipeline.add_argument("--max-len", type=int, default=96)
    pipeline.add_argument("--d-model", type=int, default=128)
    pipeline.add_argument("--nhead", type=int, default=4)
    pipeline.add_argument("--layers", type=int, default=2)
    pipeline.add_argument("--batch-size", type=int, default=128)
    pipeline.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    pipeline.add_argument("--data-parallel", action="store_true")
    pipeline.add_argument("--rl-warmup-epochs", type=int, default=2)
    pipeline.add_argument("--reward-exact", type=float, default=0.35)
    pipeline.add_argument("--reward-image-hit", type=float, default=1.0)
    pipeline.add_argument("--reward-heavy-gate", type=float, default=0.25)
    pipeline.add_argument("--penalty-false-positive", type=float, default=0.35)
    pipeline.add_argument("--penalty-false-negative", type=float, default=0.65)
    pipeline.add_argument("--penalty-wrong-image", type=float, default=0.25)
    pipeline.add_argument(
        "--no-posterior-features",
        action="store_true",
        help="Train from task/thought/history context only; ignore tool_posterior features.",
    )
    pipeline.add_argument("--step-ms", type=int, default=300)
    pipeline.add_argument("--launch-step", type=int, default=4)
    pipeline.add_argument("--posterior-repeat", type=int, default=4)
    pipeline.set_defaults(func=cmd_pipeline)

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
