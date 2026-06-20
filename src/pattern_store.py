from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

from .utils import Utils


@dataclass(frozen=True)
class ArgMapper:
    kind: str
    value: str | None = None
    index: int | None = None

    @classmethod
    def from_dict(cls, data):
        return cls(
            kind=data["kind"],
            value=data.get("value"),
            index=data.get("index"),
        )


@dataclass
class PatternRule:
    context: tuple[str, ...]
    target: str
    arg_mapper: ArgMapper
    confidence: float
    support: int
    context_support: int
    rule_level: str = "full"
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        return cls(
            context=tuple(data["context"]),
            target=data["target"],
            arg_mapper=ArgMapper.from_dict(data["arg_mapper"]),
            confidence=float(data["confidence"]),
            support=int(data["support"]),
            context_support=int(data["context_support"]),
            rule_level=data.get("rule_level", data.get("metadata", {}).get("rule_level", "full")),
            metadata=data.get("metadata", {}),
        )

    def to_dict(self):
        payload = asdict(self)
        payload["context"] = list(self.context)
        return payload

    def matches(self, history: Sequence[str]) -> bool:
        if len(history) < len(self.context):
            return False
        return tuple(history[-len(self.context):]) == self.context

    def specificity_rank(self) -> int:
        if self.rule_level == "full":
            return 2
        if self.rule_level == "mapper":
            return 1
        return 0


class PatternStore:
    def __init__(self, rules: Iterable[PatternRule] | None = None):
        self.rules = list(rules or [])

    def __len__(self):
        return len(self.rules)

    def is_empty(self) -> bool:
        return len(self.rules) == 0

    def add(self, rule: PatternRule):
        self.rules.append(rule)

    def match(self, history: Sequence[str], limit: int | None = None) -> list[PatternRule]:
        matches = [rule for rule in self.rules if rule.matches(history)]
        matches.sort(
            key=lambda rule: (
                len(rule.context),
                rule.specificity_rank(),
                rule.confidence,
                rule.support,
            ),
            reverse=True,
        )
        if limit is None:
            return matches
        return matches[:limit]

    def save(self, path: str):
        Utils.save_json({"rules": [rule.to_dict() for rule in self.rules]}, path)

    @classmethod
    def load(cls, path: str) -> "PatternStore":
        payload = Utils.read_json(path)
        rules = [PatternRule.from_dict(rule) for rule in payload.get("rules", [])]
        return cls(rules)


def _dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    output = []
    seen = set()
    for value in values:
        if value is None:
            continue
        normalized = str(value).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        output.append(normalized)
    return output


def get_literal_candidates(rule: PatternRule, limit: int | None = None) -> list[str]:
    if rule.arg_mapper.value is not None:
        values = [rule.arg_mapper.value]
    else:
        values = [
            entry.get("value")
            for entry in rule.metadata.get("literal_candidates", [])
            if entry.get("value")
        ]
    values = _dedupe_preserve_order(values)
    if limit is None:
        return values
    return values[:limit]


def resolve_rule_arguments(rule: PatternRule, previous_event=None, max_values: int = 3) -> list[str]:
    mapper_kind = rule.arg_mapper.kind
    previous_event = previous_event or {}

    if mapper_kind == "literal":
        return get_literal_candidates(rule, limit=max_values)

    if mapper_kind == "previous_arg":
        return _dedupe_preserve_order([previous_event.get("action_arg")])[:max_values]

    if mapper_kind == "previous_similar_title":
        titles = previous_event.get("similar_titles", [])
        index = rule.arg_mapper.index
        if index is None or index >= len(titles):
            return []
        return _dedupe_preserve_order([titles[index]])[:max_values]

    if mapper_kind != "action_only":
        return []

    candidates = []
    strategies = rule.metadata.get("arg_strategy_counts", [])
    titles = previous_event.get("similar_titles", [])
    previous_arg = previous_event.get("action_arg")
    for strategy in strategies:
        kind = strategy.get("kind")
        index = strategy.get("index")
        if kind == "previous_arg":
            candidates.append(previous_arg)
        elif kind == "previous_similar_title":
            if index is not None and index < len(titles):
                candidates.append(titles[index])
        elif kind == "literal":
            candidates.extend(get_literal_candidates(rule, limit=max_values))

    if not candidates and previous_arg and rule.target.lower() == "finish":
        candidates.append(previous_arg)
    if not candidates and titles and rule.target.lower() in {"search", "lookup"}:
        candidates.extend(titles[:max_values])
    if not candidates:
        candidates.extend(get_literal_candidates(rule, limit=max_values))
    return _dedupe_preserve_order(candidates)[:max_values]
