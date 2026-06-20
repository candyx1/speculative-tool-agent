from __future__ import annotations

import ast
import os
from collections import Counter

from .pattern_store import ArgMapper, PatternRule, PatternStore
from .utils import Utils


def parse_action(action):
    if not action or "[" not in action or not action.endswith("]"):
        return None, None
    index = action.find("[")
    return action[:index].strip().capitalize(), action[index + 1:-1].strip()


def extract_similar_titles(observation):
    if not observation or "Similar:" not in observation:
        return []
    _, raw_titles = observation.split("Similar:", 1)
    raw_titles = raw_titles.strip().rstrip(".")
    try:
        parsed = ast.literal_eval(raw_titles)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed]


def infer_status(action, observation, done):
    action_name, _ = parse_action(action)
    if done or action_name == "Finish":
        return "done"
    if action_name == "Search" and observation and observation.startswith("Could not find"):
        return "miss"
    return "ok"


def build_signature(action, observation, done):
    action_name, _ = parse_action(action)
    if action_name is None:
        return None
    status = infer_status(action, observation, done)
    return f"{action_name}:{status}"


def infer_arg_mapper(previous_action, previous_observation, target_action):
    _, prev_arg = parse_action(previous_action)
    _, target_arg = parse_action(target_action)

    if not target_arg:
        return ArgMapper(kind="literal", value="")

    if prev_arg and target_arg == prev_arg:
        return ArgMapper(kind="previous_arg")

    similar_titles = extract_similar_titles(previous_observation)
    for idx, title in enumerate(similar_titles):
        if target_arg == title:
            return ArgMapper(kind="previous_similar_title", index=idx)

    return ArgMapper(kind="literal", value=target_arg)


def build_events_from_trajectory(normal_obs):
    actions = normal_obs.get("actions", [])
    observations = normal_obs.get("observations", [])
    events = []
    for idx, action in enumerate(actions):
        observation = observations[idx] if idx < len(observations) else ""
        done = idx == len(actions) - 1 and parse_action(action)[0] == "Finish"
        signature = build_signature(action, observation, done)
        if signature is None:
            continue
        action_name, action_arg = parse_action(action)
        events.append(
            {
                "action": action,
                "action_name": action_name,
                "action_arg": action_arg,
                "observation": observation,
                "similar_titles": extract_similar_titles(observation),
                "done": done,
                "signature": signature,
            }
        )
    return events


def mine_patterns_from_directory(base_path, max_context=2, min_support=2, min_confidence=0.25):
    context_counts = Counter()
    full_rule_counts = Counter()
    mapper_rule_counts = Counter()
    action_rule_counts = Counter()
    examples = {}
    literal_value_counts = {}
    action_strategy_counts = {}

    for folder_name in os.listdir(base_path):
        normal_path = os.path.join(base_path, folder_name, "normalobs.json")
        if not os.path.exists(normal_path):
            continue

        normal_obs = Utils.read_json(normal_path)
        events = build_events_from_trajectory(normal_obs)
        if len(events) < 2:
            continue

        for target_idx in range(1, len(events)):
            previous_event = events[target_idx - 1]
            target_event = events[target_idx]
            mapper = infer_arg_mapper(
                previous_event["action"],
                previous_event["observation"],
                target_event["action"],
            )

            for context_size in range(1, min(max_context, target_idx) + 1):
                context = tuple(
                    event["signature"] for event in events[target_idx - context_size:target_idx]
                )
                context_counts[context] += 1
                key = (
                    context,
                    target_event["action_name"],
                    mapper.kind,
                    mapper.value,
                    mapper.index,
                )
                full_rule_counts[key] += 1
                examples.setdefault(
                    key,
                    {
                        "example_previous_action": previous_event["action"],
                        "example_target_action": target_event["action"],
                        "source_idx": folder_name,
                    },
                )
                if mapper.kind == "literal":
                    mapper_key = (
                        context,
                        target_event["action_name"],
                        mapper.kind,
                        None,
                        None,
                    )
                    mapper_rule_counts[mapper_key] += 1
                    examples.setdefault(
                        mapper_key,
                        {
                            "example_previous_action": previous_event["action"],
                            "example_target_action": target_event["action"],
                            "source_idx": folder_name,
                        },
                    )
                    literal_value_counts.setdefault(mapper_key, Counter())[mapper.value or ""] += 1

                action_key = (
                    context,
                    target_event["action_name"],
                    "action_only",
                    None,
                    None,
                )
                action_rule_counts[action_key] += 1
                examples.setdefault(
                    action_key,
                    {
                        "example_previous_action": previous_event["action"],
                        "example_target_action": target_event["action"],
                        "source_idx": folder_name,
                    },
                )
                action_strategy_counts.setdefault(action_key, Counter())[(mapper.kind, mapper.index)] += 1
                if mapper.kind == "literal":
                    literal_value_counts.setdefault(action_key, Counter())[mapper.value or ""] += 1

    rules = []
    for key, support in full_rule_counts.items():
        context, target, kind, value, index = key
        context_support = context_counts[context]
        if support < min_support or context_support == 0:
            continue
        confidence = support / context_support
        if confidence < min_confidence:
            continue
        rules.append(
            PatternRule(
                context=context,
                target=target,
                arg_mapper=ArgMapper(kind=kind, value=value, index=index),
                confidence=confidence,
                support=support,
                context_support=context_support,
                rule_level="full",
                metadata={**examples.get(key, {}), "rule_level": "full"},
            )
        )

    for key, support in mapper_rule_counts.items():
        context, target, kind, value, index = key
        context_support = context_counts[context]
        if support < min_support or context_support == 0:
            continue
        confidence = support / context_support
        if confidence < min_confidence:
            continue
        metadata = {**examples.get(key, {}), "rule_level": "mapper"}
        literal_counter = literal_value_counts.get(key, Counter())
        if literal_counter:
            metadata["literal_candidates"] = [
                {"value": literal_value, "support": literal_support}
                for literal_value, literal_support in literal_counter.most_common()
                if literal_value
            ]
        rules.append(
            PatternRule(
                context=context,
                target=target,
                arg_mapper=ArgMapper(kind=kind, value=value, index=index),
                confidence=confidence,
                support=support,
                context_support=context_support,
                rule_level="mapper",
                metadata=metadata,
            )
        )

    for key, support in action_rule_counts.items():
        context, target, kind, value, index = key
        context_support = context_counts[context]
        if support < min_support or context_support == 0:
            continue
        confidence = support / context_support
        if confidence < min_confidence:
            continue
        metadata = {**examples.get(key, {}), "rule_level": "action_only"}
        strategy_counter = action_strategy_counts.get(key, Counter())
        metadata["arg_strategy_counts"] = [
            {"kind": strategy_kind, "index": strategy_index, "support": strategy_support}
            for (strategy_kind, strategy_index), strategy_support in strategy_counter.most_common()
        ]
        literal_counter = literal_value_counts.get(key, Counter())
        if literal_counter:
            metadata["literal_candidates"] = [
                {"value": literal_value, "support": literal_support}
                for literal_value, literal_support in literal_counter.most_common()
                if literal_value
            ]
        rules.append(
            PatternRule(
                context=context,
                target=target,
                arg_mapper=ArgMapper(kind=kind, value=value, index=index),
                confidence=confidence,
                support=support,
                context_support=context_support,
                rule_level="action_only",
                metadata=metadata,
            )
        )

    return PatternStore(rules)
