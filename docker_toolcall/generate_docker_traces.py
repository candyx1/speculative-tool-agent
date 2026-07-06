from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List


BASE_DIR = Path(__file__).resolve().parent


def normalize_distribution(values: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(0.0, value) for value in values.values())
    if total <= 0:
        uniform = 1.0 / max(len(values), 1)
        return {key: uniform for key in values}
    return {key: max(0.0, value) / total for key, value in values.items()}


def posterior_for_step(
    *,
    aliases: List[str],
    true_image: str,
    step: int,
    launch_step: int,
    mode: str,
    rng: random.Random,
) -> Dict[str, float]:
    values = {alias: rng.uniform(0.02, 0.16) for alias in aliases}
    progress = step / max(launch_step, 1)

    if mode == "easy":
        true_score = 0.35 + 0.45 * progress + rng.uniform(-0.04, 0.04)
    elif mode == "late":
        true_score = 0.10 + 0.70 * max(0.0, progress - 0.45) / 0.55 + rng.uniform(-0.04, 0.04)
    elif mode == "ambiguous":
        true_score = 0.22 + 0.35 * progress + rng.uniform(-0.05, 0.05)
        distractor = rng.choice([alias for alias in aliases if alias != true_image])
        values[distractor] = true_score + rng.uniform(-0.08, 0.10)
    elif mode == "wrong":
        true_score = 0.08 + 0.20 * progress + rng.uniform(-0.03, 0.03)
        distractor = rng.choice([alias for alias in aliases if alias != true_image])
        values[distractor] = 0.45 + 0.30 * progress + rng.uniform(-0.04, 0.04)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    values[true_image] = true_score
    return normalize_distribution(values)


def generate_trace(index: int, aliases: List[str], rng: random.Random) -> Dict[str, object]:
    mode = rng.choices(
        ["easy", "late", "ambiguous", "wrong"],
        weights=[0.35, 0.30, 0.25, 0.10],
        k=1,
    )[0]
    true_image = rng.choice(aliases)
    launch_step = rng.randint(4, 8)
    reasoning_steps = launch_step
    step_ms = rng.choice([250, 300, 400, 500])
    posteriors = [
        posterior_for_step(
            aliases=aliases,
            true_image=true_image,
            step=step,
            launch_step=launch_step,
            mode=mode,
            rng=rng,
        )
        for step in range(1, reasoning_steps + 1)
    ]
    return {
        "trace_id": f"{mode}-{index:04d}",
        "mode": mode,
        "step_ms": step_ms,
        "launch_step": launch_step,
        "true_image": true_image,
        "posteriors": posteriors,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate synthetic Docker image posterior traces.")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "docker_traces.generated.jsonl")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=248)
    parser.add_argument(
        "--aliases",
        default="python-build,node-build",
        help="Comma-separated image aliases matching the images file.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    aliases = [item.strip() for item in args.aliases.split(",") if item.strip()]
    if len(aliases) < 2:
        raise SystemExit("--aliases must contain at least two image aliases.")
    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index in range(1, max(1, args.n) + 1):
            handle.write(json.dumps(generate_trace(index, aliases, rng), sort_keys=True) + "\n")
    print(f"wrote {max(1, args.n)} traces to {args.output}")


if __name__ == "__main__":
    main()
