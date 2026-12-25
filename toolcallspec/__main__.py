"""Train, evaluate, and replay the Docker lifecycle experiments."""

import argparse
import gzip
import json
import math
import subprocess
from pathlib import Path

from . import CHECKPOINT, DEVELOPMENT
from .docker import IMAGES, resolve_images
from .replay import SCHEDULES, replay
from .results import archived, summarize
from .runtime import POLICIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summary", help="Aggregate archived measurements offline")
    summary.add_argument("--by-trace", action="store_true", help="Give each replay equal weight")
    train = commands.add_parser("train", help="Fit the reuse model and calibrate temperature")
    train.add_argument("--steps", type=int, default=800)
    train.add_argument("--output", type=Path, required=True)
    evaluate_parser = commands.add_parser("evaluate", help="Score the calibration split offline")
    for cmd in (train, evaluate_parser):
        cmd.add_argument("--data", type=Path, default=DEVELOPMENT)
    run = commands.add_parser("replay", help="Run fixed tool requests in local Docker containers")
    run.add_argument(
        "--trace", choices=[*SCHEDULES, "all"], default="ts-pattern-storage-baseline-r1"
    )
    run.add_argument("--policy", nargs="+", choices=POLICIES, default=["rule_learned"])
    run.add_argument(
        "--speed", type=float, default=1.0, help="Divide arrival offsets by this factor"
    )
    run.add_argument("--images", type=Path, help="JSON map of environment aliases to local images")
    run.add_argument("--output", type=Path, help="New directory for per-run JSON details")
    for cmd in (evaluate_parser, run):
        cmd.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    try:
        if args.command == "summary":
            result = {k: summarize(archived(k), args.by_trace) for k in ("fusion", "retention")}
        elif args.command in ("train", "evaluate"):
            from .train import development, evaluate, fit

            training, calibration = development(args.data)
            if args.command == "train":
                if args.steps < 1:
                    parser.error("--steps must be positive")
                model = fit(training, calibration, args.steps)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(args.output, "xt", encoding="utf-8") as f:
                    json.dump(model, f)
                result = evaluate(args.output, calibration)
            else:
                result = evaluate(args.checkpoint, calibration)
        else:
            if not math.isfinite(args.speed) or args.speed <= 0:
                parser.error("--speed must be finite and positive")
            images = resolve_images(json.loads(args.images.read_text()) if args.images else IMAGES)
            if args.output:
                args.output.mkdir(parents=True, exist_ok=False)
            rows = []
            for trace in SCHEDULES if args.trace == "all" else [args.trace]:
                for policy in dict.fromkeys(args.policy):
                    row = replay(
                        trace,
                        policy,
                        images,
                        speed=args.speed,
                        checkpoint=args.checkpoint,
                        output=args.output,
                    )
                    rows.append(row)
                    print(json.dumps(row), flush=True)
            if len(rows) > 1:
                print(json.dumps(summarize(rows), indent=2))
            return int(not all(r["success"] for r in rows))
        print(json.dumps(result, indent=2))
    except ModuleNotFoundError as exc:
        parser.exit(
            1,
            f"{exc}. Install dependencies with python -m pip install -r toolcallspec/requirements.txt\n",
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
