"""Aggregate repetitions within each task before giving each task equal weight."""

import csv
from collections import defaultdict
from statistics import fmean

from . import ROOT


def archived(experiment):
    with (ROOT / "results" / (experiment + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["success"] = row["success"] == "True"
    return rows


def summarize(rows, by_trace=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"]].append(row)
    result = {}
    for policy, group in groups.items():
        metrics = {
            "runs": len(group),
            "successes": sum(r["success"] for r in group),
            "rebuilds": sum(int(r["pg_rebuilds"]) for r in group),
        }
        for key in (
            "memory_mib_seconds",
            "pg_memory_mib_seconds",
            "cpu_seconds",
            "preparation_wait_seconds",
            "pg_first_response_seconds",
            "pg_followup_response_mean_seconds",
            "queue_wait_seconds",
        ):
            if key not in group[0]:
                continue
            if any(r.get(key) in (None, "") for r in group):
                metrics[key] = None
                continue
            buckets = defaultdict(list)
            for row in group:
                buckets[None if by_trace else row["task_id"]].append(float(row[key]))
            metrics[key] = round(fmean(map(fmean, buckets.values())), 6)
        result[policy] = metrics
    return result
