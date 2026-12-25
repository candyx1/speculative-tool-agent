"""Replay fixed request offsets while feeding actual tool results into the next decision."""

import gzip
import json
import queue
import subprocess
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from statistics import fmean

from . import CHECKPOINT, PG, ROOT
from .docker import DockerBackend
from .runtime import POLICIES, Runtime
from .workload import ALIASES, accepted, command, local, setup

SCHEDULES = json.loads((ROOT / "assets/schedules.json").read_text())


def arrivals(runtime, schedule, start, speed):
    """Queue requests on arrival, even while a prior tool is executing."""
    inbox = queue.Queue()
    stop = threading.Event()

    def produce():
        try:
            for index, item in enumerate(schedule):
                target = start + round(item["at_ns"] / speed)
                if stop.wait(max(0, (target - time.monotonic_ns()) / 1e9)):
                    break
                if "tool" in item:
                    tool = item["tool"]
                    item = runtime.arrive(index, tool, item["args"], ALIASES.get(tool))
                inbox.put(item)
        except Exception as exc:  # noqa: BLE001 -- propagate worker failures to the caller
            inbox.put(exc)
        finally:
            inbox.put(None)

    thread = threading.Thread(target=produce)
    thread.start()
    try:
        for item in iter(inbox.get, None):
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


def execute(runtime, work, request):
    pool = runtime.pool
    tool, args, alias = request["tool_name"], request["tool_args"], request["image_alias"]
    start = time.monotonic_ns()
    wait = 0.0
    ok = True
    try:
        if alias:
            argv = command(work, tool, args)
            with pool.lease(alias) as handle:
                wait = (time.monotonic_ns() - start) / 1e9
                output = pool.backend.execute(handle, argv)
        else:
            output = local(work, tool, args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        ok, output = False, str(exc)
    end = time.monotonic_ns()
    runtime.finish(request, ok, output)
    return {
        "tool": tool,
        "ok": ok,
        "done_ns": end,
        "queue_s": (start - request["monotonic_ns"]) / 1e9,
        "response_s": (end - request["monotonic_ns"]) / 1e9,
        "wait_s": wait,
    }


def metrics(runtime, calls):
    pg = [c for c in calls if c["tool"] == "sql_query"]
    pool = runtime.pool
    resources = list(pool.backend.resources.values())

    def total(key, alias=None):
        selected = [r for r in resources if alias is None or r["alias"] == alias]
        if selected and all(r.get(key) is not None for r in selected):
            return sum(r[key] for r in selected)

    return {
        "memory_mib_seconds": total("memory_mib_seconds"),
        "pg_memory_mib_seconds": total("memory_mib_seconds", PG),
        "cpu_seconds": total("cpu_seconds"),
        "preparation_wait_seconds": sum(c["wait_s"] for c in calls),
        "pg_first_response_seconds": pg[0]["response_s"],
        "pg_followup_response_mean_seconds": fmean(c["response_s"] for c in pg[1:]),
        "pg_rebuilds": sum(
            r["alias"] == PG and r["started_ns"] > pg[0]["done_ns"] for r in resources
        ),
        "pg_retirements": sum(e["type"] == "retirement" for e in runtime.events),
        "predictions": sum(e["type"] == "prediction" for e in runtime.events),
        "speculative_prepares": len(pool.speculative),
        "unused_speculative_prepares": len(set(pool.speculative) - pool.consumed),
        "queue_wait_seconds": sum(c["queue_s"] for c in calls),
    }


def replay(reference, policy, images, *, speed=1.0, checkpoint=CHECKPOINT, output=None):
    source = SCHEDULES[reference]
    frozen = None
    if policy == "learned20":
        with gzip.open(ROOT / "assets/reference.json.gz", "rt") as f:
            frozen = json.load(f)[reference]
    with tempfile.TemporaryDirectory(prefix="toolcallspec-") as tmp:
        work = Path(tmp).resolve()
        task = setup(work, source["project"])
        calls = []
        with (
            closing(DockerBackend(work, images)) as backend,
            closing(Runtime(backend, POLICIES[policy], checkpoint=checkpoint)) as runtime,
        ):
            start = time.monotonic_ns()
            with closing(arrivals(runtime, source["schedule"], start, speed)) as stream:
                for item in stream:
                    if "step" in item:
                        runtime.decide(task, item["step"], frozen)
                    elif "tool_name" in item:
                        calls.append(execute(runtime, work, item))
        elapsed = (time.monotonic_ns() - start) / 1e9
        errors = runtime.pool.errors + [o["output"] for o in runtime.observations if not o["ok"]]
        result = dict(
            reference_id=reference,
            task_id=source["project"],
            policy=policy,
            speed=speed,
            success=not errors and accepted(work, runtime.observations),
            errors=errors,
            replay_seconds=elapsed,
            **metrics(runtime, calls),
        )
        if output:
            detail = {
                "result": result,
                "images": images,
                "calls": calls,
                "events": runtime.events,
                "resources": backend.resources,
            }
            (output / f"{reference}-{policy}.json").write_text(json.dumps(detail, indent=2) + "\n")
        return result
