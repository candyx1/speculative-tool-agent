"""Bounded observations shared by the first-use rules and the retention model."""

import difflib
import json
import re
from copy import deepcopy
from pathlib import PurePosixPath


def hide_test_timing(output):
    return re.sub(
        r"(\b\d+ (?:passed|failed|errors?|skipped)[^\n]*?) in \d+(?:\.\d+)?s\b", r"\1", output
    )


def summarize(observations):
    reads = {}
    documents = {}
    changes = []
    checks = []
    for item in observations:
        tool = item.get("tool_name", "")
        args = item.get("args", {})
        output = hide_test_timing(str(item.get("output", "")))
        ok = item.get("ok", item.get("status") == "success")
        path = str(args.get("path", "")).removeprefix("/workspace/").removeprefix("./")
        if tool == "read_file" and ok:
            reads[path] = output
            if PurePosixPath(path).name.lower() in ("readme.md", "readme.rst", "ticket.md"):
                documents[path] = output[:2000]
        if tool == "write_file" and ok:
            before = reads.get(path, "")
            after = args.get("content", "")
            diff = "\n".join(
                difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="")
            )
            changes.append({"path": path, "diff": diff[:2400]})
            reads[path] = after
        if tool in ("run_pytest", "run_node", "run_shell_in_docker", "run_python", "sql_query"):
            checks.append({"tool": tool, "ok": bool(ok), "args": args, "output": output[-1600:]})
    return {
        "changes": changes[-6:],
        "checks": checks[-6:],
        "documents": dict(list(documents.items())[:4]),
    }


def _strings(node):
    if not isinstance(node, (dict, list)):
        return
    for key, item in node.items() if isinstance(node, dict) else enumerate(node):
        if isinstance(item, str):
            yield len(item), node, key
        else:
            yield from _strings(item)


def encode_memory(memory, max_chars=4000):
    if max_chars < 128:
        raise ValueError("Memory budget too small")
    # Preserve recent commitments and checks, plus the same observed documents.
    value = {
        "checks": deepcopy(memory.get("checks", [])[-2:]),
        "changes": deepcopy(memory.get("changes", [])[-2:]),
        "documents": deepcopy(memory.get("documents", {})),
    }
    for check in value["checks"]:
        check["output"] = str(check.get("output", ""))[-400:]
    for change in value["changes"]:
        change["diff"] = str(change.get("diff", ""))[:800]
    trimmed = value != memory
    value["feature_schema"] = "bounded_progress_v1"
    value["truncated"] = trimmed
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    # Shorten values inside the tree, never serialized bytes. Large arbitrary
    # arguments are bounded too; exact short script paths remain unchanged.
    while len(encoded) > max_chars:
        largest = max(_strings(value), key=lambda item: item[0], default=None)
        if largest and largest[0] > 80:
            size, parent, key = largest
            parent[key] = parent[key][: max(80, size // 2)]
        elif len(value["checks"]) > 1:
            value["checks"].pop(0)
        elif len(value["changes"]) > 1:
            value["changes"].pop(0)
        elif len(value["documents"]) > 1:
            del value["documents"][next(reversed(value["documents"]))]
        else:
            # Adversarially large keys/containers must still produce valid JSON.
            value = {
                "checks": [],
                "changes": [],
                "documents": {},
                "feature_schema": "bounded_progress_v1",
                "overflow": True,
            }
        value["truncated"] = True
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return encoded


def prediction_memory(observations):
    visible = [{**row, "output": str(row.get("output", ""))[:4000]} for row in observations]
    return encode_memory(summarize(visible))


PATTERNS = {
    "python-build": r"pytest|python|unittest|traceback|\.py\b|pyproject|setup\.cfg",
    "node-build": r"typescript|javascript|esbuild|node\b|\.tsx?\b|\.cjs\b|package\.json|tsconfig",
    "postgres-client": r"postgres|psql|sql_query|\.sql\b",
}
TOOLS = {"python-build": "run_pytest", "node-build": "run_node", "postgres-client": "sql_query"}


def rule_candidates(context):
    task = context["task"]
    if re.search(r"不执行|无需执行|静态文档|license.*only", task, re.IGNORECASE):
        return []
    scores = {
        alias: len(re.findall(pattern, task, re.IGNORECASE)) for alias, pattern in PATTERNS.items()
    }
    observations = []
    for age, raw in enumerate(reversed(context["history"][-8:])):
        try:
            event = json.loads(raw)
            text = event.get("observation", "")
            observations.append(event)
        except (ValueError, TypeError):
            text = raw
        for alias, pattern in PATTERNS.items():
            scores[alias] += len(re.findall(pattern, text, re.IGNORECASE)) / (age + 1)
    # Generic producer/consumer workflow rule, without project or task IDs.
    if any("interop" in e.get("observation", "").lower() for e in observations):
        for event in observations:
            tool = event.get("tool", "")
            if (
                tool in ("run_node", "run_pytest", "run_shell_in_docker")
                and event.get("status") == "success"
            ):
                if re.search(r"CONTRACT_OK|\d+ passed", event.get("observation", "")):
                    other = "python-build" if tool == "run_node" else "node-build"
                    scores[other] += 100
                break
    eligible = sorted((value, alias) for alias, value in scores.items() if value > 0)
    return [(alias, TOOLS[alias], 0.95) for value, alias in reversed(eligible)]


def history(observations):
    def entry(tool, status, output):
        return json.dumps(
            {"tool": tool, "status": status, "observation": output[:4000], "evidence": {}},
            ensure_ascii=False,
            sort_keys=True,
        )

    if not observations:
        return []
    recent = [
        entry(o["tool_name"], "success" if o["ok"] else "error", o["output"])
        for o in observations[-7:]
    ]
    return recent + [entry("working_memory", "observed", prediction_memory(observations))]
