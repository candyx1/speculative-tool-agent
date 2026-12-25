"""Causal execution facts, extracted exclusively from events before cutoff.

SQL exit success is not business validation. Unknown contract/dependency state
stays unknown. Successful file writes conservatively invalidate prior checks;
no final workspace, task identity, future acceptance, or target is inspected.
"""

import math

NAMES = [
    "idle_log_seconds",
    "has_prior_execution",
    "request_count_log",
    "last_execution_ok",
    "execution_status_known",
    "execution_error_unresolved",
    "failed_execution_count_log",
    "other_calls_since_execution_log",
    "writes_since_execution_log",
    "contract_pass",
    "contract_fail",
    "contract_known",
    "contract_current",
    "contract_invalidated",
    "writes_since_contract_log",
    "browser_contract_pass",
    "browser_contract_fail",
    "browser_contract_known",
    "browser_contract_current",
    "protected_export_command_ok",
    "export_invalidated",
    "candidate_active",
]


def facts(events, cutoff, alias):
    requests = {}
    count = failures = other = writes = 0
    last = execution_ok = contract = contract_write = browser = browser_write = export_write = None
    writes_at_execution = 0
    active = set()
    # Stable ordering preserves trace order when timestamps tie.
    for event in sorted(
        (e for e in events if e.get("monotonic_ns", cutoff + 1) <= cutoff),
        key=lambda e: e["monotonic_ns"],
    ):
        kind = event.get("type")
        if kind == "tool_requested":
            requests[event["call_id"]] = event
            if event.get("image_alias") == alias:
                count += 1
                active.add(event["call_id"])
        elif kind == "tool_exec_end":
            req = requests.get(event.get("call_id"))
            if req is None:
                continue
            candidate = req.get("image_alias") == alias
            metadata = event.get("execution_metadata", {})
            ok = bool(event.get("ok", False)) and not event.get("error_type")
            if metadata.get("returncode") is not None:
                ok = ok and metadata["returncode"] == 0
            tool = req.get("tool_name")
            if tool in ("write_file", "apply_patch") and ok:
                writes += 1  # Unknown dependency graph: conservative invalidation.
            output = event.get("output_summary", "")
            explicit = None
            if tool == "browser_navigate":
                if "DISPLAY_CONTRACT_FAILED" in output:
                    explicit = False
                elif "DISPLAY_CONTRACT_OK" in output:
                    explicit = True
                if explicit is not None:
                    browser, browser_write = explicit, writes
            if candidate:
                active.discard(event["call_id"])
                last = event["monotonic_ns"]
                execution_ok = ok
                failures += int(not ok)
                other = 0
                writes_at_execution = writes
                # Only explicit actual tool-output contract markers, never
                # strings quoted in documents or the Agent's own assertion.
                if explicit is not None:
                    contract, contract_write = explicit, writes
                if tool == "sql_query" and ok:
                    query = req.get("tool_args", {}).get("query", "").strip()
                    if query in ("\\i /workspace/checks/export.sql", "\\i checks/export.sql"):
                        export_write = writes
            elif last is not None:
                other += 1
    contract_valid = contract_write is not None and contract_write == writes
    browser_valid = browser_write is not None and browser_write == writes
    values = [
        math.log1p(max(0.0, (cutoff - last) / 1e9)) if last is not None else 0.0,
        float(last is not None),
        math.log1p(count),
        float(execution_ok is True),
        float(execution_ok is not None),
        float(execution_ok is False),
        math.log1p(failures),
        math.log1p(other),
        math.log1p(writes - writes_at_execution),
        float(contract is True),
        float(contract is False),
        float(contract is not None),
        float(contract is True and contract_valid),
        float(contract is not None and not contract_valid),
        math.log1p(writes - contract_write) if contract_write is not None else 0.0,
        float(browser is True),
        float(browser is False),
        float(browser is not None),
        float(browser is not None and browser_valid),
        float(export_write is not None),
        float(export_write is not None and export_write != writes),
        float(bool(active)),
    ]
    return dict(zip(NAMES, values))
