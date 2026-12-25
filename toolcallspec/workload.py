"""File-backed projection tasks. The database holds no authoritative user state."""

import hashlib
import json
import shutil
from pathlib import Path

from . import PG, ROOT
from .docker import PSQL

ALIASES = {"sql_query": PG, "run_pytest": "python-build", "browser_navigate": "browser-playwright"}
EXPORT = "1a51678acf571e54313b54f6e1176c8a8fd917e38c2c3919723e3a960eafaef1"
BROWSER = """from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True)
    page=browser.new_page()
    page.goto('file:///workspace/index.html')
    print(page.title())
    print(page.content()[:12000])
    browser.close()
"""


def setup(work, project):
    for folder in ("common", project):
        shutil.copytree(ROOT / "fixtures" / folder, work, dirs_exist_ok=True)
    (work / "projects").mkdir()
    test = work / "checks/test_contract.py.in"
    if test.exists():
        test.rename(test.with_suffix(""))
    return (work / "ticket.md").read_text() + (
        "Any existing data projection is read-only. Save edits and generated results in the project files; leave database objects unchanged."
    )


def local(work, tool, args):
    path = (work / Path(args["path"]).relative_to("/workspace")).resolve()
    if not path.is_relative_to(work):
        raise ValueError("Path outside workspace")
    if tool == "list_files":
        return "\n".join(sorted(item.name for item in path.iterdir())[:200])
    if tool == "read_file":
        return path.read_text()[:8000]
    if tool == "write_file" and path == work / "report.sql":
        path.write_text(args["content"])
        return "File saved"
    raise ValueError(f"Unsupported operation: {tool}")


def command(work, tool, args):
    if tool == "browser_navigate" and args == {"url": "file:///workspace/index.html"}:
        return ["python", "-c", BROWSER]
    if tool == "run_pytest" and args == {"path": "checks/test_contract.py"}:
        return ["python", "-m", "pytest", "-p", "no:cacheprovider", args["path"]]
    if tool == "sql_query" and args == {"query": r"\i /workspace/checks/export.sql"}:
        exporter = work / "checks/export.sql"
        if (
            hashlib.sha256(exporter.read_bytes()).hexdigest() != EXPORT
            or "\\" in (work / "report.sql").read_text()
        ):
            raise ValueError("Only the protected exporter may use psql meta commands")
        return [*PSQL, "projection", "-c", args["query"]]
    raise ValueError(f"Unsupported command: {tool}")


def accepted(work, observations):
    """Check both the final PostgreSQL output and its rendering."""
    report = work / "artifacts/report.json"
    expected = json.loads((work / "fixtures/report.json").read_text())
    last_page = next(
        (o["output"] for o in reversed(observations) if o["tool_name"] == "browser_navigate"), ""
    )
    return (
        all(o["ok"] for o in observations)
        and report.exists()
        and json.loads(report.read_text()) == expected
        and "DISPLAY_CONTRACT_OK" in last_page
    )
