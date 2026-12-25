"""Local Docker execution and per-container cgroup v2 measurements."""

import os
import subprocess
import threading
import time
import uuid
from itertools import pairwise
from pathlib import Path

from . import PG

PSQL = ["psql", "-X", "-h", "/tmp", "-d", "postgres", "-v", "ON_ERROR_STOP=1", "-U"]
WARMUP = {
    "python-build": ["python", "-c", "import pytest"],
    "node-build": [
        "node",
        "-e",
        "require('/opt/toolcallspec-node/node_modules/typescript');require('/opt/toolcallspec-node/node_modules/esbuild')",
    ],
    "browser-playwright": ["python", "-c", "import playwright.sync_api"],
    PG: [
        "sh",
        "-ec",
        """
        mkdir /tmp/pg && chown postgres /tmp/pg
        su postgres -c 'initdb -D /tmp/pg -A trust >/tmp/init.log &&
          pg_ctl -D /tmp/pg -l /tmp/pg.log -o "-k /tmp" -w start'
        psql -X -h /tmp -U postgres -v ON_ERROR_STOP=1 -c '
          CREATE ROLE projection LOGIN;
          REVOKE CREATE,TEMP ON DATABASE postgres FROM PUBLIC;
          REVOKE CREATE ON SCHEMA public FROM PUBLIC;
          ALTER ROLE projection SET default_transaction_read_only=on;'
    """,
    ],
}
IMAGES = {a: "toolcallspec/" + a for a in WARMUP}
IMAGES[PG] = "postgres:16-alpine"


def docker(*args):
    result = subprocess.run(
        ["docker", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"docker {args[0]}: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def resolve_images(images):
    """Resolve tags once so every policy runs the same local image."""
    if not isinstance(images, dict) or set(images) != set(WARMUP):
        raise ValueError("Expected image aliases " + ", ".join(WARMUP))
    return {
        alias: docker("image", "inspect", "-f", "{{.Id}}", images[alias]).strip()
        for alias in WARMUP
    }


class Sampler:
    def __init__(self, name):
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.name = name
        self.thread.start()

    def _run(self):
        try:
            pid = int(docker("inspect", "-f", "{{.State.Pid}}", self.name))
            lines = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
            group = next(line[3:] for line in lines if line.startswith("0::"))
            root = Path("/sys/fs/cgroup") / group.lstrip("/")
            while True:
                cpu = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
                memory = int((root / "memory.current").read_text())
                self.samples.append((time.monotonic_ns(), int(cpu["usage_usec"]), memory))
                if self.stop.is_set():
                    return
                self.stop.wait(0.05)
        except (
            OSError,
            ValueError,
            KeyError,
            StopIteration,
            RuntimeError,
            subprocess.SubprocessError,
        ):
            self.samples.clear()

    def finish(self):
        self.stop.set()
        self.thread.join()
        if len(self.samples) < 2:
            return {"cpu_seconds": None, "memory_mib_seconds": None}
        area = sum((b[0] - a[0]) * (a[2] + b[2]) / 2 for a, b in pairwise(self.samples))
        return {
            "cpu_seconds": (self.samples[-1][1] - self.samples[0][1]) / 1e6,
            "memory_mib_seconds": area / 1e9 / 2**20,
        }


class DockerBackend:
    def __init__(self, workspace, images):
        self.workspace, self.images = workspace, images
        self.active = {}
        self.resources = {}
        self.timed_out = set()

    def _create(self, alias, name):
        docker(
            "create",
            "--pull=never",
            "--name",
            name,
            "--network",
            "none",
            "--memory",
            "1g",
            "--memory-swap",
            "1g",
            "-v",
            f"{self.workspace}:/workspace:ro",
            "-v",
            f"{self.workspace}/artifacts:/workspace/artifacts",
            "-w",
            "/workspace",
            self.images[alias],
            "sh",
            "-c",
            "while true; do sleep 3600; done",
        )

    def prepare(self, alias):
        if self.timed_out:
            raise RuntimeError("An earlier Docker creation timed out")
        name = "toolcallspec-" + uuid.uuid4().hex
        started = time.monotonic_ns()
        try:
            self._create(alias, name)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # The daemon may have created a container before losing the client.
            self.timed_out.add(name)
            raise
        self.active[name] = None
        self.resources[name] = {"alias": alias, "started_ns": started}
        try:
            docker("start", name)
            self.active[name] = Sampler(name)
            docker("exec", name, *WARMUP[alias])
        except BaseException:
            self.remove(name)
            raise
        return name

    def execute(self, name, command):
        return docker(
            "exec",
            "-u",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            name,
            *command,
        )

    def remove(self, name):
        if name not in self.active:
            return
        sampler = self.active[name]
        try:
            if sampler:
                self.resources[name].update(sampler.finish())
        finally:
            docker("rm", "-fv", name)
            del self.active[name]

    def close(self):
        # Also retry handles for which a failed warmup could not confirm removal.
        if self.timed_out:
            names = docker("ps", "-a", "--format", "{{.Names}}").splitlines()
            for name in self.timed_out.intersection(names):
                self.active[name] = None
        for name in list(self.active):
            self.remove(name)
