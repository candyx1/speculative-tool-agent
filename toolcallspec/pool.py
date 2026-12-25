"""Session-local pool. A dormant slot reserves capacity for the next rebuild."""

import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class Slot:
    status: str = "preparing"
    handle: object = None
    leases: int = 0
    last_use: int = 0
    used: bool = False


class Pool:
    """Backend.prepare returns a unique handle. Backend.remove must be idempotent."""

    def __init__(self, backend, capacity=2, clock=time.monotonic_ns):
        self.backend, self.capacity, self.clock = backend, capacity, clock
        self.lock = threading.RLock()
        self.workers = ThreadPoolExecutor(max_workers=capacity)
        self.slots = {}
        self.pending = Counter()
        self.used = set()
        self.speculative = []
        self.consumed = set()
        self.errors = []
        self.orphans = []
        self.closed = False

    def _reserve(self, alias):
        slot = self.slots.get(alias)
        if slot is None and len(self.slots) < self.capacity:
            slot = self.slots[alias] = Slot()
        elif slot and slot.status == "dormant":
            slot.status = "preparing"
        else:
            return None
        return slot

    def prewarm(self, alias):
        with self.lock:
            if self.closed or alias in self.used or self.pending[alias] or alias in self.slots:
                return False
            slot = self._reserve(alias)
            if not slot:
                return False
            self.workers.submit(self._prepare, alias, slot, True)
            return True

    def _prepare(self, alias, slot, speculative=False):
        try:
            handle = self.backend.prepare(alias)
        except Exception as exc:
            with self.lock:
                if slot:
                    if alias in self.used:
                        slot.status = "dormant"
                    else:
                        del self.slots[alias]
                if speculative:
                    self.errors.append(f"prewarm {alias}: {exc}")
                    return
            raise
        with self.lock:
            if speculative:
                self.speculative.append(handle)
            if slot:
                slot.status, slot.handle, slot.used = "ready", handle, False
                slot.last_use = self.clock()
                slot.leases = 0 if speculative else 1
        return handle

    @contextmanager
    def lease(self, alias):
        """Do not wait on speculative preparation or deletion. Adopt a fallback if possible."""
        with self.lock:
            if self.closed:
                raise RuntimeError("Pool closed")
            slot = self.slots.get(alias)
            if slot and slot.status == "ready":
                slot.leases += 1
                handle = slot.handle
            else:
                slot = self._reserve(alias)
                handle = None
        if handle is None:
            handle = self._prepare(alias, slot)
        with self.lock:
            self.used.add(alias)
            self.consumed.add(handle)
            if slot:
                slot.used = True
        try:
            yield handle
        finally:
            with self.lock:
                if not slot:
                    old = self.slots.get(alias)
                    if old and old.status == "dormant":
                        slot = self.slots[alias] = Slot("ready", handle, leases=1, used=True)
                if slot:
                    slot.leases -= 1
                    slot.last_use = self.clock()
            if not slot:
                try:
                    self.backend.remove(handle)
                except Exception:
                    with self.lock:
                        self.orphans.append(handle)
                    raise

    def retire(self, alias, handle, cutoff, idle_ns):
        with self.lock:
            slot = self.slots.get(alias)
            now = self.clock()
            if (
                self.closed
                or not slot
                or slot.status != "ready"
                or not slot.used
                or slot.handle != handle
                or slot.leases
                or self.pending[alias]
                or not slot.last_use <= cutoff <= now
                or now - slot.last_use < idle_ns
            ):
                return False
            slot.status = "retiring"
            self.workers.submit(self._remove, slot)
            return True

    def _remove(self, slot):
        try:
            self.backend.remove(slot.handle)
        except Exception as exc:  # noqa: BLE001 -- retry backend cleanup on close
            with self.lock:
                self.errors.append(f"retire: {exc}")
            return  # Still owned. Retry on close.
        with self.lock:
            slot.status, slot.handle, slot.used = "dormant", None, False

    def close(self):
        """Call after the last foreground operation."""
        with self.lock:
            if any(s.leases for s in self.slots.values()):
                raise RuntimeError("Cannot close with an active lease")
            self.closed = True
        self.workers.shutdown()
        handles = [s.handle for s in self.slots.values() if s.handle is not None]
        failures = []
        for handle in handles + self.orphans:
            try:
                self.backend.remove(handle)
            except Exception as exc:  # noqa: BLE001 -- attempt every outstanding handle
                failures.append(str(exc))
        if failures:
            raise RuntimeError(f"Cleanup incomplete: {failures}")
