"""One session per task. Receive arrivals independently of the serial tool worker."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import CHECKPOINT, PG
from .context import history, rule_candidates
from .pool import Pool


@dataclass(frozen=True)
class Policy:
    prewarm: bool = False
    learned: bool = False
    idle_seconds: int = 5
    threshold: float = 0.20
    ttl: bool = False


POLICIES = {
    "demand_retain": Policy(),
    "rule_retain": Policy(prewarm=True),
    "demand_learned": Policy(learned=True),
    "rule_learned": Policy(prewarm=True, learned=True),
    "retain": Policy(),
    "ttl5": Policy(ttl=True),
    "ttl30": Policy(ttl=True, idle_seconds=30),
    "learned20": Policy(learned=True),
}


class Runtime:
    def __init__(self, backend, policy, *, checkpoint=CHECKPOINT, clock=time.monotonic_ns):
        self.policy = policy
        self.model = None
        if policy.learned:
            from .model import StatePredictor

            self.model = StatePredictor(checkpoint)
        self.pool = Pool(backend, clock=clock)
        self.events = []
        self.observations = []
        self.forecast = None
        self.manager = ThreadPoolExecutor(max_workers=1)
        self.stop = threading.Event()
        self.timer = threading.Thread(target=self._timer, daemon=True)
        if policy.ttl or self.model:
            self.timer.start()

    def _timer(self):
        while not self.stop.wait(0.25):
            self.tick()

    def arrive(self, call_id, tool, args, alias):
        """Invalidate forecasts at receipt, even if the request will queue."""
        with self.pool.lock:
            now = self.pool.clock()
            if alias:
                self.pool.pending[alias] += 1
                if alias == PG:
                    self.forecast = None
            event = {
                "type": "tool_requested",
                "call_id": call_id,
                "tool_name": tool,
                "tool_args": args,
                "image_alias": alias,
                "monotonic_ns": now,
            }
            self.events.append(event)
            return event

    def finish(self, request, ok, output):
        with self.pool.lock:
            alias = request["image_alias"]
            if alias:
                if self.pool.pending[alias] < 1:
                    raise ValueError("No pending request for " + alias)
                self.pool.pending[alias] -= 1
            self.events.append(
                {
                    "type": "tool_exec_end",
                    "call_id": request["call_id"],
                    "ok": ok,
                    "output_summary": output[:4000],
                    "monotonic_ns": self.pool.clock(),
                }
            )
            self.observations.append(
                {
                    "tool_name": request["tool_name"],
                    "args": request["tool_args"],
                    "ok": ok,
                    "output": output,
                }
            )

    def decide(self, task, step, frozen=None):
        """Capture a prefix before the next tool choice. Only the older experiment uses frozen inputs."""
        if not (self.policy.prewarm or self.model):
            return
        with self.pool.lock:
            cutoff = self.pool.clock()
            reserved = [k for k, s in self.pool.slots.items() if s.status in ("preparing", "ready")]
            slot = self.pool.slots.get(PG)
            handle = slot.handle if slot and slot.used and slot.status == "ready" else None
            observations = self.observations.copy()
            events = self.events.copy()
        return self.manager.submit(
            self._manage, task, step, cutoff, reserved, handle, observations, events, frozen
        )

    def _manage(self, task, step, cutoff, reserved, handle, observations, events, frozen):
        try:
            context = {
                "task": task,
                "step_idx": step,
                "reserved_images": reserved,
                "history": history(observations),
            }
            if self.model and handle is not None:
                if frozen is None:
                    prob = self.model.predict(
                        dict(context, candidate_environment=PG), events, cutoff
                    )
                elif str(step) in frozen:
                    prob = self.model.probability(frozen[str(step)])
                    cutoff = self.pool.clock()
                else:
                    return
                self.publish(handle, cutoff, prob, step)
            if self.policy.prewarm:
                for alias, _, score in rule_candidates(context):
                    if score >= 0.65 and self.pool.prewarm(alias):
                        break
        except Exception as exc:  # noqa: BLE001 -- preserve errors without stopping foreground calls
            self.pool.errors.append(f"management step {step}: {exc}")

    def publish(self, handle, cutoff, probability, step):
        with self.pool.lock:
            self.events.append(
                {"type": "prediction", "step": step, "p120": probability, "monotonic_ns": cutoff}
            )
            if not self.pool.pending[PG] and (not self.forecast or self.forecast[1] <= cutoff):
                self.forecast = handle, cutoff, probability
                self.tick()

    def tick(self):
        with self.pool.lock:
            now = self.pool.clock()
            slot = self.pool.slots.get(PG)
            if not slot or not slot.used:
                return
            if self.policy.ttl:
                handle, cutoff = slot.handle, now
            elif self.forecast:
                handle, cutoff, probability = self.forecast
                if (
                    now - cutoff >= 120_000_000_000
                    or slot.last_use > cutoff
                    or slot.handle != handle
                ):
                    self.forecast = None
                    return
                if probability > self.policy.threshold:
                    return
            else:
                return
            if self.pool.retire(PG, handle, cutoff, self.policy.idle_seconds * 1e9):
                self.forecast = None
                self.events.append({"type": "retirement", "monotonic_ns": now})

    def close(self):
        self.manager.shutdown()
        self.stop.set()
        if self.timer.is_alive():
            self.timer.join()
        self.pool.close()
