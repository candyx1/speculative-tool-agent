"""Small offline checks of the same runtime used by Docker replay."""

import subprocess
import threading
import unittest
from contextlib import closing
from unittest.mock import Mock, call, patch

from toolcallspec import PG
from toolcallspec.docker import DockerBackend
from toolcallspec.pool import Pool
from toolcallspec.runtime import POLICIES, Runtime

SECOND = 1_000_000_000


class LifecycleTests(unittest.TestCase):
    @patch("toolcallspec.docker.docker")
    def test_timeout_cleanup_only_removes_owned_names(self, docker):
        backend = DockerBackend("/tmp", {PG: "test-image"})
        docker.side_effect = subprocess.TimeoutExpired("docker", 120)
        with self.assertRaises(subprocess.TimeoutExpired):
            backend.prepare(PG)
        (name,) = backend.timed_out
        docker.side_effect = [f"another-container\n{name}\n", ""]
        backend.close()
        self.assertEqual(docker.call_args, call("rm", "-fv", name))
        self.assertFalse(backend.active)

    def test_demand_does_not_wait_for_speculation(self):
        started, release = threading.Event(), threading.Event()

        def prepare(alias):
            if not started.is_set():
                started.set()
                if not release.wait(2):
                    raise TimeoutError()
                return "warm"
            return "fallback"

        backend = Mock(prepare=prepare)
        with closing(Pool(backend)) as pool:
            self.assertTrue(pool.prewarm(PG))
            self.assertTrue(started.wait(1))
            try:
                with pool.lease(PG) as handle:
                    self.assertEqual(handle, "fallback")
            finally:
                release.set()
        self.assertEqual(backend.remove.call_count, 2)
        self.assertFalse(pool.errors)

    def test_idle_threshold_pending_lease_and_rebuild(self):
        now = 0
        backend = Mock()
        backend.prepare.side_effect = ["first", "second"]
        with closing(Runtime(backend, POLICIES["rule_learned"], clock=lambda: now)) as runtime:
            pool = runtime.pool
            with pool.lease(PG) as handle:
                now = 6 * SECOND
                self.assertFalse(pool.retire(PG, handle, now, 0))
            runtime.publish(handle, now, 0.20, 1)
            now += 4 * SECOND
            runtime.tick()
            self.assertEqual(pool.slots[PG].status, "ready")
            request = runtime.arrive(1, "sql_query", {}, PG)
            self.assertIsNone(runtime.forecast)
            now += 2 * SECOND
            runtime.publish(handle, now, 0.10, 2)
            self.assertEqual(pool.slots[PG].status, "ready")
            with pool.lease(PG):
                pass
            runtime.finish(request, True, "ok")
            runtime.publish(handle, now, 0.20, 3)
            now += 5 * SECOND
            runtime.tick()
            pool.workers.shutdown()
            self.assertEqual(pool.slots[PG].status, "dormant")
            self.assertFalse(pool.prewarm(PG))
            with pool.lease(PG) as rebuilt:
                self.assertEqual(rebuilt, "second")
            now += 6 * SECOND
            runtime.publish(handle, now, 0.1, 4)
            self.assertEqual(pool.slots[PG].status, "ready")
        self.assertEqual(backend.remove.call_count, 2)

    def test_context_rules_skip_pending_and_used(self):
        backend = Mock()
        with closing(Runtime(backend, POLICIES["rule_retain"])) as rt:
            request = rt.arrive(1, "sql_query", {}, PG)
            rt.decide("postgres postgres node", 1).result()
            self.assertEqual(list(rt.pool.slots), ["node-build"])
            with rt.pool.lease(PG):
                pass
            rt.finish(request, True, "ok")
            rt.decide("postgres", 2).result()
            self.assertEqual(len(rt.pool.slots), 2)
            self.assertFalse(rt.pool.errors)

    def test_expired_forecast_and_later_use(self):
        now = 0
        with closing(Runtime(Mock(), POLICIES["demand_learned"], clock=lambda: now)) as rt:
            with rt.pool.lease(PG) as handle:
                pass
            rt.publish(handle, now, 0.1, 1)
            now = 120 * SECOND
            rt.tick()
            self.assertIsNone(rt.forecast)
            with rt.pool.lease(PG):
                pass
            now += 10 * SECOND
            rt.publish(handle, 119 * SECOND, 0.1, 2)
            self.assertIsNone(rt.forecast)
            self.assertEqual(rt.pool.slots[PG].status, "ready")
