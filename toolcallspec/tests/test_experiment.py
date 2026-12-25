import tempfile
import unittest
from pathlib import Path

from toolcallspec import PG
from toolcallspec.model import StatePredictor
from toolcallspec.replay import SCHEDULES
from toolcallspec.results import archived, summarize
from toolcallspec.state import facts
from toolcallspec.train import development, targets
from toolcallspec.workload import ALIASES, command, local, setup


class ExperimentTests(unittest.TestCase):
    def test_model_and_censoring(self):
        train, calibration = development()
        self.assertEqual((len(train), len(calibration)), (91, 49))
        self.assertAlmostEqual(StatePredictor().probability(calibration[0]), 0.89496973, places=6)
        row = {"target": {"seconds": 7, "event": "censored"}}
        self.assertEqual(targets([row], [0, 5, 10]).tolist(), [[0, -1]])

    def test_causal_cutoff(self):
        events = [
            {"type": "tool_requested", "call_id": 1, "image_alias": PG, "monotonic_ns": 1},
            {"type": "tool_exec_end", "call_id": 1, "ok": True, "monotonic_ns": 3},
        ]
        self.assertEqual(facts(events, 2, PG), facts(events[:1], 2, PG))
        self.assertEqual(facts(events, 3, PG)["last_execution_ok"], 1)

    def test_all_schedules_use_supported_tools(self):
        self.assertEqual(len(SCHEDULES), 7)
        for source in SCHEDULES.values():
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp).resolve()
                setup(work, source["project"])
                for item in source["schedule"]:
                    if "tool" not in item:
                        continue
                    tool, args = item["tool"], item["args"]
                    if tool in ALIASES:
                        command(work, tool, args)
                    else:
                        local(work, tool, args)
                (work / "report.sql").write_text(r"\q")
                with self.assertRaises(ValueError):
                    command(work, "sql_query", {"query": r"\i /workspace/checks/export.sql"})

    def test_archived_aggregation(self):
        for name, count in (("retention", 56), ("fusion", 28)):
            rows = archived(name)
            self.assertEqual(len(rows), count)
            self.assertEqual({r["reference_id"] for r in rows}, set(SCHEDULES))
            self.assertTrue(all(r["success"] for r in rows))
        fusion = archived("fusion")
        self.assertAlmostEqual(
            summarize(fusion)["rule_learned"]["memory_mib_seconds"], 9168.251, places=3
        )
        self.assertAlmostEqual(
            summarize(fusion, True)["rule_learned"]["memory_mib_seconds"], 9121.554, places=3
        )
