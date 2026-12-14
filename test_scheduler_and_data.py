import unittest
from pathlib import Path

from scheduler import aligned_disagreement, select_interval, update_next_call
from summarize import summarize


def chunk():
    return [[0.0] * 14 for _ in range(100)]


class SchedulerTest(unittest.TestCase):
    def test_aligns_same_execution_step_and_excludes_other_channels(self):
        expired, older, newer, future = chunk(), chunk(), chunk(), chunk()
        older[20][7:13] = [0.2] * 6
        newer[0][:7] = [1.0] * 7
        newer[0][13] = 1.0
        self.assertAlmostEqual(aligned_disagreement(
            [(100, expired), (180, older), (200, newer), (201, future)], 200), 0.2)

    def test_single_or_no_valid_prediction(self):
        self.assertEqual(aligned_disagreement([(200, chunk())], 200), 0.0)
        with self.assertRaises(ValueError):
            aligned_disagreement([(100, chunk())], 200)

    def test_intervals_include_boundary(self):
        self.assertEqual([select_interval(x) for x in (0.0, 0.10, 0.129, 0.13, 0.2)],
                         [10, 5, 5, 2, 2])

    def test_update_requires_new_post_handoff_chunk_and_caps_time(self):
        self.assertEqual(update_next_call([], 199, 200, True, 760), 200)
        self.assertEqual(update_next_call([], 201, 210, False, 760), 210)
        self.assertEqual(update_next_call([(200, chunk())], 200, 200, True, 760), 210)
        self.assertEqual(update_next_call([(757, chunk())], 757, 757, True, 760), 760)

    def test_reproduces_historical_totals(self):
        root = Path(__file__).resolve().parent
        observed = summarize(root / "benchmark_runs.csv")
        expected = {"Fixed-1": (3, 5, 2467, "237.033"),
                    "Fixed-2": (2, 5, 1272, "151.513"),
                    "Fixed-5": (4, 5, 465, "54.899"),
                    "Fixed-10": (1, 5, 269, "31.269"),
                    "DGAR": (4, 5, 544, "65.897")}
        self.assertEqual({m: (*r[:3], f"{r[3]:.3f}") for m, r in observed.items()}, expected)
