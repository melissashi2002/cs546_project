"""Regression checks for the published experiment cells, using archived decisions."""
import unittest

import run


class ReportTest(unittest.TestCase):
    def test_followups(self):
        result = run.orders()
        for b in run.BUDGETS:
            cells = result["summary"]["by_budget"][str(b)]["arms"]
            self.assertEqual([(cells[a]["correct_answers"], cells[a]["graded_answers"]) for a in run.ARMS],
                             [(0, 3), (1, 3), (2, 3), (2, 3)])
        self.assertEqual(len(result["checkpoints"]), 24)

    def test_parcel_conditions(self):
        for tag, expected in [("gpt", [(8,19), (6,20), (8,17)]), ("qwen", [(3,25), (2,26), (7,16)])]:
            arms = run.parcels(tag)["conditions"]
            for condition, target in zip(run.correction.CONDITIONS, expected):
                rows = arms[condition]["runs"]
                self.assertEqual(len(rows), 8)
                self.assertEqual((sum(r["success"] for r in rows), sum(len(r["actions"]) for r in rows)), target)

    def test_rankings(self):
        counts = [(sum(e["exit"] != 0 for e in r["events"]), len(r["events"]), r["verified_repairs"])
                  for r in run.read("rankings_events.json")]
        self.assertEqual(counts, [(0, 5, 0), (2, 8, 0), (17, 19, 0)])


if __name__ == "__main__":
    unittest.main()
