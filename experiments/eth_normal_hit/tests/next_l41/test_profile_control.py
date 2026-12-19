"""T20 accounting and integrity tests. No search calls or simulator fixtures."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).absolute().parents[2] / "next_l41"))
import profile_control as p


class TestProfile(unittest.TestCase):
    def test_nested_exclusive_accounting(self):
        m = p.Meter(iter([1, 3, 7, 12]).__next__)
        inner = m.wrap("normal_solve", lambda: 19)
        self.assertEqual(m.wrap("geometry", inner)(), 19)
        groups = m.finish(17)
        self.assertEqual(m.ns, {"geometry": 7, "normal_solve": 4, "dispatch_other": 6})
        self.assertAlmostEqual(sum(groups.values()), 17e-6)

    def test_real_child_visits(self):
        child = NS(edges={2: NS(visits=2), 4: NS(visits=3)})
        root = NS(edges={1: NS(opp_children=[child, None], visits=12),
                         2: NS(opp_children=None, visits=16)})
        self.assertFalse(p.depth_evidence(root, 2)["selected"])
        evidence = p.depth_evidence(root, 1)
        self.assertEqual(evidence["child_visits"], 5)
        self.assertTrue(evidence["selected"])
        self.assertFalse(evidence["selected_both"])

    def test_finite_stats(self):
        self.assertEqual(p.stats([2., 4., 9.])["p50"], 4.)
        with self.assertRaises(RuntimeError):
            p.stats([float("nan")])

    def test_receipts_and_manifest(self):
        self.assertEqual(len(p.preflight()["receipt_sha256"]), 2)


if __name__ == "__main__":
    unittest.main()
