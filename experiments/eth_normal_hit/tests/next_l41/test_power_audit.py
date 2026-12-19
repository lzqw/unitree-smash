from pathlib import Path
import importlib.util
import unittest
import numpy as np

def local_module(name):
    p = Path(__file__).parents[2] / "next_l41" / (name + ".py")
    if not p.is_absolute() or any(x.is_symlink() for x in [*reversed(p.parents), p]):
        raise RuntimeError("unsafe test path")
    spec = importlib.util.spec_from_file_location(name, p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

p = local_module("power_audit")


class PowerTests(unittest.TestCase):
    def test_axis_and_recovery(self):
        t = np.array([4.8, 4.8, 0., 0., 0., 0.])
        _, _, y = p.currents(t, [-3., 1., 0., 0., 0., 0.])
        self.assertAlmostEqual(y["signed"], (2. - 9.6)/24.)
        self.assertAlmostEqual(y["absolute"], 7.6/24.)
        self.assertAlmostEqual(y["conservative"], 6.8/24.)

    def test_reject_bad_shape_and_inf(self):
        for a in ([0.] * 5, [np.inf] * 6, [np.nan] * 6):
            with self.assertRaises(ValueError):
                p.currents(a, [0.] * 6)

    def test_resets_and_threshold(self):
        y = np.array([8.5, 9., 11., 15., 2.])
        s = p.windows(y, [0, 0, 0, 1, 1])
        self.assertEqual(s["longest_gt8p5_ms"], 20)
        self.assertEqual(s["window_mean_peak_a"], {"1": None, "10": 15., "30": 9.5, "100": None})
        self.assertEqual(p.stats(y)["gt8p5_ms"], 30)

    def test_rolling_means(self):
        v = p.windows(np.arange(11), np.zeros(11))["window_mean_peak_a"]
        self.assertEqual((v["30"], v["100"]), (9., 5.5))

    def test_pre_hit_no_leak(self):
        hit = np.array([0, 0, 0, 0, 1, 0, 1], bool)
        ids = np.array([0, 0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(p.pre_hit(hit, ids), [0, 1, 1, 1, 0, 1, 0])

    def test_seed_disjoint_and_ties(self):
        d = {"episode_id": np.array([[0] * 32, [1] * 32])}
        m = np.ones((2, 32))
        m[1, 31] = 10
        rows = list(p.panel(d, m))
        self.assertEqual(rows, list(p.panel(d, m)))
        self.assertEqual(len({x["env"] for x in rows}), 16)
        self.assertEqual([x["env"] for x in rows[:8]], [31, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual([x["episode"] for x in rows], [1] + [0] * 15)


if __name__ == "__main__":
    unittest.main()
