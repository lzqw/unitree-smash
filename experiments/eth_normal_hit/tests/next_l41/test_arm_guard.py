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

g = local_module("arm_guard")
zero = np.zeros(6)
one = np.ones(6)
eff = np.array(g.EFFORT)


def cmd(des, q=zero, w=zero, lo=-one, hi=one, names=g.JOINTS, **kwargs):
    return g.command(des, q, w, lo, hi, joint_names=names, **kwargs)


def oracle(t, v):
    return sum((x / c)**2 + max(x*y, 0.) for x, y, c in zip(t, v, g.KM)) / 24.


class GuardTests(unittest.TestCase):
    def test_unconstrained_identity(self):
        q = np.linspace(-.3, .3, 6)
        r = cmd(q+.02, q, one*.1)
        np.testing.assert_array_equal(r["q_send"], q+.02)
        self.assertFalse(r["power_limited"])
        self.assertEqual(r["alpha"], 1.)

    def test_effort_saturation_under_budget(self):
        v = np.array([50., 0., 0., 0., 0., 0.])
        r = g.project(v, zero)
        self.assertTrue(r["mechanical_limited"])
        self.assertFalse(r["power_limited"])
        self.assertEqual(r["tau"][0], 30.)
        self.assertEqual(v[0], 50.)

    def test_full_speed_reduction_and_inverse(self):
        w = np.array(g.SPEED)
        r = cmd(one, zero, w)
        self.assertTrue(r["power_limited"])
        self.assertLess(r["alpha"], 1.)
        t = np.clip(80.*r["q_send"] - 4.*w, -eff, eff)
        np.testing.assert_allclose(t, r["tau_planned"], atol=1e-12)
        self.assertLessEqual(oracle(t, w), 8.)
        self.assertGreater(oracle(t, w), 7.9998)
        self.assertLess(oracle(t, w), oracle(r["tau_requested"], w))

    def test_regeneration_not_credited(self):
        w = np.array(g.SPEED)
        w[0] *= -1.
        r = g.project(eff, w)
        self.assertTrue(r["power_limited"])
        self.assertAlmostEqual(oracle(r["tau"], w), 8., places=10)
        neg = g.project(one, -one)
        self.assertGreater(neg["conservative_a"], 0.)
        with self.assertRaises(g.Infeasible):
            g.project(eff, -one*10.)

    def test_infeasible(self):
        with self.assertRaises(g.Infeasible):
            g.project(eff, one*3., lower=eff, upper=eff)
        with self.assertRaises(g.Infeasible):
            g.project(zero, zero, lower=one, upper=zero)
        with self.assertRaises(g.Infeasible):
            cmd(one, previous=one*3., max_delta_rad=one*.01)
        with self.assertRaises(g.Infeasible):
            cmd(one, w=3.*one, previous=one*.95, max_delta_rad=one*.001)

    def test_rate_and_synthetic_skill_transition(self):
        prev = zero.copy()
        for target in [one]*10 + [-one]*10:
            r = cmd(target, previous=prev, max_delta_rad=one*.006)
            self.assertTrue((r["q_send"] <= prev+.006).all())
            self.assertTrue((r["q_send"] >= prev-.006).all())
            self.assertLessEqual(r["planned_a"], 8.)
            prev = r["q_send"]
        self.assertLess(abs(prev).max(), 1e-14)

    def test_active_interval_anchor_and_oracle(self):
        rng = np.random.default_rng(6501)
        req = rng.uniform(-45., 45., (256, 6))
        vel = rng.uniform(-3.9, 3.9, req.shape)
        low = np.broadcast_to(-eff, req.shape).copy()
        high = np.broadcast_to(eff, req.shape).copy()
        low[:, 0], high[:, 2] = 4., -3.
        res = g.project(req, vel, lower=low, upper=high)
        self.assertGreater(int(res["power_limited"].sum()), 0)
        for k, w in enumerate(vel):
            anchor = np.clip(zero, low[k], high[k])
            end = np.clip(req[k], low[k], high[k])
            l, h = 0., 1.
            for _ in range(48):
                a = (l+h)/2
                if oracle(anchor+a*(end-anchor), w) <= 8.:
                    l = a
                else:
                    h = a
            self.assertAlmostEqual(l, res["alpha"][k], places=10)
            self.assertTrue((res["tau"][k] >= low[k]).all())
            self.assertTrue((res["tau"][k] <= high[k]).all())

    def test_velocity_is_not_clipped(self):
        w = np.array(g.SPEED) * 1.12
        r = g.project(eff, w)
        self.assertTrue(r["velocity_excess"].all())
        self.assertAlmostEqual(oracle(r["tau"], w), 8.)
        self.assertGreater(oracle(eff, w), oracle(eff, g.SPEED))

    def test_independent_rows(self):
        t = np.array([zero, one, -one, .1 * one])
        w = np.array([one, 3.*one, 3.*one, -one])
        out = cmd(t, t*0., w)
        for i in range(len(t)):
            np.testing.assert_array_equal(out["q_send"][i], cmd(t[i], zero, w[i])["q_send"])

    def test_fail_closed(self):
        for bad in [np.array([np.nan]*6), np.array([np.inf]*6), np.ones(5)]:
            with self.assertRaises(ValueError):
                g.project(bad, one)
        with self.assertRaises(ValueError):
            cmd(one, names=g.JOINTS[::-1])
        with self.assertRaises(ValueError):
            cmd(one, previous=one)
        with self.assertRaises(ValueError):
            g.project(one, one, budget_a=8.5)


if __name__ == "__main__":
    unittest.main()
