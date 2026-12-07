"""Synthetic checks of the registered control scoring. No simulator output is involved."""
import unittest

import numpy as np

from analyze_churn_control import CONTROLS, DEMOS, FAMILIES, pooled_lift, score


def panel(n, fragile, demo_p, noise_p, noise_on_fragile, seed=0):
    """`fragile` starts fail with the given probabilities, everything else always succeeds."""
    rng = np.random.RandomState(seed)
    rows = []
    for s in range(n):
        base = s % 25 != 0
        weak = s % 10 < fragile
        success = {"published": base}
        for name in DEMOS:
            success[name] = not (weak and rng.random_sample() < demo_p) if base else rng.random_sample() < 0.8
        for name in CONTROLS:
            if noise_on_fragile:
                success[name] = not (weak and rng.random_sample() < noise_p) if base else rng.random_sample() < 0.8
            else:
                success[name] = rng.random_sample() >= noise_p * fragile / 10 if base else rng.random_sample() < 0.8
        rows.append({"seed": s, "success": success, "settling_step": 30 if weak else 5, "final_distance": 0.01})
    return rows


class ControlScoring(unittest.TestCase):
    def test_pooled_lift_is_one_for_unrelated_sets_and_large_for_shared_ones(self):
        joint = np.array([[10., 1.], [1., 10.]])
        self.assertAlmostEqual(pooled_lift(joint, np.array([10., 10.]), 100, [(0, 1)]), 1.0)
        joint[0, 1] = joint[1, 0] = 10
        self.assertAlmostEqual(pooled_lift(joint, np.array([10., 10.]), 100, [(0, 1)]), 10.0)

    def test_noise_on_the_same_fragile_starts_is_generic(self):
        result = score(panel(3000, 2, 0.3, 0.3, True), draws=300)
        self.assertEqual(result["label"], "generic_fragility")
        self.assertGreater(result["location"]["R"], 0.8)
        self.assertAlmostEqual(result["magnitude"]["rho_loss"], 1.0, delta=0.2)

    def test_noise_on_unrelated_starts_is_demonstration_specific(self):
        result = score(panel(3000, 2, 0.3, 0.3, False), draws=300)
        self.assertEqual(result["label"], "demonstration_specific")
        self.assertLess(result["location"]["R_95"][1], 0.5)

    def test_noise_that_breaks_almost_nothing_is_inert(self):
        result = score(panel(3000, 2, 0.3, 0.02, True), draws=100)
        self.assertEqual(result["label"], "noise_inert")

    def test_counts_cover_every_arm_and_family(self):
        result = score(panel(500, 2, 0.3, 0.3, True), draws=20)
        self.assertEqual(set(result["arms"]), set(DEMOS) | set(CONTROLS))
        self.assertEqual(sum(len(v) for v in FAMILIES.values()), len(CONTROLS))
        self.assertEqual(result["eligible"] + result["baseline_failures"], 500)


if __name__ == "__main__":
    unittest.main()
