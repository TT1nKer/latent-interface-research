import unittest

import numpy as np

from flipfloor import flip_report, pooled_lift


def panel(n=4000, update="floor", seed=0):
    """A fifth of the starts are fragile and fail with probability 0.3 under any perturbation."""
    rng = np.random.RandomState(seed)
    fragile = np.arange(n) % 5 == 0
    baseline = ~(fragile & (rng.random_sample(n) < 0.3))
    floor = np.stack([~(fragile & (rng.random_sample(n) < 0.3)) for _ in range(4)], axis=1)
    if update == "floor":
        updated = ~(fragile & (rng.random_sample(n) < 0.3))
    elif update == "elsewhere":
        updated = ~(~fragile & (rng.random_sample(n) < 0.075))
    else:  # the same fragile starts plus a block of otherwise stable ones
        updated = ~(fragile & (rng.random_sample(n) < 0.3)) & ~(np.arange(n) % 5 == 1)
    return baseline, updated, floor


class Report(unittest.TestCase):
    def test_lift_is_one_for_unrelated_sets(self):
        joint = np.array([[10., 1.], [1., 10.]])
        self.assertAlmostEqual(pooled_lift(joint, np.array([10., 10.]), 100, [(0, 1)]), 1.0)

    def test_an_update_that_is_just_another_perturbation(self):
        report = flip_report(*panel(update="floor"), draws=400)
        self.assertTrue(report.verdict.startswith("indistinguishable"))
        self.assertAlmostEqual(report.loss_ratio, 1.0, delta=0.25)
        self.assertGreater(report.update_fixes[0], 100)   # fixes that are not improvements

    def test_an_update_that_breaks_other_starts(self):
        report = flip_report(*panel(update="elsewhere"), draws=400)
        self.assertIn("different starts", report.verdict)
        self.assertLess(report.location_ratio, 0.5)
        self.assertGreater(report.losses_on_starts_no_floor_arm_breaks[0], 100)

    def test_an_update_that_breaks_more(self):
        report = flip_report(*panel(update="more"), draws=400)
        self.assertGreater(report.excess_losses_95[0], 0)
        self.assertNotIn("indistinguishable", report.verdict)

    def test_several_updates_and_input_checks(self):
        baseline, updated, floor = panel()
        report = flip_report(baseline, np.stack([updated, floor[:, 0]], axis=1), floor[:, 1:], draws=100)
        self.assertEqual(len(report.update_losses), 2)
        self.assertEqual(report.lift_update_update, report.lift_update_update)  # defined with two updates
        with self.assertRaises(ValueError):
            flip_report(baseline, updated, floor[:, :1])
        self.assertIn("verdict", str(report))

    def test_agreement_is_one_for_an_identical_arm_and_low_for_a_reshuffle(self):
        baseline, _, floor = panel()
        report = flip_report(baseline, baseline, floor, draws=50)
        self.assertEqual(report.agreement_update, [1.0])
        # A fifth of the starts fail with probability 0.3 in each arm: kappa = 1 - 0.2 * 0.3 * 0.7 / (0.06 * 0.94).
        self.assertTrue(all(abs(k - 0.255) < 0.06 for k in report.agreement_floor))

    def test_uneven_floor_arms_are_flagged(self):
        baseline, updated, floor = panel(update="more")
        rng = np.random.RandomState(1)
        floor[:, 0] &= rng.random_sample(len(baseline)) > 0.5                  # one direction far more damaging
        report = flip_report(baseline, updated, floor, draws=50)
        self.assertTrue(any("floor arms lose between" in c for c in report.cautions))
        self.assertEqual(report.update_against_floor_range, ["within"])
        self.assertIn("caution", str(report))


if __name__ == "__main__":
    unittest.main()
