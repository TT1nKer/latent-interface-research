"""Synthetic checks of the registered scoring. No simulator output is involved."""
import unittest

import numpy as np

from analyze_pick_place_susceptibility import ARMS, PILOTS, TARGETS, score, settling_step


def start(seed, base=True, pilot_fail=False, target_fail=False, settle=5, final=0.01):
    arms = {name: {"success": True, "final_distance": 0.01, "settling_step": 5} for name in ARMS}
    arms["published"] = {"success": base, "final_distance": final if base else 0.3,
                         "settling_step": settle if base else None}
    arms["published_repeat"] = dict(arms["published"])
    arms[PILOTS[0]]["success"] = not pilot_fail
    arms[TARGETS[-1]]["success"] = not target_fail
    return {"seed": seed, "arms": arms, "goal_height": 0.1}


class RegisteredScoring(unittest.TestCase):
    def test_settling_step_counts_the_reset_and_rejects_final_failures(self):
        self.assertEqual(settling_step(np.array([0.2, 0.1, 0.04, 0.06, 0.03, 0.02])), 4)
        self.assertEqual(settling_step(np.array([0.01, 0.01])), 0)
        self.assertIsNone(settling_step(np.array([0.01, 0.05])))

    def test_equal_cost_comparator_ranks_the_whole_panel_while_pilots_screen_one_turn(self):
        rows = [start(s) for s in range(12)]                                 # three turns of four starts
        rows[0] = start(0, pilot_fail=True, target_fail=True)                # turn 0: one true flag
        rows[1] = start(1, pilot_fail=True)                                  # turn 0: one false flag
        rows[5] = start(5, target_fail=True, settle=40)                      # unflagged regression, latest to settle
        rows[9] = start(9, target_fail=True, settle=30)                      # unflagged regression, second latest
        rows[11] = start(11, base=False, pilot_fail=True, target_fail=True)  # baseline failure is never eligible
        result = score(rows, draws=200)
        first = result["equal_cost"]["rotation"][0]
        self.assertEqual((first["watch_list"], first["pilot_captured"], first["settling_captured_from_full_pool"]),
                         (2, 1, 2))
        self.assertEqual([r["watch_list"] for r in result["equal_cost"]["rotation"]], [2, 0, 0])
        self.assertEqual((result["baseline_successes"], result["target_positive_starts"]), (11, 3))
        self.assertAlmostEqual(result["equal_cost"]["additional_captured_per_1000_screened_baseline_successes"],
                               1000 * (1 - 2) / 11)
        self.assertEqual(result["seed_sets"]["settling"], [5, 9])
        self.assertEqual(result["outcome"], "insufficient_events")

    def test_ties_in_settling_break_by_final_distance_then_seed(self):
        rows = [start(s, settle=20) for s in range(6)]
        rows[0] = start(0, pilot_fail=True, settle=1)
        rows[4] = start(4, settle=20, final=0.04)
        result = score(rows, draws=50)
        self.assertEqual(result["seed_sets"]["settling"], [4])
        self.assertEqual(result["same_pool"]["settling_capture_range_across_cutoff_ties"], [0, 0])

    def test_outcome_labels_follow_the_registered_order(self):
        def panel(extra_late_regressions):
            rows = []
            for s in range(600):
                j = s % 200
                rows.append(start(s, pilot_fail=j < 30, target_fail=j < 20 or 40 <= j < 40 + extra_late_regressions,
                                  settle=45 if 40 <= j < 50 else 5))
            return score(rows, draws=400)
        strong = panel(0)       # 90 flags hold 60 of 60 regressions, latest-settling starts hold none
        self.assertEqual(strong["outcome"], "pays_for_itself")
        self.assertTrue(strong["equal_cost"]["passes"] and strong["same_pool"]["pilot_minus_settling_passes"])
        weak = panel(10)        # latest-settling starts all regress, so the free signal matches the pilots
        self.assertIn(weak["outcome"], ("no_advantage_over_settling", "informative_not_cost_effective"))
        self.assertFalse(weak["equal_cost"]["passes"])

    def test_destructive_updates_are_not_interpreted(self):
        rows = [start(s, pilot_fail=s % 2 == 0, target_fail=s % 3 != 0) for s in range(300)]
        self.assertEqual(score(rows, draws=50)["outcome"], "update_too_destructive")


if __name__ == "__main__":
    unittest.main()
