import unittest
import numpy as np

from analyze_paired_panda import comparison, replay_contrast, wilson
from analyze_panda_susceptibility import ARMS, score, top_k_multiplicities


class PairedMeasurements(unittest.TestCase):
    def test_gross_losses_and_replay_preserve_the_pairing(self):
        outcomes=[(1,0,1),(1,1,0),(1,0,0),(1,1,1),(0,1,0),(0,0,1)]
        rows=[{"seed":k,"arms":{n:{"success":bool(x)} for n,x in zip(("warm","added_0","replay"),values)}}
              for k,values in enumerate(outcomes)]
        result=comparison(rows,"warm","added_0","success")
        self.assertEqual((result["old_success"],result["lost"],result["gained"],result["new_success"]),(4,2,1,3))
        self.assertEqual(result["conditional_loss"],.5)
        self.assertEqual(result["lost_seeds"],[0,2])
        contrast=replay_contrast(rows,"added_0","success")
        self.assertEqual([contrast[k] for k in ("only_new_failed","only_replay_failed","both_failed","neither_failed")],
                         [1,1,1,1])

    def test_zero_observed_losses_have_a_nonzero_upper_bound(self):
        self.assertIsNone(wilson(0,0))
        lower,upper=wilson(0,100)
        self.assertAlmostEqual(lower,0)
        self.assertGreater(upper,.03)
        self.assertLess(upper,.04)

    def test_resampled_distance_ranking_when_one_start_occurs_multiple_times(self):
        counts = np.array([0, 3, 1, 2])
        expanded = np.repeat(np.arange(len(counts)), counts)
        for k in range(len(expanded) + 1):
            np.testing.assert_array_equal(top_k_multiplicities(counts, k),
                                          np.bincount(expanded[:k], minlength=len(counts)))

    def test_target_forks_do_not_choose_the_screening_budget(self):
        rows = []
        for seed in range(6):
            arm = {name: {"success": True, "final_distance": 0.01} for name in ARMS}
            arm["published"]["success"] = seed != 5
            arm["pilot_1"]["success"] = seed not in (2, 3, 5)
            arm["target_4"]["success"] = seed not in (0, 2, 3, 5)
            rows.append({"seed": seed, "arms": arm})
        result = score(rows)
        self.assertEqual(result["seed_sets"], {"pilot": [2,3], "distance": [0,1], "target": [0,2,3]})
        self.assertEqual(result["additional_captured"], 1)
        self.assertEqual(result["baseline_successes"], 5)
        self.assertFalse(result["advance"])


if __name__=="__main__":
    unittest.main()
