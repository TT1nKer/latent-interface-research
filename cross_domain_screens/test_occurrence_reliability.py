"""Guard the answer-blind routing, anchor cost, and fractional evaluation contracts."""
from fractions import Fraction
from itertools import product
from random import Random
import unittest

from analyze_assembly101_forced_alignment import distance_table, predict_pair
from analyze_assembly101_part_context import credit_and_chance, noun_vectors
from occurrence_reliability_matchers import (
    anchor_costs, choose, doubled_midranks, fractional_credit, landmark_weight, mask_actions, positions, predict,
)
from analyze_occurrence_reliability import draw_difference


class AlignmentTest(unittest.TestCase):
    def test_anchor_cells_against_full_edit_tables(self):
        rng = Random(47)
        for _ in range(20):
            x, y = [[rng.randrange(4) for _ in range(rng.randrange(1, 16))] for side in (0, 1)]
            forward, backward = distance_table(x, y), distance_table(x[::-1], y[::-1])
            cells = set(product(range(len(x)), range(len(y))))
            expected = {(i, j): forward[i][j] + backward[len(x)-1-i][len(y)-1-j] for i, j in cells}
            self.assertEqual(anchor_costs(x, y, cells), expected)
        self.assertEqual(anchor_costs([], [], set()), {})

    def test_predictions_equal_original_methods_in_both_directions(self):
        rng = Random(19)
        vocab = [("turn", "screw"), ("pick", "screw"), ("hold", "plate"), ("fix", "lever")]
        for _ in range(8):
            seqs = [[rng.choice(vocab) for i in range(18)] for side in (0, 1)]
            pred = predict(seqs)
            for side in (0, 1):
                x, y = seqs[side], seqs[1-side]
                reference = predict_pair(x, y, pred[side])
                vx, vy = noun_vectors(x), noun_vectors(y)
                for i, (winners, selected, _, _) in pred[side].items():
                    self.assertEqual(tuple(reference[i]["forced_edit"]), winners["edit"])
                    self.assertTrue(selected)
                    for gold in reference[i]["uniform"]:
                        expected, _ = credit_and_chance(vx[i], vy, y, x[i], gold)
                        self.assertEqual(fractional_credit(winners["parts"], gold), expected)

    def test_hidden_verbs_and_excluded_noun_cannot_pick_the_policy(self):
        first = [("turn", "ring"), ("pick", "cup"), ("push", "ring")]
        second = [("push", "ring"), ("pick", "cup"), ("turn", "ring")]
        self.assertEqual(mask_actions(first, "ring"), mask_actions(second, "ring"))
        tables = {"ring": {"rank_sum": 0, "edit_first": 0, "parts_first": 1}}
        self.assertEqual(choose(tables, "ring"), (("rank_sum",), 0))
        self.assertEqual(choose(tables, "cup"), (("parts_first",), 1))
        tables["bolt"] = {"rank_sum": 0, "edit_first": 1, "parts_first": 0}
        self.assertEqual(choose(tables, "cup"), (("edit_first", "parts_first"), 2))
        self.assertEqual(choose(tables, "ring"), (("edit_first",), 1))

    def test_direction_weights_ties_and_resampled_best(self):
        self.assertEqual(doubled_midranks([1, 0, 1, 8]), [3, 0, 3, 6])
        self.assertEqual(landmark_weight(positions("abc"), positions("cba")), 0)
        self.assertEqual(landmark_weight(positions("abc"), positions("abc")), 1)
        self.assertEqual(landmark_weight(positions("aa"), positions("aa")), Fraction(1, 2))
        self.assertEqual(fractional_credit((1, 2, 3), 2), Fraction(1, 3))
        class Redraw:
            def __init__(self, picks):
                self.picks = iter(picks)
            def randrange(self, n):
                return next(self.picks)
        groups = [(-0.1, 0.4), (0.3, -0.2)]
        self.assertAlmostEqual(draw_difference(groups, Redraw([0, 0])), -0.1)
        self.assertAlmostEqual(draw_difference(groups, Redraw([1, 1])), -0.2)
        self.assertAlmostEqual(draw_difference(groups, Redraw([0, 1])), 0.1)


if __name__ == "__main__":
    unittest.main()
