import unittest
from fractions import Fraction

from analyze_independent_door_teacher import check_family_certificate, likelihood, posterior
from native_door_queries import DoorView, NativeEvaluator, ORIENTATIONS


class TeachingSemantics(unittest.TestCase):
    def test_reanchoring_matches_actual_native_terminal_outcomes(self):
        evaluator = NativeEvaluator()
        self.addCleanup(evaluator.env.close)
        seed = 387  # Outside the study and held-out seed ranges.
        for turn in ORIENTATIONS:
            view = evaluator.view(seed, turn)
            for goal, acceptable in view.targets.items():
                for door in view.colors:
                    self.assertEqual(evaluator.run(seed, turn, goal, door), door in acceptable)
        self.assertGreater(check_family_certificate(evaluator.view(seed), evaluator.view(seed, "back")), 0)

    def test_ties_soft_likelihood_and_empty_posterior_fallback(self):
        a, b, c = (0, 1), (1, 0), (2, 0)
        view = DoorView({a: "red", b: "blue", c: "green"},
                        {a: (0,), b: (0,), c: (0, 0, 0)},
                        {"front": frozenset((a, b, c)), "red": frozenset((a,))})
        self.assertEqual(likelihood(view, "front", b, "hard_ties"), Fraction(1, 2))
        self.assertEqual(likelihood(view, "front", b, "hard_coordinate"), 0)
        self.assertEqual(likelihood(view, "front", c, "uniform_valid"), Fraction(1, 3))
        self.assertEqual(likelihood(view, "front", c, "soft"), Fraction(1, 9))
        self.assertEqual(posterior(view.targets, [(view, c)], "hard_ties"), {})
        self.assertEqual(posterior(view.targets, [(view, c)], "hard_fallback"), {"front": 1})


if __name__ == "__main__":
    unittest.main()
