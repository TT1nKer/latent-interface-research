"""Check first completion, later reversal, and the component/whole distinction."""
import unittest
from analyze_meccano_completion_history import N_PARTS, assess
from analyze_meccano_repair_witness import repair_pairs


def state(*missing):
    return tuple(0 if i in missing else 1 for i in range(N_PARTS))


class CompletionTest(unittest.TestCase):
    def test_distinct_histories(self):
        cases = (
            ([state(0), state(1), state()], (True, True, True, True)),
            ([state(0), state(), state(1), state()], (True, False, True, True)),
            ([state(0), state(0, 1), state(0)], (False, False, True, True)),
            ([state(0), state()], (False, False, False, False)),
            ([state(0), state(1)], (True, True, False, False)),
        )
        keys = ("false_whole_declaration", "first_declaration_too_early", "missing_part_correct_again",
                "ordered_first_history_has_two_current_states")
        for trajectory, expected in cases:
            with self.subTest(trajectory=trajectory):
                result = assess(list(enumerate(trajectory)))
                self.assertEqual(tuple(result[k] for k in keys), expected)

    def test_repair_before_first_actual_completion(self):
        trajectory = [state(0), state(0, 1), state(0), state()]
        self.assertEqual(repair_pairs(list(enumerate(trajectory))),
                         [dict(component=1, missing_at=1, stable_at=2, complete_at=3)])
        self.assertFalse(repair_pairs(list(enumerate(trajectory[:-1]))))
        self.assertFalse(repair_pairs(list(enumerate([state(0), state(), state(1), state()]))))
