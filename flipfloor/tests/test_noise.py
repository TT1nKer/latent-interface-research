import unittest

import torch

from flipfloor import function_size, matched_noise


def setup():
    torch.manual_seed(0)
    module = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.ReLU(), torch.nn.Linear(32, 3), torch.nn.Tanh())
    inputs = torch.randn(500, 6)
    return module, (lambda m: m(inputs))


class Noise(unittest.TestCase):
    def test_matches_the_function_size_of_an_update_and_leaves_the_module_alone(self):
        module, forward = setup()
        before = {k: v.clone() for k, v in module.state_dict().items()}
        updated = {k: v + 0.01 * torch.sign(v) for k, v in before.items()}
        wanted = function_size(module, forward, updated)
        state, info = matched_noise(module, forward, like=updated, seed=3)
        self.assertAlmostEqual(function_size(module, forward, state) / wanted, 1.0, delta=0.01)
        self.assertAlmostEqual(info["function_size"] / wanted, 1.0, delta=0.01)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in module.state_dict().items()))
        self.assertFalse(all(torch.equal(state[k], updated[k]) for k in state))

    def test_seeds_differ_and_repeat(self):
        module, forward = setup()
        a, _ = matched_noise(module, forward, target_size=0.05, seed=1)
        b, _ = matched_noise(module, forward, target_size=0.05, seed=1)
        c, _ = matched_noise(module, forward, target_size=0.05, seed=2)
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertFalse(all(torch.equal(a[k], c[k]) for k in a))

    def test_untouched_layers_stay_untouched(self):
        module, forward = setup()
        updated = {k: v.clone() for k, v in module.state_dict().items()}
        updated["2.weight"] += 0.05
        state, _ = matched_noise(module, forward, like=updated, seed=0)
        self.assertTrue(torch.equal(state["0.weight"], module.state_dict()["0.weight"]))
        self.assertFalse(torch.equal(state["2.weight"], module.state_dict()["2.weight"]))

    def test_needs_something_to_match(self):
        module, forward = setup()
        with self.assertRaises(ValueError):
            matched_noise(module, forward)


if __name__ == "__main__":
    unittest.main()
