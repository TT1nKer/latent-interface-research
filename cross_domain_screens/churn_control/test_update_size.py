import numpy as np

from analyze_update_size import ROWS, difference, score


def panel(n=4000, seed=0):
    rng = np.random.RandomState(seed)
    ok = rng.uniform(size=n) < 0.97
    fragile = rng.uniform(size=n) < 0.1

    def arm(rate_fragile, rate_other=0.0):
        lose = np.where(fragile, rng.uniform(size=n) < rate_fragile, rng.uniform(size=n) < rate_other)
        return np.where(ok, ~lose, rng.uniform(size=n) < 0.5)

    arms = {"published": ok}
    for names in ROWS.values():
        for name in (*names["correct"], *names["noise"]):
            arms[name] = arm(0.2)
    for steps, names in ROWS.items():
        for name in names["shuffle"]:
            arms[name] = arm(0.2) if steps == 24 else arm(0.2, 0.2)
    return arms


def test_planted_effect_is_found_only_where_planted():
    result = score(panel(), draws=300)
    assert not result["sizes"]["24"]["readings"]["detects_planted_effect"]
    assert not result["sizes"]["24"]["readings"]["content_matters"]
    for steps in ("96", "384"):
        readings = result["sizes"][steps]["readings"]
        assert readings["detects_planted_effect"] and readings["content_matters"]
        assert not readings["correct_exceeds_floor"]
    assert not result["no_power_shown"]


def test_difference_counts_mean_losses():
    ok = np.array([True, True, True, False])
    a = [np.array([False, False, True, True]), np.array([False, True, True, True])]
    b = [np.array([True, True, True, False])]
    gap, interval = difference(ok, a, b, draws=200)
    assert gap == 1.5 and interval[0] <= gap <= interval[1]
