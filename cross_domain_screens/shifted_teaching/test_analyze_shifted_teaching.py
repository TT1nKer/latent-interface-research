import numpy as np

from analyze_shifted_teaching import KINDS, score


def panels(teach, n=600, seed=0):
    rng = np.random.RandomState(seed)
    out = {}
    for panel, fail_rate in (("shifted", 0.3), ("training_range", 0.03)):
        ok = rng.uniform(size=n) > fail_rate
        arms = {"published": ok}
        for steps in (24, 96, 384):
            for kind in KINDS:
                for i in range(1, 5):
                    rate = 0.5 if (teach and kind == "correct" and panel == "shifted") else 0.1
                    arms[f"{kind}_{steps}_{i}"] = np.where(ok, rng.uniform(size=n) > 0.02, rng.uniform(size=n) < rate)
        out[panel] = arms
    return out


def test_teaching_is_found_when_planted():
    result = score(panels(True), draws=200)
    assert result["label"] == "positive_control_established"
    assert all(v["readings"]["teaches_beyond_floor"] for v in result["sizes"].values())


def test_no_teaching_when_correct_is_like_noise():
    result = score(panels(False), draws=200)
    assert result["label"] == "no_teaching_found"
    assert not any(v["readings"]["teaches_beyond_floor"] for v in result["sizes"].values())
