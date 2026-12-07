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


def test_anchored_labels():
    from analyze_anchored_teaching import SIZES, full
    data = panels(True)
    for panel, arms in data.items():
        for steps in SIZES:
            for kind in KINDS:
                for i in range(1, 5):
                    arms[f"{kind}_{steps}_{i}"] = arms[f"{kind}_384_{i}"]
            arms[f"pooled_{steps}"] = arms["correct_384_1"]
            arms[f"pooledshuffle_{steps}"] = arms["shuffle_384_1"]
    assert full(data, draws=200)["label"] == "teaches_with_cost"     # synthetic arms lose 2% in range
    plain = data["training_range"]
    for name in plain:
        plain[name] = plain["published"].copy()                       # an update that changes nothing in range
    result = full(data, draws=200)
    assert result["label"] == "anchored_update_teaches"
    assert result["sizes"]["1536"]["shifted"]["pooled"]["pooled_1536"]["fixes"] > 0


def test_many_demonstration_labels():
    from analyze_many_demonstrations import SETS, names, score
    rng = np.random.RandomState(3)
    n = 800
    data = {}
    for panel, fail in (("shifted", 0.3), ("training_range", 0.03)):
        ok = rng.uniform(size=n) > fail
        arms = {"published": ok}
        for label in SETS:
            for kind, group in names(label).items():
                for name in group:
                    teach = kind == "correct" and panel == "shifted"
                    arms[name] = ok.copy() if panel == "training_range" else np.where(
                        ok, True, rng.uniform(size=n) < (0.6 if teach else 0.1))
        data[panel] = arms
    assert score(data, draws=200)["label"] == "many_demonstrations_teach"
