"""Score the shifted-start teaching run registered in shifted_teaching_20261207.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flipfloor import flip_report  # noqa: E402

DRAWS, SEED, MINIMUM = 10000, 20261210, 50
SIZES = (24, 96, 384)
KINDS = ("correct", "shuffle", "noise")


def read(directory):
    rows = []
    for path in sorted(directory.glob("shard_*/per_seed.jsonl"), key=lambda p: int(p.parent.name[6:])):
        rows += [json.loads(line) for line in path.read_text().splitlines()]
    seeds = [r["seed"] for r in rows]
    assert seeds == sorted(seeds) and len(set(seeds)) == len(seeds)
    panels = {}
    for panel in ("shifted", "training_range"):
        names = [n for n in rows[0][panel] if n != "published_repeat"]
        panels[panel] = {n: np.array([r[panel][n]["success"] for r in rows]) for n in names}
    return seeds, panels


def interval(values, draws, seed):
    """Sum over starts of per-start contributions, with a start-level bootstrap."""
    rng = np.random.RandomState(seed)
    n = len(values)
    samples = [values[rng.randint(n, size=n)].sum() for _ in range(draws)]
    return float(values.sum()), [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def panel_scores(arms, steps, draws):
    ok = arms["published"]
    group = {k: [arms[f"{k}_{steps}_{i}"] for i in range(1, 5)] for k in KINDS}
    fix = {k: np.mean([~ok & a for a in v], axis=0) for k, v in group.items()}
    net = np.mean([a.astype(float) - ok for a in group["correct"]], axis=0)
    d_noise, d_noise_95 = interval(fix["correct"] - fix["noise"], draws, SEED)
    d_shuffle, d_shuffle_95 = interval(fix["correct"] - fix["shuffle"], draws, SEED)
    net_value, net_95 = interval(net, draws, SEED)
    floor = np.stack(group["noise"], axis=1)
    reports = {k: flip_report(ok, np.stack(group[k], axis=1), floor, draws=draws, seed=SEED) for k in ("correct", "shuffle")}
    noise_best = max(int((~ok & a).sum()) for a in group["noise"])
    return {
        "published_failures": int((~ok).sum()), "published_successes": int(ok.sum()),
        "fixes": {k: [int((~ok & a).sum()) for a in v] for k, v in group.items()},
        "losses": {k: [int((ok & ~a).sum()) for a in v] for k, v in group.items()},
        "D_noise": d_noise, "D_noise_95": d_noise_95, "D_shuffle": d_shuffle, "D_shuffle_95": d_shuffle_95,
        "net": net_value, "net_95": net_95,
        "correct_arms_above_best_noise_arm": [int((~ok & a).sum()) > noise_best for a in group["correct"]],
        "flipfloor": {k: {"verdict": r.verdict, "fix_ratio": r.fix_ratio, "fix_ratio_95": r.fix_ratio_95,
                          "excess_losses": r.excess_losses, "excess_losses_95": r.excess_losses_95,
                          "location_ratio": r.location_ratio, "location_ratio_95": r.location_ratio_95,
                          "cautions": r.cautions} for k, r in reports.items()},
    }


def score(panels, draws=DRAWS, sizes=SIZES):
    out = {"sizes": {}}
    for steps in sizes:
        shifted = panel_scores(panels["shifted"], steps, draws)
        plain = panel_scores(panels["training_range"], steps, draws)
        readings = {
            "teaches_beyond_floor": shifted["D_noise_95"][0] > 0 and shifted["D_shuffle_95"][0] > 0,
            "fixes_without_content": shifted["D_noise_95"][0] > 0 and not shifted["D_shuffle_95"][0] > 0,
            "net_gain_shifted": shifted["net_95"][0] > 0,
            "net_cost_unshifted": plain["net_95"][1] < 0,
        }
        out["sizes"][str(steps)] = {"shifted": shifted, "training_range": plain, "readings": readings}
    failures = int((~panels["shifted"]["published"]).sum())
    if failures < MINIMUM:
        out["label"] = "insufficient_events"
    elif any(v["readings"]["teaches_beyond_floor"] for v in out["sizes"].values()):
        out["label"] = "positive_control_established"
    else:
        out["label"] = "no_teaching_found"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms-csv", type=Path)
    args = parser.parse_args()
    seeds, panels = read(args.eval)
    result = score(panels)
    result["starts"] = len(seeds)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.arms_csv:
        names = list(panels["shifted"])
        with args.arms_csv.open("w") as f:
            f.write(",".join(["seed"] + [f"{p}:{n}" for p in panels for n in names]) + "\n")
            for i, seed in enumerate(seeds):
                f.write(",".join([str(seed)] + [str(int(panels[p][n][i])) for p in panels for n in names]) + "\n")
    print(result["label"])
    for steps, entry in result["sizes"].items():
        s = entry["shifted"]
        print(steps, "fixes", s["fixes"], "D_noise", s["D_noise"], s["D_noise_95"], "D_shuffle", s["D_shuffle"],
              s["D_shuffle_95"], "net", s["net"], s["net_95"], entry["readings"])


if __name__ == "__main__":
    main()
