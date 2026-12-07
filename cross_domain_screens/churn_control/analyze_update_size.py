"""Score the update-size sweep registered in update_size_20261207.json."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flipfloor import flip_report  # noqa: E402

DRAWS, SEED = 10000, 20261209
# The fields of flipfloor 0.1.0, the version named in the registration. Later versions add fields.
FIELDS = ("starts", "baseline_solved", "baseline_failed", "update_losses", "update_fixes", "floor_losses",
          "floor_fixes", "loss_ratio", "loss_ratio_95", "fix_ratio", "fix_ratio_95", "excess_losses",
          "excess_losses_95", "net_change_update", "net_change_floor", "lift_update_floor", "lift_floor_floor",
          "lift_update_update", "location_ratio", "location_ratio_95", "losses_on_starts_no_floor_arm_breaks",
          "fragile_starts", "verdict", "notes")
ROWS = {
    24: {"correct": ("target_1", "target_2"), "shuffle": ("shuffle_1", "shuffle_2"),
         "noise": tuple(f"noise_fn_{j}" for j in range(1, 5))},
    **{s: {"correct": (f"correct_{s}_1", f"correct_{s}_2"), "shuffle": (f"shuffle_{s}_1", f"shuffle_{s}_2"),
           "noise": tuple(f"noise_{s}_{j}" for j in range(1, 5))} for s in (96, 384)},
}


def table(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {name: np.array([row[name] == "1" for row in rows]) for name in rows[0] if name != "seed"}


def difference(ok, first, second, draws=DRAWS, seed=SEED):
    """Mean losses of the first group minus the second, with a start-level bootstrap."""
    lost = lambda arms: np.stack([ok & ~arm for arm in arms], axis=1).mean(axis=1)
    per_start = lost(first) - lost(second)
    rng = np.random.RandomState(seed)
    n = len(ok)
    samples = [per_start[rng.randint(n, size=n)].sum() for _ in range(draws)]
    return float(per_start.sum()), [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def score(arms, sizes=None, draws=DRAWS, rows=None):
    ok = arms["published"]
    out = {"starts": int(len(ok)), "baseline_solved": int(ok.sum()), "sizes": {}}
    for steps, names in (rows or ROWS).items():
        floor = np.stack([arms[n] for n in names["noise"]], axis=1)
        entry = {}
        for kind in ("correct", "shuffle"):
            report = flip_report(ok, np.stack([arms[n] for n in names[kind]], axis=1), floor, draws=draws, seed=SEED)
            entry[kind] = {name: getattr(report, name) for name in FIELDS}
            entry[kind]["more_losses_than_floor"] = report.excess_losses_95[0] > 0
            high = report.location_ratio_95[1]
            entry[kind]["losses_elsewhere"] = bool(high == high and high < 0.5)
        gap, interval = difference(ok, [arms[n] for n in names["shuffle"]], [arms[n] for n in names["correct"]], draws)
        entry["shuffle_minus_correct_losses"] = gap
        entry["shuffle_minus_correct_losses_95"] = interval
        entry["readings"] = {
            "detects_planted_effect": entry["shuffle"]["more_losses_than_floor"] or entry["shuffle"]["losses_elsewhere"],
            "content_matters": interval[0] > 0,
            "correct_exceeds_floor": entry["correct"]["more_losses_than_floor"] or entry["correct"]["losses_elsewhere"],
        }
        if sizes:
            entry["function_size"] = {n: sizes[n] for group in names.values() for n in group if n in sizes}
        out["sizes"][str(steps)] = entry
    out["no_power_shown"] = not any(entry["readings"]["detects_planted_effect"]
                                    for steps, entry in out["sizes"].items() if steps != "24")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path, help="CSV with one 0/1 column per arm, including the earlier arms")
    parser.add_argument("--fit", type=Path, nargs="*", default=[], help="fit.json receipts with function sizes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sizes = {}
    for path in args.fit:
        receipt = json.loads(path.read_text())
        for group in ("arms", "demonstration", "control"):
            for name, record in receipt.get(group, {}).items():
                if isinstance(record, dict) and "function_size" in record:
                    sizes[name] = record["function_size"]
    result = score(table(args.arms), sizes)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")
    for steps, entry in result["sizes"].items():
        c, s = entry["correct"], entry["shuffle"]
        print(steps, "correct", c["update_losses"], "shuffle", s["update_losses"], "noise", c["floor_losses"],
              entry["readings"], "gap", entry["shuffle_minus_correct_losses"], entry["shuffle_minus_correct_losses_95"])


if __name__ == "__main__":
    main()
