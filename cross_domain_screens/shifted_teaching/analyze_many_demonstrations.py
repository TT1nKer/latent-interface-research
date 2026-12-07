"""Score the many-demonstration run registered in many_demonstrations_20261208.json."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_shifted_teaching import DRAWS, MINIMUM, SEED, flip_report, interval, read

SETS = ("16", "64")


def names(label):
    return {"correct": [f"correct_{label}_A", f"correct_{label}_B"], "shuffle": [f"shuffle_{label}_A", f"shuffle_{label}_B"],
            "noise": [f"noise_{label}_{j}" for j in range(1, 5)]}


def panel(arms, label, draws):
    ok = arms["published"]
    group = {k: [arms[n] for n in v] for k, v in names(label).items()}
    fix = {k: np.mean([~ok & a for a in v], axis=0) for k, v in group.items()}
    net = {k: np.mean([a.astype(float) - ok for a in v], axis=0) for k, v in group.items()}
    out = {"published_failures": int((~ok).sum()),
           "fixes": {k: [int((~ok & a).sum()) for a in v] for k, v in group.items()},
           "losses": {k: [int((ok & ~a).sum()) for a in v] for k, v in group.items()}}
    for key, values in (("D_noise", fix["correct"] - fix["noise"]), ("D_shuffle", fix["correct"] - fix["shuffle"]),
                        ("net", net["correct"]), ("net_minus_noise", net["correct"] - net["noise"]),
                        ("net_minus_shuffle", net["correct"] - net["shuffle"])):
        out[key], out[key + "_95"] = interval(values, draws, SEED)
    floor = np.stack(group["noise"], axis=1)
    report = flip_report(ok, np.stack(group["correct"], axis=1), floor, draws=draws, seed=SEED)
    out["flipfloor_correct"] = {"verdict": report.verdict, "excess_losses_95": report.excess_losses_95,
                                "location_ratio": report.location_ratio, "location_ratio_95": report.location_ratio_95,
                                "fix_ratio": report.fix_ratio, "fix_ratio_95": report.fix_ratio_95}
    return out


def score(panels, draws=DRAWS):
    result = {"sets": {}}
    for label in SETS:
        shifted, plain = panel(panels["shifted"], label, draws), panel(panels["training_range"], label, draws)
        r = {"teaches_beyond_floor": shifted["D_noise_95"][0] > 0 and shifted["D_shuffle_95"][0] > 0,
             "net_gain_shifted": shifted["net_95"][0] > 0,
             "net_cost_unshifted": plain["net_95"][1] < 0}
        r["teaches_without_cost"] = r["teaches_beyond_floor"] and r["net_gain_shifted"] and not r["net_cost_unshifted"]
        result["sets"][label] = {"shifted": shifted, "training_range": plain, "readings": r}
    rows = result["sets"].values()
    if int((~panels["shifted"]["published"]).sum()) < MINIMUM:
        result["label"] = "insufficient_events"
    elif any(v["readings"]["teaches_without_cost"] for v in rows):
        result["label"] = "many_demonstrations_teach"
    elif any(v["readings"]["teaches_beyond_floor"] for v in rows):
        result["label"] = "teaches_with_cost"
    else:
        result["label"] = "no_teaching_found"
    return result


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
        cols = list(panels["shifted"])
        with args.arms_csv.open("w") as f:
            f.write(",".join(["seed"] + [f"{p}:{n}" for p in panels for n in cols]) + "\n")
            for i, seed in enumerate(seeds):
                f.write(",".join([str(seed)] + [str(int(panels[p][n][i])) for p in panels for n in cols]) + "\n")
    print(result["label"])
    for label, entry in result["sets"].items():
        s, t = entry["shifted"], entry["training_range"]
        print(label, "fixes", s["fixes"], "losses", s["losses"], "Dn", s["D_noise"], s["D_noise_95"], "Ds", s["D_shuffle"],
              s["D_shuffle_95"], "net", s["net"], s["net_95"], "in range", t["net"], t["net_95"], entry["readings"])


if __name__ == "__main__":
    main()
