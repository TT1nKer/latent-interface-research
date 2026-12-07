"""Score the anchored teaching run registered in anchored_teaching_20261208.json."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_shifted_teaching import DRAWS, MINIMUM, SEED, interval, read, score

SIZES = (384, 1536)


def pooled(arms, steps, draws):
    ok = arms["published"]
    out = {}
    for name in (f"pooled_{steps}", f"pooledshuffle_{steps}"):
        a = arms[name]
        out[name] = {"fixes": int((~ok & a).sum()), "losses": int((ok & ~a).sum())}
        out[name]["net"], out[name]["net_95"] = interval(a.astype(float) - ok, draws, SEED)
    out["pooled_minus_pooledshuffle_net"], out["pooled_minus_pooledshuffle_net_95"] = interval(
        arms[f"pooled_{steps}"].astype(float) - arms[f"pooledshuffle_{steps}"], draws, SEED)
    return out


def full(panels, draws=DRAWS):
    result = score(panels, draws=draws, sizes=SIZES)
    for steps in SIZES:
        entry = result["sizes"][str(steps)]
        r = entry["readings"]
        r["teaches_without_cost"] = (r["teaches_beyond_floor"] and r["net_gain_shifted"] and not r["net_cost_unshifted"])
        for panel in ("shifted", "training_range"):
            entry[panel]["pooled"] = pooled(panels[panel], steps, draws)
    failures = int((~panels["shifted"]["published"]).sum())
    rows = result["sizes"].values()
    if failures < MINIMUM:
        result["label"] = "insufficient_events"
    elif any(v["readings"]["teaches_without_cost"] for v in rows):
        result["label"] = "anchored_update_teaches"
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
    result = full(panels)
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
        s, t = entry["shifted"], entry["training_range"]
        print(steps, "fixes", s["fixes"], "losses", s["losses"], "Dn", s["D_noise_95"], "Ds", s["D_shuffle_95"],
              "net", s["net"], s["net_95"], "net in range", t["net"], t["net_95"], entry["readings"])
        print("   pooled", s["pooled"], "in range", t["pooled"])


if __name__ == "__main__":
    main()
