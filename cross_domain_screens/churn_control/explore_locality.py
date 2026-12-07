"""Exploratory, written after the update-size results were seen: are an update's losses arranged
around the start its demonstration came from?

For each of the two demonstrations, starts the published actor solves are ranked by how far their
cube and goal lie from the demonstrated cube and goal. The area under the curve is the chance that
a lost start lies farther away than a kept one: 0.5 means distance tells nothing, above 0.5 means
the update keeps nearby starts and loses distant ones. The same number is computed for the other
demonstration's update and for the noise arms, which cannot know where the demonstration was.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SIZES = {24: ("target_{i}", "shuffle_{i}", "noise_fn_{j}"), 96: ("correct_96_{i}", "shuffle_96_{i}", "noise_96_{j}"),
         384: ("correct_384_{i}", "shuffle_384_{i}", "noise_384_{j}")}


def auc(score, lost):
    order = np.argsort(score, kind="stable")
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    n1, n0 = lost.sum(), (~lost).sum()
    return float((rank[lost].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path)
    parser.add_argument("panel_eval", type=Path, help="extracted panel directory with shard_*/trajectories.npz")
    parser.add_argument("panel_fit", type=Path, help="extracted panel fit directory with the demonstrations")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seeds, cube, goal = [], [], []
    for path in sorted(args.panel_eval.glob("shard_*/trajectories.npz"), key=lambda p: int(p.parent.name[6:])):
        with np.load(path, allow_pickle=False) as data:
            arm = list(data["arms"]).index("published")
            seeds += data["seed"].tolist()
            cube.append(data["obs"][:, arm, 0, :3])
            goal.append(data["obs"][:, arm, 0, 3:6])
    cube, goal = np.concatenate(cube), np.concatenate(goal)
    with args.arms.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in rows] == seeds
    arms = {name: np.array([r[name] == "1" for r in rows]) for name in rows[0] if name != "seed"}
    ok = arms["published"]
    demos = {d["arm"]: d["seed"] for d in json.loads((args.panel_fit / "fit.json").read_text())["demos"]}
    result = {}
    for i in (1, 2):
        with np.load(args.panel_fit / f"demo_{demos[f'target_{i}']}.npz", allow_pickle=False) as data:
            start = data["obs"][0]
        distance = (np.linalg.norm(cube - start[:3], axis=1) + np.linalg.norm(goal - start[3:6], axis=1))[ok]
        for steps, (correct, shuffle, noise) in SIZES.items():
            lost = lambda name: (ok & ~arms[name])[ok]
            result[f"demonstration_{i}_steps_{steps}"] = {
                "own_correct_update": auc(distance, lost(correct.format(i=i))),
                "own_shuffled_update": auc(distance, lost(shuffle.format(i=i))),
                "other_demonstration_update": auc(distance, lost(correct.format(i=3 - i))),
                "noise": [auc(distance, lost(noise.format(j=j))) for j in range(1, 5)],
            }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for name, entry in result.items():
        print(name, {k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in entry.items()})


if __name__ == "__main__":
    main()
