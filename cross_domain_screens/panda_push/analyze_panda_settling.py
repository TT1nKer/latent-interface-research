"""Exploratory test of an unchanged-policy settling-time ranking at the registered budget."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(directory, main):
    k = main["pilot"]["flagged"]
    vulnerable = set(main["seed_sets"]["target"])
    ranked = []
    for shard in range(8):
        with np.load(directory / f"shard_{shard}" / "trajectories.npz", allow_pickle=False) as data:
            original = data["arms"].tolist().index("published")
            observations = data["obs"][:, original]
            distances = np.linalg.norm(observations[:, :, :3] - observations[:, :, 3:6], axis=2)
            for seed, distance in zip(data["seed"], distances):
                if distance[-1] >= 0.05:
                    continue
                outside = np.flatnonzero(distance >= 0.05)
                # Includes time zero. The final state is in the goal for every eligible episode.
                settled = int(outside[-1] + 1) if len(outside) else 0
                ranked.append((int(seed), settled))
    ranked.sort(key=lambda point: (-point[1], point[0]))
    assert len(ranked) == main["baseline_successes"] and 0 < k <= len(ranked)
    threshold = ranked[k-1][1]
    selection = {seed for seed, _ in ranked[:k]}
    ahead = {seed for seed, step in ranked if step > threshold}
    tied = {seed for seed, step in ranked if step == threshold}
    slots = k - len(ahead)
    guaranteed = len(ahead & vulnerable)
    return {
        "status": "Exploratory, selected after reviewing the registered 1024-start result.",
        "metric": "First step (including reset) after which the original actor's cube stays within 5 cm through step 50. Rank latest first, ties by increasing seed.",
        "selected_count": k, "selected_seeds": sorted(selection),
        "captured": len(selection & vulnerable), "total_target_losses": len(vulnerable),
        "precision": len(selection & vulnerable) / k, "recall": len(selection & vulnerable) / len(vulnerable),
        "captured_in_common_with_pilot": len(selection & vulnerable & set(main["seed_sets"]["pilot"])),
        "cutoff_settling_step": threshold, "tied_at_cutoff": len(tied), "slots_at_cutoff": slots,
        "capture_range_across_cutoff_tie_orders": [
            guaranteed + max(0, slots - len(tied - vulnerable)),
            guaranteed + min(slots, len(tied & vulnerable)),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval", type=Path)
    parser.add_argument("main_results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.eval, json.loads(args.main_results.read_text()))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
