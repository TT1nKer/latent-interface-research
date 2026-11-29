"""Independently score the sealed PandaPush start-selection experiment from native trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_paired_panda import comparison, file_sha, trace_sha


PILOTS = ["pilot_1", "pilot_2"]
TARGETS = [f"target_{i}" for i in range(1, 5)]
ARMS = ["published", *PILOTS, *TARGETS, "published_repeat"]


def verify_shard(directory, shard, fit_sha, protocol_sha):
    part = directory / f"shard_{shard}"
    report = json.loads((part / "report.json").read_text())
    assert report["completed"] and report["fit_sha256"] == fit_sha and report["protocol_sha256"] == protocol_sha
    assert (report["arms"], report["shard"], report["n_starts"]) == (ARMS, shard, 128)
    row_path, array_path = part / "per_seed.jsonl", part / "trajectories.npz"
    assert file_sha(row_path) == report["per_seed_sha256"] and file_sha(array_path) == report["trajectories_sha256"]
    rows = [json.loads(s) for s in row_path.read_text().splitlines()]
    with np.load(array_path, allow_pickle=False) as data:
        obs, actions, rewards, success = (data[k] for k in ("obs", "action", "reward", "success"))
        assert data["arms"].tolist() == ARMS
        assert obs.shape == (128, 8, 51, 25) and actions.shape == (128, 8, 50, 3)
        assert rewards.shape == success.shape == (128, 8, 50)
        assert np.isfinite(obs).all() and np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1
        assert np.all(obs[:, :, 0] == obs[:, :1, 0]) and np.all(obs[:, :, :, 3:6] == obs[:, :, :1, 3:6])
        assert np.all(obs[:, :, :, -1] == (1 - np.arange(51) / 50).astype(np.float32))
        distance = np.linalg.norm(obs[:, :, :, :3] - obs[:, :, :, 3:6], axis=-1)
        assert np.array_equal(success, distance[:, :, 1:] < 0.05)
        assert np.array_equal(rewards, -(distance[:, :, 1:] > 0.05).astype(float))
        for values in (obs, actions, rewards, success):
            assert values[:, 0].tobytes() == values[:, -1].tobytes()
        expected = list(range(757000 + 128 * shard, 757128 + 128 * shard))
        assert [r["seed"] for r in rows] == data["seed"].tolist() == expected
        initial = data["initial"]
        for i, row in enumerate(rows):
            assert (row["initial_sha256"] == trace_sha(initial[i]) and list(row["arms"]) == ARMS)
            for j, name in enumerate(ARMS):
                arm = row["arms"][name]
                assert arm["initial_sha256"] == row["initial_sha256"]
                assert arm["trajectory_sha256"] == trace_sha(obs[i,j], actions[i,j], rewards[i,j], success[i,j])
                assert arm["success"] == bool(success[i,j,-1]) and arm["ever"] == bool(success[i,j].any())
                assert abs(arm["final_distance"] - distance[i,j,-1]) < 1e-12
    return rows


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def evaluate_flags(flag, target):
    flagged = int(np.sum(flag))
    positives = int(np.sum(target))
    captured = int(np.sum(flag & target))
    return {"flagged": flagged, "captured": captured, "false_positives": flagged - captured,
            "missed": positives - captured, "precision": ratio(captured, flagged),
            "recall": ratio(captured, positives), "unflagged_risk": ratio(positives - captured, len(flag) - flagged)}


def top_k_multiplicities(counts_by_rank, k):
    earlier = np.cumsum(counts_by_rank) - counts_by_rank
    return np.minimum(counts_by_rank, np.maximum(k - earlier, 0))


def score(rows):
    solved = sorted((row for row in rows if row["arms"]["published"]["success"]),
                    key=lambda row: (-row["arms"]["published"]["final_distance"], row["seed"]))
    if not solved:
        raise ValueError("No baseline successes to test")
    pilot = np.array([any(not row["arms"][name]["success"] for name in PILOTS) for row in solved])
    individual = {name: np.array([not row["arms"][name]["success"] for row in solved]) for name in TARGETS}
    target = np.logical_or.reduce(list(individual.values()))
    k, n = int(pilot.sum()), len(solved)
    distance = np.arange(n) < k
    pilot_score, distance_score = evaluate_flags(pilot, target), evaluate_flags(distance, target)
    diff = pilot_score["captured"] - distance_score["captured"]
    # A resampled start can occur multiple times. Use its multiplicity for both
    # the number of flagged starts and the distance comparator's fresh top K.
    rng = np.random.RandomState(20261129)
    draws = np.empty(10000)
    for b in range(len(draws)):
        counts = np.bincount(rng.randint(n, size=n), minlength=n)
        chosen = top_k_multiplicities(counts, int(counts[pilot].sum()))
        draws[b] = 1000 * (counts[pilot & target].sum() - chosen[target].sum()) / n
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    positives = int(target.sum())
    sufficient = k >= 8 and positives >= 10
    return {
        "starts": len(rows), "baseline_successes": n, "target_positive_starts": positives,
        "pilot": pilot_score, "distance": distance_score, "flag_overlap": int((pilot & distance).sum()),
        "captured_by_both": int((pilot & distance & target).sum()), "additional_captured": diff,
        "capture_difference_per_1000_baseline_successes": 1000 * diff / n,
        "bootstrap_95_per_1000": interval, "minimum_events_met": sufficient,
        "advance": bool(sufficient and diff >= 5 and interval[0] > 0),
        "by_target": {name: {"losses": int(y.sum()), "pilot": evaluate_flags(pilot, y),
                             "distance": evaluate_flags(distance, y)} for name, y in individual.items()},
        "seed_sets": {"pilot": sorted(s["seed"] for s, f in zip(solved, pilot) if f),
                      "distance": sorted(s["seed"] for s, f in zip(solved, distance) if f),
                      "target": sorted(s["seed"] for s, f in zip(solved, target) if f)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit = json.loads(args.fit.read_text())
    assert fit["completed"] and [d["arm"] for d in fit["demos"]] == PILOTS + TARGETS
    assert len(set(d["seed"] for d in fit["demos"])) == 6
    assert file_sha(args.fit.parent / "collection.json") == fit["collection_sha256"]
    for demo in fit["demos"]:
        assert file_sha(args.fit.parent / f"demo_{demo['seed']}.npz") == demo["sha256"]
    rows = []
    protocol = fit["sources"]["paired_panda_susceptibility_20261129.json"]
    for shard in range(8):
        rows.extend(verify_shard(args.eval, shard, file_sha(args.fit), protocol))
    assert len({r["initial_sha256"] for r in rows}) == 1024
    result = {"fit_sha256": file_sha(args.fit), "verified_episodes": len(rows) * len(ARMS),
              "new_demonstrations": fit["demos"], **score(rows),
              "updates": {name: comparison(rows, "published", name, "success") for name in PILOTS + TARGETS}}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
