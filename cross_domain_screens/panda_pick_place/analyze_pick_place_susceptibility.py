"""Score the sealed PandaPickAndPlace start-selection panel from native trajectories.

Implements the analysis registered in pick_place_susceptibility_20261206.json.
STATUS 2026-12-06: no panel data exists yet. Only synthetic unit tests have run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panda_push"))
from analyze_paired_panda import comparison, file_sha, trace_sha  # noqa: E402
from analyze_panda_susceptibility import evaluate_flags, top_k_multiplicities  # noqa: E402


PILOTS = ["pilot_1", "pilot_2"]
TARGETS = [f"target_{i}" for i in range(1, 5)]
ARMS = ["published", *PILOTS, *TARGETS, "published_repeat"]
FIRST_SEED, SHARD_STARTS, SHARDS, TURNS = 763000, 128, 24, 3
THRESHOLD = 0.05
PROTOCOL_NAME = "pick_place_susceptibility_20261206.json"


def settling_step(distance):
    if distance[-1] >= THRESHOLD:
        return None
    outside = np.flatnonzero(distance >= THRESHOLD)
    return int(outside[-1] + 1) if len(outside) else 0


def verify_shard(directory, shard, fit_sha, protocol_sha):
    part = directory / f"shard_{shard}"
    report = json.loads((part / "report.json").read_text())
    assert report["completed"] and report["fit_sha256"] == fit_sha and report["protocol_sha256"] == protocol_sha
    assert (report["arms"], report["shard"], report["n_starts"]) == (ARMS, shard, SHARD_STARTS)
    row_path, array_path = part / "per_seed.jsonl", part / "trajectories.npz"
    assert file_sha(row_path) == report["per_seed_sha256"] and file_sha(array_path) == report["trajectories_sha256"]
    rows = [json.loads(s) for s in row_path.read_text().splitlines()]
    with np.load(array_path, allow_pickle=False) as data:
        obs, actions, rewards, success = (data[k] for k in ("obs", "action", "reward", "success"))
        assert data["arms"].tolist() == ARMS
        assert obs.shape == (SHARD_STARTS, 8, 51, 26) and actions.shape == (SHARD_STARTS, 8, 50, 4)
        assert rewards.shape == success.shape == (SHARD_STARTS, 8, 50)
        assert np.isfinite(obs).all() and np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1
        assert np.all(obs[:, :, 0] == obs[:, :1, 0]) and np.all(obs[:, :, :, 3:6] == obs[:, :, :1, 3:6])
        assert np.all(obs[:, :, :, -1] == (1 - np.arange(51) / 50).astype(np.float32))
        distance = np.linalg.norm(obs[:, :, :, :3] - obs[:, :, :, 3:6], axis=-1)
        assert np.array_equal(success, distance[:, :, 1:] < THRESHOLD)
        assert np.array_equal(rewards, -(distance[:, :, 1:] > THRESHOLD).astype(float))
        for values in (obs, actions, rewards, success):
            assert values[:, 0].tobytes() == values[:, -1].tobytes()
        first = FIRST_SEED + SHARD_STARTS * shard
        assert [r["seed"] for r in rows] == data["seed"].tolist() == list(range(first, first + SHARD_STARTS))
        initial = data["initial"]
        for i, row in enumerate(rows):
            assert row["initial_sha256"] == trace_sha(initial[i]) and list(row["arms"]) == ARMS
            for j, name in enumerate(ARMS):
                arm = row["arms"][name]
                assert arm["initial_sha256"] == row["initial_sha256"]
                assert arm["trajectory_sha256"] == trace_sha(obs[i, j], actions[i, j], rewards[i, j], success[i, j])
                assert arm["success"] == bool(success[i, j, -1]) and arm["ever"] == bool(success[i, j].any())
                assert abs(arm["final_distance"] - distance[i, j, -1]) < 1e-12
                # Settling time is recomputed here from coordinates, never trusted from the rollout record.
                assert arm["settling_step"] == settling_step(distance[i, j])
            row["goal_height"] = float(obs[i, 0, 0, 5])
    return rows


def captured(order, counts, positive, k):
    chosen = top_k_multiplicities(counts[order], k)
    return int(chosen[positive[order]].sum())


def per_thousand(numerator, denominator):
    return 1000 * numerator / denominator if denominator else 0.0


def score(rows, turns=TURNS, draws=10000, seed=20261206):
    """Registered estimands. `rows` must hold whole, equally sized turns in seed order."""
    rows = sorted(rows, key=lambda row: row["seed"])
    n = len(rows)
    assert n % turns == 0
    size = n // turns
    turn = np.arange(n) // size
    base = [row["arms"]["published"] for row in rows]
    ok = np.array([arm["success"] for arm in base])
    if not ok.any():
        raise ValueError("No baseline successes to test")
    seeds = np.array([row["seed"] for row in rows])
    final = np.array([arm["final_distance"] for arm in base])
    settle = np.array([arm["settling_step"] if arm["success"] else -1 for arm in base])
    flag = ok & np.array([any(not row["arms"][name]["success"] for name in PILOTS) for row in rows])
    individual = {name: ok & np.array([not row["arms"][name]["success"] for row in rows]) for name in TARGETS}
    positive = np.logical_or.reduce(list(individual.values()))
    solved = np.flatnonzero(ok)
    # Registered comparator: latest to settle, then farther from the goal at step 50, then smaller seed.
    by_settling = solved[np.lexsort((seeds[solved], -final[solved], -settle[solved]))]
    by_distance = solved[np.lexsort((seeds[solved], -final[solved]))]

    def statistics(counts):
        n_ok = int(counts[ok].sum())
        rotation = []
        for j in range(turns):
            member = turn == j
            k = int(counts[flag & member].sum())
            rotation.append({"turn": j, "screened_baseline_successes": int(counts[ok & member].sum()), "watch_list": k,
                             "pilot_captured": int(counts[flag & positive & member].sum()),
                             "settling_captured_from_full_pool": captured(by_settling, counts, positive, k)})
        k_all = int(counts[flag].sum())
        pilot_all = int(counts[flag & positive].sum())
        matched = sum(r["pilot_captured"] - r["settling_captured_from_full_pool"] for r in rotation)
        settling_all = captured(by_settling, counts, positive, k_all)
        distance_all = captured(by_distance, counts, positive, k_all)
        return {"n_ok": n_ok, "rotation": rotation, "k": k_all, "pilot": pilot_all, "settling": settling_all,
                "distance": distance_all, "equal_cost": per_thousand(matched, n_ok),
                "same_pool_settling": per_thousand(pilot_all - settling_all, n_ok),
                "same_pool_distance": per_thousand(pilot_all - distance_all, n_ok)}

    observed = statistics(np.ones(n, dtype=int))
    rng = np.random.RandomState(seed)
    keys = ("equal_cost", "same_pool_settling", "same_pool_distance")
    samples = np.empty((draws, len(keys)))
    for b in range(draws):
        # Starts are the resampling unit, stratified by turn so every turn keeps its registered size.
        counts = np.concatenate([np.bincount(rng.randint(size, size=size), minlength=size) for _ in range(turns)])
        drawn = statistics(counts)
        samples[b] = [drawn[key] for key in keys]
    intervals = {key: np.quantile(samples[:, i], [0.025, 0.975]).tolist() for i, key in enumerate(keys)}

    n_ok, k, positives = observed["n_ok"], observed["k"], int(positive.sum())
    sufficient = k >= 8 * turns and positives >= 10 * turns
    destructive = positives > 0.5 * n_ok or k > 0.5 * n_ok

    def passes(key):
        return bool(observed[key] >= 5 and intervals[key][0] > 0)

    if not sufficient:
        outcome = "insufficient_events"
    elif destructive:
        outcome = "update_too_destructive"
    elif passes("equal_cost"):
        outcome = "pays_for_itself"
    elif passes("same_pool_settling"):
        outcome = "informative_not_cost_effective"
    else:
        outcome = "no_advantage_over_settling"

    order_flags = {"settling": by_settling, "distance": by_distance}
    selections = {name: np.isin(np.arange(n), order[:k]) for name, order in order_flags.items()}
    threshold = settle[by_settling[k-1]] if k else None
    ahead = ok & (settle > threshold) if k else np.zeros(n, bool)
    tied = ok & (settle == threshold) if k else np.zeros(n, bool)
    slots = k - int(ahead.sum())
    raised = np.array([row.get("goal_height", 0.0) for row in rows]) > 0.03
    strata = {name: {"baseline_successes": int((ok & part).sum()), "pilot_flags": int((flag & part).sum()),
                     "target_positive": int((positive & part).sum()),
                     "pilot_captured": int((flag & positive & part).sum())}
              for name, part in (("goal_on_table", ~raised), ("goal_raised", raised))}
    return {
        "starts": n, "baseline_successes": n_ok, "target_positive_starts": positives, "watch_list_size": k,
        "outcome": outcome, "minimum_events_met": bool(sufficient), "update_too_destructive": bool(destructive),
        "equal_cost": {
            "definition": "Each turn screens one third with two pilot updates (3 episodes per start). The comparator "
                          "spends the same episodes on one unchanged rollout of every start in the full panel and "
                          "keeps an equally long watch list.",
            "rotation": observed["rotation"],
            "additional_captured_per_1000_screened_baseline_successes": observed["equal_cost"],
            "bootstrap_95": intervals["equal_cost"], "passes": passes("equal_cost"),
            "cheap_comparator_better": bool(observed["equal_cost"] <= -5 and intervals["equal_cost"][1] < 0),
        },
        "same_pool": {
            "pilot": evaluate_flags(flag[solved], positive[solved]),
            "settling": evaluate_flags(selections["settling"][solved], positive[solved]),
            "distance": evaluate_flags(selections["distance"][solved], positive[solved]),
            "chance_expected_captured": k * positives / n_ok,
            "pilot_minus_settling_per_1000": observed["same_pool_settling"],
            "pilot_minus_settling_bootstrap_95": intervals["same_pool_settling"],
            "pilot_minus_settling_passes": passes("same_pool_settling"),
            "pilot_minus_distance_per_1000": observed["same_pool_distance"],
            "pilot_minus_distance_bootstrap_95": intervals["same_pool_distance"],
            "captured_by_pilot_and_settling": int((flag & selections["settling"] & positive).sum()),
            "settling_cutoff_step": None if threshold is None else int(threshold),
            "settling_capture_range_across_cutoff_ties": [
                int((ahead & positive).sum()) + max(0, slots - int((tied & ~positive).sum())),
                int((ahead & positive).sum()) + min(slots, int((tied & positive).sum()))],
        },
        "cost": {"episodes_per_screened_start": {"pilot": 3, "settling": 1, "distance": 1},
                 "pilot_screen_episodes_whole_panel": 3 * n, "unchanged_rollout_episodes_whole_panel": n},
        "by_target": {name: {"losses": int(y.sum()), "pilot": evaluate_flags(flag[solved], y[solved]),
                             "settling": evaluate_flags(selections["settling"][solved], y[solved])}
                      for name, y in individual.items()},
        "by_goal_height": strata,
        "seed_sets": {"pilot": seeds[flag].tolist(), "settling": seeds[selections["settling"]].tolist(),
                      "distance": seeds[selections["distance"]].tolist(), "target": seeds[positive].tolist()},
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
    for shard in range(SHARDS):
        rows.extend(verify_shard(args.eval, shard, file_sha(args.fit), fit["sources"][PROTOCOL_NAME]))
    assert len({r["initial_sha256"] for r in rows}) == SHARDS * SHARD_STARTS
    result = {"fit_sha256": file_sha(args.fit), "verified_episodes": len(rows) * len(ARMS),
              "calibration_success_rate": fit["calibration_success_rate"],
              "new_demonstrations": [{k: v for k, v in d.items() if k != "loss_curve"} for d in fit["demos"]],
              **score(rows),
              "updates": {name: comparison(rows, "published", name, "success") for name in PILOTS + TARGETS}}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
