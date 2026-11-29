"""Measure whether previously fragile PandaPush starts regress under fresh demonstrations."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from paired_panda_assets import digest
from paired_panda_fit import actor_digest, fit, mse, write_json
from paired_panda_rollout import PushTeacher, World, episode, original_policy, policy_action, replay, setup_cpu


PROTOCOL = Path("paired_panda_susceptibility_20261129.json")
SOURCE_FILES = [Path(name) for name in (
    "paired_panda_rollout.py", "paired_panda_fit.py", "paired_panda_assets_20261129.json",
    "paired_panda_protocol_20261129.json", "paired_panda_collection_note_20261129.json",
)]
CHECKPOINT = Path("assets/tqc-PandaPush-v1.zip")
BRANCHES = ("published", "pilot_1", "pilot_2", "target_1", "target_2", "target_3", "target_4")


def collect_demo(seed, out):
    with World(seed) as world:
        summary, data = episode(world, PushTeacher())
    eligible = summary["initial_distance"] >= 0.09 and summary["success"]
    record = {"seed": seed, "eligible": eligible, **summary}
    if eligible:
        with World(seed) as world:
            repeated, arrays = episode(world, replay(data["action"]))
        if repeated != summary or any(arrays[k].tobytes() != v.tobytes() for k, v in data.items()):
            raise ValueError(f"Scripted demonstration failed exact replay at seed {seed}")
        np.savez_compressed(out / f"demo_{seed}.npz", **data)
        return record, data
    return record, None


def fit_branches(directory, prior_path):
    setup_cpu()
    directory.mkdir(parents=True, exist_ok=True)
    prior = json.loads(prior_path.read_text())
    assert prior["completed"] and digest(CHECKPOINT) == prior["checkpoint_sha256"]
    assert all(digest(Path(k)) == v for k, v in prior["sources_sha256"].items())
    assert digest(SOURCE_FILES[3]) == prior["protocol_sha256"]
    with World(754000) as world:
        policy = original_policy(world, CHECKPOINT)
    initial = policy.actor
    assert actor_digest(initial) == prior["actor_sha256"]["published"]
    actors = {"published": initial}
    attempts, demos = [], []
    for seed in range(756000, 756200):
        record, data = collect_demo(seed, directory)
        attempts.append(record)
        if data is None:
            continue
        name = BRANCHES[len(actors)]
        actor, _, _ = fit(policy.make_actor, initial, None, lambda step: [data], 40, 202)
        actors[name] = actor
        demos.append({"arm": name, "seed": seed, "mse_before": mse(initial, data),
                      "mse_after": mse(actor, data), "sha256": digest(directory / f"demo_{seed}.npz")})
        if len(actors) == len(BRANCHES):
            break
    write_json(directory / "collection.json", attempts)
    if tuple(actors) != BRANCHES:
        raise ValueError(f"Only {len(demos)} eligible demonstrations")
    hashes = {k: actor_digest(v) for k, v in actors.items()}
    assert len(set(hashes.values())) == len(BRANCHES)
    torch.save({key: value.state_dict() for key, value in actors.items()}, directory / "actors.pt")
    write_json(directory / "fit.json", {
        "completed": True, "demos": demos, "actor_digests": hashes,
        "sources": {str(p): digest(p) for p in [*SOURCE_FILES, PROTOCOL, Path(__file__)]},
        "original_fit_sha256": digest(prior_path), "original_checkpoint_sha256": digest(CHECKPOINT),
        "trained_sha256": digest(directory / "actors.pt"), "collection_sha256": digest(directory / "collection.json"),
    })


def evaluate(directory, out, shard):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((directory / "fit.json").read_text())
    assert receipt["completed"] and all(digest(Path(k)) == v for k, v in receipt["sources"].items())
    assert digest(CHECKPOINT) == receipt["original_checkpoint_sha256"]
    assert digest(directory / "actors.pt") == receipt["trained_sha256"]
    weights = torch.load(directory / "actors.pt", map_location="cpu", weights_only=True)
    with World(754000) as world:
        policy = original_policy(world, CHECKPOINT)
    assert actor_digest(policy.actor) == receipt["actor_digests"]["published"]
    for name in BRANCHES:
        policy.actor.load_state_dict(weights[name], strict=True)
        assert actor_digest(policy.actor) == receipt["actor_digests"][name]
    names = [*BRANCHES, "published_repeat"]
    seeds = list(range(757000 + 128 * shard, 757128 + 128 * shard))
    rows = []
    save = {key: [] for key in ("initial", "obs", "action", "reward", "success")}
    for seed in seeds:
        episodes, arrays = {}, {}
        for arm in names:
            name = arm.removesuffix("_repeat")
            policy.actor.load_state_dict(weights[name], strict=True)
            with World(seed) as world:
                episodes[arm], arrays[arm] = episode(world, policy_action(policy))
        initial = episodes["published"]["initial_sha256"]
        assert all(arm["initial_sha256"] == initial for arm in episodes.values())
        assert episodes["published"] == episodes["published_repeat"]
        assert all(np.array_equal(v, arrays["published_repeat"][k]) for k, v in arrays["published"].items())
        rows.append({"seed": seed, "initial_sha256": initial, "arms": episodes})
        save["initial"].append(arrays["published"]["initial"])
        for key in ("obs", "action", "reward", "success"):
            save[key].append(np.stack([arrays[name][key] for name in names]))
    trajectory_path = out / "trajectories.npz"
    np.savez_compressed(trajectory_path, seed=np.array(seeds), arms=np.array(names),
                        **{key: np.stack(values) for key, values in save.items()})
    row_path = out / "per_seed.jsonl"
    with row_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(out / "report.json", {
        "completed": True, "shard": shard, "job": os.getenv("SLURM_JOB_ID"),
        "first_seed": seeds[0], "last_seed": seeds[-1], "n_starts": len(rows), "arms": names,
        "fit_sha256": digest(directory / "fit.json"), "trajectories_sha256": digest(trajectory_path),
        "per_seed_sha256": digest(row_path), "protocol_sha256": digest(PROTOCOL),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    train = modes.add_parser("fit")
    train.add_argument("--original-fit", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    test = modes.add_parser("evaluate")
    test.add_argument("--fit", type=Path, required=True)
    test.add_argument("--shard", type=int, choices=range(8), required=True)
    test.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        fit_branches(args.out, args.original_fit)
    else:
        evaluate(args.fit, args.out, args.shard)


if __name__ == "__main__":
    main()
