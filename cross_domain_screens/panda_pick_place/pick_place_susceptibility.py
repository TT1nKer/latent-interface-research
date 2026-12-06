"""Second-skill test: do two pilot demonstration updates find starts that later updates will break?

Stages, in order: collect -> calibrate -> fit -> evaluate (24 shards).
Registered in pick_place_susceptibility_20261206.json. STATUS 2026-12-06: not yet executed.
Run from a flat directory holding these files, the PandaPush *.py files and the two JSON records.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from paired_panda_assets import digest
from paired_panda_fit import actor_digest, fit, mse, write_json
from pick_place_rollout import World, episode, original_policy, policy_action, replay, setup_cpu
from pick_place_teacher import PickPlaceTeacher


PROTOCOL = Path("pick_place_susceptibility_20261206.json")
SOURCE_FILES = [Path(name) for name in (
    "pick_place_rollout.py", "pick_place_teacher.py", "paired_panda_rollout.py", "paired_panda_fit.py",
    "pick_place_assets_20261206.json", "pick_place_susceptibility_20261206.json",
)]
CHECKPOINT = Path("assets/tqc-PandaPickAndPlace-v1.zip")
BRANCHES = ("published", "pilot_1", "pilot_2", "target_1", "target_2", "target_3", "target_4")
DIAGNOSTIC_SEEDS = range(760000, 760200)     # teacher debugging only
DEMO_SEEDS = range(761000, 761200)           # first six eligible, in order
CALIBRATION_SEEDS = range(762000, 762256)    # unchanged actor only
INTEGRATION_SEEDS = range(762256, 762264)    # determinism of updated actors, outcomes not recorded
FIRST_TEST_SEED, SHARD_STARTS, SHARDS = 763000, 128, 24
GATE = 0.70


def sources():
    return {str(p): digest(p) for p in [*SOURCE_FILES, Path(__file__)]}


def where():
    return {"job": os.getenv("SLURM_JOB_ID"), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__}


def eligible(summary):
    return summary["initial_distance"] >= 0.09 and summary["success"] and summary["held"]


def demonstrate(seed):
    teacher = PickPlaceTeacher()
    with World(seed) as world:
        summary, data = episode(world, teacher)
    return {"seed": seed, "eligible": eligible(summary), "regrasps": teacher.regrasps,
            "phases": teacher.phases, **summary}, data


def diagnose(out):
    """Teacher behaviour on seeds that are never demonstrations or test starts."""
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    records = [demonstrate(seed)[0] for seed in DIAGNOSTIC_SEEDS]
    write_json(out / "diagnostic.json", {"completed": True, "where": where(), "sources": sources(),
                                         "eligible": sum(r["eligible"] for r in records), "attempts": records})


def collect(out):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    attempts, accepted = [], []
    for seed in DEMO_SEEDS:
        record, data = demonstrate(seed)
        if record["eligible"]:
            with World(seed) as world:
                repeated, arrays = episode(world, replay(data["action"]))
            first = {k: record[k] for k in repeated}
            if repeated != first or any(arrays[k].tobytes() != v.tobytes() for k, v in data.items()):
                raise ValueError(f"Scripted demonstration failed exact replay at seed {seed}")
            np.savez_compressed(out / f"demo_{seed}.npz", **data)
            record["sha256"] = digest(out / f"demo_{seed}.npz")
            accepted.append(seed)
        attempts.append(record)
        if len(accepted) == len(BRANCHES) - 1:
            break
    write_json(out / "collection.json", {"completed": len(accepted) == len(BRANCHES) - 1, "accepted": accepted,
                                         "where": where(), "sources": sources(), "attempts": attempts})
    if len(accepted) != len(BRANCHES) - 1:
        raise ValueError(f"Only {len(accepted)} eligible demonstrations")


def calibrate(out):
    """Unchanged published actor on calibration starts. Decides whether the sealed panel may be opened."""
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    with World(CALIBRATION_SEEDS[0]) as world:
        policy = original_policy(world, CHECKPOINT)
    rows = []
    for seed in CALIBRATION_SEEDS:
        with World(seed) as world:
            first, a = episode(world, policy_action(policy))
        with World(seed) as world:
            second, b = episode(world, policy_action(policy))
        if first != second or any(a[k].tobytes() != b[k].tobytes() for k in a):
            raise ValueError(f"Unchanged actor did not repeat bit for bit at seed {seed}")
        rows.append({"seed": seed, **first})
    rate = sum(r["success"] for r in rows) / len(rows)
    write_json(out / "gate.json", {"completed": True, "starts": len(rows), "successes": sum(r["success"] for r in rows),
                                   "success_rate": rate, "threshold": GATE, "passed": rate >= GATE,
                                   "checkpoint_sha256": digest(CHECKPOINT), "actor_digest": actor_digest(policy.actor),
                                   "where": where(), "sources": sources(), "rows": rows})


def fit_branches(collection, gate_path, out):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    gate = json.loads(gate_path.read_text())
    log = json.loads((collection / "collection.json").read_text())
    assert gate["completed"] and gate["passed"] and gate["sources"] == sources()
    assert log["completed"] and log["sources"] == sources() and digest(CHECKPOINT) == gate["checkpoint_sha256"]
    with World(CALIBRATION_SEEDS[0]) as world:
        policy = original_policy(world, CHECKPOINT)
    initial = policy.actor
    assert actor_digest(initial) == gate["actor_digest"]
    actors, demos = {"published": initial}, []
    accepted = {r["seed"]: r for r in log["attempts"] if r["eligible"]}
    assert list(accepted) == log["accepted"] and len(accepted) == len(BRANCHES) - 1
    for name, (seed, record) in zip(BRANCHES[1:], accepted.items()):
        path = collection / f"demo_{seed}.npz"
        assert digest(path) == record["sha256"]
        with np.load(path, allow_pickle=False) as stored:
            data = {k: stored[k] for k in stored.files}
        # Same update as the PandaPush direct branch: fresh Adam, lr 1e-4, 24 steps, 40 transitions, seed 202.
        actor, _, losses = fit(policy.make_actor, initial, None, lambda step: [data], 40, 202)
        actors[name] = actor
        demos.append({"arm": name, "seed": seed, "mse_before": mse(initial, data), "mse_after": mse(actor, data),
                      "loss_curve": losses, "sha256": record["sha256"]})
    hashes = {k: actor_digest(v) for k, v in actors.items()}
    assert len(set(hashes.values())) == len(BRANCHES)
    weights = {key: {k: v.clone() for k, v in value.state_dict().items()} for key, value in actors.items()}
    for seed in INTEGRATION_SEEDS:
        for name in BRANCHES:
            runs = []
            for _ in range(2):
                policy.actor.load_state_dict(weights[name], strict=True)
                with World(seed) as world:
                    runs.append(episode(world, policy_action(policy))[0])
            if runs[0] != runs[1]:
                raise ValueError(f"{name} did not repeat bit for bit at integration seed {seed}")
    torch.save(weights, out / "actors.pt")
    for seed in accepted:
        (out / f"demo_{seed}.npz").write_bytes((collection / f"demo_{seed}.npz").read_bytes())
    (out / "collection.json").write_bytes((collection / "collection.json").read_bytes())
    write_json(out / "fit.json", {
        "completed": True, "demos": demos, "actor_digests": hashes, "sources": sources(), "where": where(),
        "gate_sha256": digest(gate_path), "calibration_success_rate": gate["success_rate"],
        "original_checkpoint_sha256": digest(CHECKPOINT), "trained_sha256": digest(out / "actors.pt"),
        "collection_sha256": digest(out / "collection.json"), "integration_repeats_matched": True,
    })


def evaluate(directory, out, shard):
    setup_cpu()
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((directory / "fit.json").read_text())
    assert receipt["completed"] and receipt["sources"] == sources()
    assert digest(CHECKPOINT) == receipt["original_checkpoint_sha256"]
    assert digest(directory / "actors.pt") == receipt["trained_sha256"]
    weights = torch.load(directory / "actors.pt", map_location="cpu", weights_only=True)
    with World(CALIBRATION_SEEDS[0]) as world:
        policy = original_policy(world, CHECKPOINT)
    for name in BRANCHES:
        policy.actor.load_state_dict(weights[name], strict=True)
        assert actor_digest(policy.actor) == receipt["actor_digests"][name]
    names = [*BRANCHES, "published_repeat"]
    first = FIRST_TEST_SEED + SHARD_STARTS * shard
    seeds = list(range(first, first + SHARD_STARTS))
    rows = []
    save = {key: [] for key in ("initial", "obs", "action", "reward", "success")}
    for seed in seeds:
        episodes, arrays = {}, {}
        for arm in names:
            policy.actor.load_state_dict(weights[arm.removesuffix("_repeat")], strict=True)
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
        "completed": True, "shard": shard, "where": where(), "seconds": time.monotonic() - started,
        "first_seed": seeds[0], "last_seed": seeds[-1], "n_starts": len(rows), "arms": names,
        "fit_sha256": digest(directory / "fit.json"), "trajectories_sha256": digest(trajectory_path),
        "per_seed_sha256": digest(row_path), "protocol_sha256": digest(PROTOCOL),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    for name in ("diagnose", "collect", "calibrate"):
        modes.add_parser(name).add_argument("--out", type=Path, required=True)
    train = modes.add_parser("fit")
    train.add_argument("--collection", type=Path, required=True)
    train.add_argument("--gate", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    test = modes.add_parser("evaluate")
    test.add_argument("--fit", type=Path, required=True)
    test.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    test.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        fit_branches(args.collection, args.gate, args.out)
    elif args.stage == "evaluate":
        evaluate(args.fit, args.out, args.shard)
    else:
        {"diagnose": diagnose, "collect": collect, "calibrate": calibrate}[args.stage](args.out)


if __name__ == "__main__":
    main()
