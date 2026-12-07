"""Teach the published pick-and-place actor on starts outside its training range.

Stages: collect demonstrations on shifted starts the published actor fails, build correct, shuffled
and matched-noise updates, evaluate every arm on shifted starts and on the same seeds unshifted.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import pick_place_rollout as rollout
from churn_control import where
from paired_panda_assets import digest
from paired_panda_fit import actor_digest, mse, write_json
from paired_panda_rollout import policy_action, replay, setup_cpu, torch_obs
from pick_place_teacher import PickPlaceTeacher
from shifted_world import SHIFTS, shifted
from update_size import fit_steps

CHECKPOINT = "assets/tqc-PandaPickAndPlace-v1.zip"
SOURCES = ("shifted_teaching.py", "shifted_world.py", "update_size.py", "churn_control.py", "pick_place_rollout.py",
           "pick_place_teacher.py", "paired_panda_fit.py", "paired_panda_rollout.py")


def sources(protocol=None):
    names = [*SOURCES, *([protocol] if protocol else [])]
    return {str(name): digest(Path(name)) for name in names}


def published():
    with rollout.World(762000) as world:
        return rollout.original_policy(world, CHECKPOINT)


def collect(shift, first, limit, want, out):
    """Demonstrations on shifted starts where the teacher holds the goal and the published actor fails."""
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    policy = published()
    attempts, accepted = [], []
    for seed in range(first, first + limit):
        with shifted(seed, **SHIFTS[shift]) as world:
            learner = rollout.episode(world, policy_action(policy))[0]
        teacher = PickPlaceTeacher()
        with shifted(seed, **SHIFTS[shift]) as world:
            summary, data = rollout.episode(world, teacher)
        record = {"seed": seed, "published_success": learner["success"], "teacher_success": summary["success"],
                  "teacher_held": summary["held"], "goal_height": summary["goal_height"],
                  "eligible": bool(summary["success"] and summary["held"] and not learner["success"])}
        if record["eligible"]:
            with shifted(seed, **SHIFTS[shift]) as world:
                repeated, arrays = rollout.episode(world, replay(data["action"]))
            assert repeated == summary and all(arrays[k].tobytes() == v.tobytes() for k, v in data.items())
            np.savez_compressed(out / f"demo_{seed}.npz", **data)
            record["sha256"] = digest(out / f"demo_{seed}.npz")
            accepted.append(seed)
        attempts.append(record)
        if len(accepted) == want:
            break
    write_json(out / "collection.json", {"completed": len(accepted) == want, "shift": shift, "accepted": accepted,
                                         "where": where(), "sources": sources(), "attempts": attempts})
    assert len(accepted) == want, f"only {len(accepted)} eligible demonstrations"


def build(shift, collection, reference_first, reference_count, sizes, out, protocol):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    policy = published()
    log = json.loads((collection / "collection.json").read_text())
    assert log["completed"] and log["shift"] == shift
    base = {k: v.clone() for k, v in policy.actor.state_dict().items()}
    initial = policy.make_actor()
    initial.load_state_dict(base, strict=True)

    def visited(make):
        policy.actor.load_state_dict(base, strict=True)
        states = []
        for seed in range(reference_first, reference_first + reference_count):
            with make(seed) as world:
                states.append(rollout.episode(world, policy_action(policy))[1]["obs"])
        return torch_obs(np.concatenate(states))

    x_shift = visited(lambda seed: shifted(seed, **SHIFTS[shift]))
    x_plain = visited(rollout.World)
    tensors = [k for k in base if base[k].is_floating_point()]

    def actions(state, x):
        policy.actor.load_state_dict(state, strict=True)
        with torch.inference_mode():
            return policy.actor(x, deterministic=True)

    original = {id(x): actions(base, x) for x in (x_shift, x_plain)}

    def size(state, x=x_shift):
        return float(torch.sqrt(torch.mean((actions(state, x) - original[id(x)]) ** 2)))

    demos = []
    for i, seed in enumerate(log["accepted"], start=1):
        with np.load(collection / f"demo_{seed}.npz", allow_pickle=False) as data:
            demo = {k: data[k] for k in data.files}
        order = np.random.RandomState(303 + i).permutation(len(demo["action"]))
        demos.append((i, seed, demo, {"obs": demo["obs"], "action": demo["action"][order]}))
    weights, record = {"published": base}, {}
    for steps in sizes:
        correct = []
        for i, seed, demo, wrong in demos:
            for kind, data in (("correct", demo), ("shuffle", wrong)):
                actor, losses = fit_steps(policy.make_actor, initial, data, steps)
                name = f"{kind}_{steps}_{i}"
                weights[name] = {k: v.clone() for k, v in actor.state_dict().items()}
                record[name] = {"demonstration_seed": seed, "steps": steps, "first_loss": losses[0],
                                "last_loss": losses[-1], "mse_on_true_demonstration": mse(actor, demo)}
                if kind == "correct":
                    correct.append(weights[name])
        target = float(np.mean([size(state) for state in correct]))
        layer_norm = {k: float(np.mean([float(torch.linalg.norm(state[k] - base[k])) for state in correct]))
                      for k in tensors}
        for j in range(1, len(demos) + 1):
            generator = torch.Generator().manual_seed(4040 + j)
            drawn = {}
            for k in tensors:
                z = torch.randn(base[k].shape, generator=generator, dtype=base[k].dtype)
                drawn[k] = z * (layer_norm[k] / float(torch.linalg.norm(z)))

            def along(c):
                return {k: (base[k] + c * drawn[k] if k in drawn else base[k].clone()) for k in base}

            low, high = 0.0, 1.0
            while size(along(high)) < target:
                high *= 2
                assert high < 1e6
            for _ in range(60):
                middle = (low + high) / 2
                low, high = (middle, high) if size(along(middle)) < target else (low, middle)
            name = f"noise_{steps}_{j}"
            weights[name] = along((low + high) / 2)
            assert abs(size(weights[name]) / target - 1) < 0.01
            record[name] = {"steps": steps, "c": (low + high) / 2, "target_function_size": target}
    hashes = {}
    for name, state in weights.items():
        record.setdefault(name, {}).update(function_size_shifted=size(state), function_size_training_range=size(state, x_plain))
        policy.actor.load_state_dict(state, strict=True)
        hashes[name] = actor_digest(policy.actor)
    assert len(set(hashes.values())) == len(weights)
    torch.save(weights, out / "actors.pt")
    write_json(out / "fit.json", {
        "completed": True, "shift": shift, "where": where(), "sources": sources(protocol), "sizes": list(sizes),
        "demonstrations": log["accepted"], "collection_sha256": digest(collection / "collection.json"),
        "reference": [reference_first, reference_count], "arms": record, "actor_digests": hashes,
        "trained_sha256": digest(out / "actors.pt"),
    })


def evaluate(shift, directory, first, count, out, protocol):
    setup_cpu()
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    policy = published()
    receipt = json.loads((directory / "fit.json").read_text())
    assert receipt["completed"] and receipt["shift"] == shift and receipt["sources"] == sources(protocol)
    assert digest(directory / "actors.pt") == receipt["trained_sha256"]
    weights = torch.load(directory / "actors.pt", map_location="cpu", weights_only=True)
    names = [*weights, "published_repeat"]
    rows = []
    for seed in range(first, first + count):
        row = {"seed": seed}
        for label, make in (("shifted", lambda: shifted(seed, **SHIFTS[shift])), ("training_range", lambda: rollout.World(seed))):
            episodes = {}
            for arm in names:
                policy.actor.load_state_dict(weights[arm.removesuffix("_repeat")], strict=True)
                with make() as world:
                    summary = rollout.episode(world, policy_action(policy))[0]
                episodes[arm] = {k: summary[k] for k in ("initial_sha256", "trajectory_sha256", "success", "held",
                                                         "final_distance", "goal_height", "maximum_cube_height")}
            assert len({e["initial_sha256"] for e in episodes.values()}) == 1
            assert episodes["published"] == episodes["published_repeat"]
            row[label] = episodes
        rows.append(row)
    path = out / "per_seed.jsonl"
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(out / "report.json", {
        "completed": True, "shift": shift, "where": where(), "seconds": time.monotonic() - started,
        "first_seed": first, "n_starts": len(rows), "arms": names, "fit_sha256": digest(directory / "fit.json"),
        "per_seed_sha256": digest(path), "protocol_sha256": digest(Path(protocol)) if protocol else None,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    for name in ("collect", "build", "evaluate"):
        mode = modes.add_parser(name)
        mode.add_argument("--shift", choices=SHIFTS, required=True)
        mode.add_argument("--out", type=Path, required=True)
        mode.add_argument("--first", type=int, required=True)
        mode.add_argument("--count", type=int, required=True)
        mode.add_argument("--protocol")
        if name == "collect":
            mode.add_argument("--want", type=int, required=True)
        if name == "build":
            mode.add_argument("--collection", type=Path, required=True)
            mode.add_argument("--sizes", type=int, nargs="+", required=True)
        if name == "evaluate":
            mode.add_argument("--fit", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.shift, args.first, args.count, args.want, args.out)
    elif args.stage == "build":
        build(args.shift, args.collection, args.first, args.count, args.sizes, args.out, args.protocol)
    else:
        evaluate(args.shift, args.fit, args.first, args.count, args.out, args.protocol)


if __name__ == "__main__":
    main()
