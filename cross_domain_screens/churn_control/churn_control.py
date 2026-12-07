"""Perturbations of matched size that contain no demonstration, on the two sealed panels.

Registered in churn_control_20261206.json. Run from a flat directory holding this file, the
PandaPush and pick-and-place rollout modules and the registration.
"""
import argparse
import importlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from paired_panda_assets import digest
from paired_panda_fit import actor_digest, fit, write_json
from paired_panda_rollout import policy_action, setup_cpu, torch_obs


PROTOCOL = Path("churn_control_20261206.json")
TASKS = {
    "push": dict(module="paired_panda_rollout", checkpoint=Path("assets/tqc-PandaPush-v1.zip"), build_seed=754000,
                 reference=range(759000, 759256), first=757000, shards=8),
    "pick_place": dict(module="pick_place_rollout", checkpoint=Path("assets/tqc-PandaPickAndPlace-v1.zip"),
                       build_seed=762000, reference=range(762000, 762256), first=763000, shards=24),
}
DEMOS = ("pilot_1", "pilot_2", "target_1", "target_2", "target_3", "target_4")
CONTROLS = ("noise_fn_1", "noise_fn_2", "noise_fn_3", "noise_fn_4", "noise_small_1", "noise_small_2",
            "noise_w_1", "noise_w_2", "shuffle_1", "shuffle_2")
SHARD_STARTS = 128


def sources(task):
    names = [Path(__file__).name, TASKS[task]["module"] + ".py", "paired_panda_fit.py", "paired_panda_rollout.py",
             PROTOCOL.name]
    return {name: digest(Path(name)) for name in sorted(set(names))}


def where():
    return {"job": os.getenv("SLURM_JOB_ID"), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__}


def load(task):
    config = TASKS[task]
    rollout = importlib.import_module(config["module"])
    with rollout.World(config["build_seed"]) as world:
        policy = rollout.original_policy(world, config["checkpoint"])
    return config, rollout, policy


def build(task, demo_fit, out):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    config, rollout, policy = load(task)
    receipt = json.loads((demo_fit / "fit.json").read_text())
    assert digest(demo_fit / "actors.pt") == receipt["trained_sha256"]
    demo_weights = torch.load(demo_fit / "actors.pt", map_location="cpu", weights_only=True)
    base = {k: v.clone() for k, v in policy.actor.state_dict().items()}
    assert actor_digest(policy.actor) == receipt["actor_digests"]["published"]
    assert all(torch.equal(base[k], demo_weights["published"][k]) for k in base)
    for name in DEMOS:
        policy.actor.load_state_dict(demo_weights[name], strict=True)
        assert actor_digest(policy.actor) == receipt["actor_digests"][name]

    policy.actor.load_state_dict(base, strict=True)
    visited = []
    for seed in config["reference"]:
        with rollout.World(seed) as world:
            visited.append(rollout.episode(world, policy_action(policy))[1]["obs"])
    reference = np.concatenate(visited)
    np.savez_compressed(out / "reference_states.npz", obs=reference)
    x = torch_obs(reference)

    def actions(state):
        policy.actor.load_state_dict(state, strict=True)
        with torch.inference_mode():
            return policy.actor(x, deterministic=True)

    original = actions(base)

    def size(state):
        return float(torch.sqrt(torch.mean((actions(state) - original) ** 2)))

    def norm_ratio(state):
        change = torch.sqrt(sum(((state[k] - base[k]) ** 2).sum() for k in tensors))
        return float(change / torch.sqrt(sum((base[k] ** 2).sum() for k in tensors)))

    tensors = [k for k in base if base[k].is_floating_point()]
    layer_norm = {k: float(np.mean([float(torch.linalg.norm(demo_weights[d][k] - base[k])) for d in DEMOS]))
                  for k in tensors}
    demo_size = {name: size(demo_weights[name]) for name in DEMOS}
    target = float(np.mean(list(demo_size.values())))

    def direction(seed):
        generator = torch.Generator().manual_seed(seed)
        drawn = {}
        for k in tensors:
            z = torch.randn(base[k].shape, generator=generator, dtype=base[k].dtype)
            drawn[k] = z * (layer_norm[k] / float(torch.linalg.norm(z)))
        return drawn

    def along(drawn, c):
        return {k: (base[k] + c * drawn[k] if k in drawn else base[k].clone()) for k in base}

    def solve(drawn, wanted):
        low, high = 0.0, 1.0
        while size(along(drawn, high)) < wanted:
            high *= 2
            assert high < 1e6
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if size(along(drawn, middle)) < wanted else (low, middle)
        c = (low + high) / 2
        assert abs(size(along(drawn, c)) / wanted - 1) < 0.01
        return c

    arms, scale = {}, {}
    directions = {j: direction(4040 + j) for j in range(1, 5)}
    for j, drawn in directions.items():
        scale[f"noise_fn_{j}"] = solve(drawn, target)
        arms[f"noise_fn_{j}"] = along(drawn, scale[f"noise_fn_{j}"])
    for j in (1, 2):
        scale[f"noise_small_{j}"] = solve(directions[j], target / 4)
        arms[f"noise_small_{j}"] = along(directions[j], scale[f"noise_small_{j}"])
        scale[f"noise_w_{j}"] = 1.0
        arms[f"noise_w_{j}"] = along(directions[j], 1.0)
    policy.actor.load_state_dict(base, strict=True)
    initial = policy.make_actor()
    initial.load_state_dict(base, strict=True)
    shuffled = {}
    for i, name in enumerate(("target_1", "target_2"), start=1):
        seed = next(d["seed"] for d in receipt["demos"] if d["arm"] == name)
        with np.load(demo_fit / f"demo_{seed}.npz", allow_pickle=False) as stored:
            demo = {k: stored[k] for k in stored.files}
        order = np.random.RandomState(303 + i).permutation(len(demo["action"]))
        wrong = {"obs": demo["obs"], "action": demo["action"][order]}
        actor, _, losses = fit(policy.make_actor, initial, None, lambda step: [wrong], 40, 202)
        arms[f"shuffle_{i}"] = {k: v.clone() for k, v in actor.state_dict().items()}
        shuffled[f"shuffle_{i}"] = {"demonstration_seed": seed, "permutation_seed": 303 + i,
                                    "first_loss": losses[0], "last_loss": losses[-1]}
    assert set(arms) == set(CONTROLS)
    weights = {"published": base, **{name: arms[name] for name in CONTROLS}}
    hashes = {}
    for name, state in weights.items():
        policy.actor.load_state_dict(state, strict=True)
        hashes[name] = actor_digest(policy.actor)
    assert len(set(hashes.values())) == len(weights)
    torch.save(weights, out / "actors.pt")
    write_json(out / "fit.json", {
        "completed": True, "task": task, "where": where(), "sources": sources(task),
        "demonstration_fit_sha256": digest(demo_fit / "fit.json"),
        "demonstration_actors_sha256": receipt["trained_sha256"],
        "checkpoint_sha256": digest(config["checkpoint"]), "reference_states": int(len(reference)),
        "reference_sha256": digest(out / "reference_states.npz"), "target_function_size": target,
        "demonstration": {name: {"function_size": demo_size[name], "norm_ratio": norm_ratio(demo_weights[name])}
                          for name in DEMOS},
        "control": {name: {"function_size": size(weights[name]), "norm_ratio": norm_ratio(weights[name]),
                           "c": scale.get(name), **shuffled.get(name, {})} for name in CONTROLS},
        "actor_digests": hashes, "trained_sha256": digest(out / "actors.pt"),
    })


def evaluate(task, directory, prior, out, shard):
    setup_cpu()
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    config, rollout, policy = load(task)
    assert shard in range(config["shards"])
    receipt = json.loads((directory / "fit.json").read_text())
    assert receipt["completed"] and receipt["task"] == task and receipt["sources"] == sources(task)
    assert digest(directory / "actors.pt") == receipt["trained_sha256"]
    weights = torch.load(directory / "actors.pt", map_location="cpu", weights_only=True)
    for name in ("published", *CONTROLS):
        policy.actor.load_state_dict(weights[name], strict=True)
        assert actor_digest(policy.actor) == receipt["actor_digests"][name]
    earlier = {}
    for line in (prior / f"shard_{shard}" / "per_seed.jsonl").read_text().splitlines():
        row = json.loads(line)
        earlier[row["seed"]] = row
    names = ["published", *CONTROLS, "published_repeat"]
    first = config["first"] + SHARD_STARTS * shard
    seeds = list(range(first, first + SHARD_STARTS))
    assert sorted(earlier) == seeds
    rows = []
    save = {key: [] for key in ("initial", "obs", "action", "reward", "success")}
    for seed in seeds:
        episodes, arrays = {}, {}
        for arm in names:
            policy.actor.load_state_dict(weights[arm.removesuffix("_repeat")], strict=True)
            with rollout.World(seed) as world:
                episodes[arm], arrays[arm] = rollout.episode(world, policy_action(policy))
        initial = episodes["published"]["initial_sha256"]
        assert all(arm["initial_sha256"] == initial for arm in episodes.values())
        assert episodes["published"] == episodes["published_repeat"]
        # Ties these arms to the demonstration arms measured earlier on the same start.
        old = earlier[seed]["arms"]["published"]
        assert initial == earlier[seed]["initial_sha256"] == old["initial_sha256"]
        assert episodes["published"]["trajectory_sha256"] == old["trajectory_sha256"]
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
        "completed": True, "task": task, "shard": shard, "where": where(), "seconds": time.monotonic() - started,
        "first_seed": seeds[0], "last_seed": seeds[-1], "n_starts": len(rows), "arms": names,
        "matched_earlier_published_trajectories": len(rows),
        "fit_sha256": digest(directory / "fit.json"), "trajectories_sha256": digest(trajectory_path),
        "per_seed_sha256": digest(row_path), "protocol_sha256": digest(PROTOCOL),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    make = modes.add_parser("build")
    make.add_argument("--task", choices=TASKS, required=True)
    make.add_argument("--demo-fit", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    test = modes.add_parser("evaluate")
    test.add_argument("--task", choices=TASKS, required=True)
    test.add_argument("--fit", type=Path, required=True)
    test.add_argument("--prior-eval", type=Path, required=True)
    test.add_argument("--shard", type=int, required=True)
    test.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.task, args.demo_fit, args.out)
    else:
        evaluate(args.task, args.fit, args.prior_eval, args.out, args.shard)


if __name__ == "__main__":
    main()
