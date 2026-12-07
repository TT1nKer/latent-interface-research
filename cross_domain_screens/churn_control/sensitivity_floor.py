"""How small a change still flips fragile starts: shrinking weight noise and micrometre scene nudges.

Registered in sensitivity_floor_20261207.json. Reuses the arms and reference states of churn_control.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from churn_control import DEMOS, SHARD_STARTS, TASKS, load, where
from paired_panda_assets import digest
from paired_panda_fit import actor_digest, write_json
from paired_panda_rollout import policy_action, setup_cpu, torch_obs

PROTOCOL = Path("sensitivity_floor_20261207.json")
DIVISORS = (16, 256, 4096)
NUDGES = {"nudge_1e-6": 1e-6, "nudge_1e-5": 1e-5, "nudge_1e-4": 1e-4, "nudge_1e-3": 1e-3}
NOISE = tuple(f"noise_{j}_d{k}" for k in DIVISORS for j in (1, 2))


def sources(task):
    names = {Path(__file__).name, "churn_control.py", TASKS[task]["module"] + ".py", "paired_panda_fit.py",
             "paired_panda_rollout.py", PROTOCOL.name}
    return {name: digest(Path(name)) for name in sorted(names)}


def build(task, demo_fit, control_fit, out):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    config, rollout, policy = load(task)
    control = json.loads((control_fit / "fit.json").read_text())
    assert control["completed"] and control["task"] == task
    assert digest(control_fit / "actors.pt") == control["trained_sha256"]
    stored = torch.load(control_fit / "actors.pt", map_location="cpu", weights_only=True)
    demo_weights = torch.load(demo_fit / "actors.pt", map_location="cpu", weights_only=True)
    assert digest(demo_fit / "actors.pt") == control["demonstration_actors_sha256"]
    base = {k: v.clone() for k, v in policy.actor.state_dict().items()}
    assert all(torch.equal(base[k], stored["published"][k]) for k in base)
    tensors = [k for k in base if base[k].is_floating_point()]
    layer_norm = {k: float(np.mean([float(torch.linalg.norm(demo_weights[d][k] - base[k])) for d in DEMOS]))
                  for k in tensors}
    with np.load(control_fit / "reference_states.npz", allow_pickle=False) as data:
        x = torch_obs(data["obs"])

    def actions(state):
        policy.actor.load_state_dict(state, strict=True)
        with torch.inference_mode():
            return policy.actor(x, deterministic=True)

    original = actions(base)
    weights, record = {"published": base}, {}
    for j in (1, 2):
        generator = torch.Generator().manual_seed(4040 + j)
        drawn = {}
        for k in tensors:
            z = torch.randn(base[k].shape, generator=generator, dtype=base[k].dtype)
            drawn[k] = z * (layer_norm[k] / float(torch.linalg.norm(z)))
        c = control["control"][f"noise_fn_{j}"]["c"]
        # The regenerated direction must be the one already evaluated.
        assert all(torch.equal(base[k] + c * drawn[k], stored[f"noise_fn_{j}"][k]) for k in tensors)
        for divisor in DIVISORS:
            name = f"noise_{j}_d{divisor}"
            weights[name] = {k: (base[k] + (c / divisor) * drawn[k] if k in drawn else base[k].clone()) for k in base}
            change = torch.sqrt(sum(((weights[name][k] - base[k]) ** 2).sum() for k in tensors))
            record[name] = {"c": c / divisor,
                            "function_size": float(torch.sqrt(torch.mean((actions(weights[name]) - original) ** 2))),
                            "norm_ratio": float(change / torch.sqrt(sum((base[k] ** 2).sum() for k in tensors)))}
    hashes = {}
    for name, state in weights.items():
        policy.actor.load_state_dict(state, strict=True)
        hashes[name] = actor_digest(policy.actor)
    assert len(set(hashes.values())) == len(weights)
    torch.save(weights, out / "actors.pt")
    write_json(out / "fit.json", {
        "completed": True, "task": task, "where": where(), "sources": sources(task),
        "control_fit_sha256": digest(control_fit / "fit.json"),
        "target_function_size": control["target_function_size"], "noise": record, "nudges_m": NUDGES,
        "actor_digests": hashes, "trained_sha256": digest(out / "actors.pt"),
    })


def nudged(rollout, seed, delta):
    world = rollout.World(seed)
    sim = world.base.sim
    position = np.array(sim.get_base_position("object"), dtype=float)
    sim.set_base_pose("object", position + np.array([delta, 0.0, 0.0]), [0.0, 0.0, 0.0, 1.0])
    moved = np.array(sim.get_base_position("object"), dtype=float) - position
    assert abs(moved[0] - delta) < 1e-9 and moved[1] == 0 and moved[2] == 0, (seed, delta, moved)
    world.client.removeState(world.snapshot)
    world.snapshot = world.client.saveState()
    return world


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
    earlier = {}
    for line in (prior / f"shard_{shard}" / "per_seed.jsonl").read_text().splitlines():
        row = json.loads(line)
        earlier[row["seed"]] = row
    names = ["published", *NOISE, *NUDGES, "published_repeat"]
    first = config["first"] + SHARD_STARTS * shard
    seeds = list(range(first, first + SHARD_STARTS))
    assert sorted(earlier) == seeds
    rows = []
    save = {key: [] for key in ("obs", "action", "success")}
    for seed in seeds:
        episodes, arrays = {}, {}
        for arm in names:
            actor = arm.removesuffix("_repeat") if arm.startswith(("published", "noise")) else "published"
            policy.actor.load_state_dict(weights[actor], strict=True)
            with (nudged(rollout, seed, NUDGES[arm]) if arm in NUDGES else rollout.World(seed)) as world:
                episodes[arm], arrays[arm] = rollout.episode(world, policy_action(policy))
        initial = episodes["published"]["initial_sha256"]
        assert all(episodes[arm]["initial_sha256"] == initial for arm in ("published_repeat", *NOISE))
        assert episodes["published"] == episodes["published_repeat"]
        old = earlier[seed]["arms"]["published"]
        assert initial == earlier[seed]["initial_sha256"]
        assert episodes["published"]["trajectory_sha256"] == old["trajectory_sha256"]
        start = arrays["published"]["obs"][0]
        for arm, delta in NUDGES.items():
            moved = arrays[arm]["obs"][0] - start
            assert episodes[arm]["initial_sha256"] != initial
            assert abs(moved[0] - delta) < 2e-8 and np.all(moved[1:6] == 0), (seed, arm, moved[:6])
        rows.append({"seed": seed, "initial_sha256": initial, "arms": episodes})
        for key in save:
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
        "fit_sha256": digest(directory / "fit.json"), "trajectories_sha256": digest(trajectory_path),
        "per_seed_sha256": digest(row_path), "protocol_sha256": digest(PROTOCOL),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    make = modes.add_parser("build")
    make.add_argument("--task", choices=TASKS, required=True)
    make.add_argument("--demo-fit", type=Path, required=True)
    make.add_argument("--control-fit", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    test = modes.add_parser("evaluate")
    test.add_argument("--task", choices=TASKS, required=True)
    test.add_argument("--fit", type=Path, required=True)
    test.add_argument("--prior-eval", type=Path, required=True)
    test.add_argument("--shard", type=int, required=True)
    test.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.task, args.demo_fit, args.control_fit, args.out)
    else:
        evaluate(args.task, args.fit, args.prior_eval, args.out, args.shard)


if __name__ == "__main__":
    main()
