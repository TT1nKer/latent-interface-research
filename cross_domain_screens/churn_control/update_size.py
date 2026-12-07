"""Larger one-demonstration updates, with shuffled demonstrations as a planted effect.

Registered in update_size_20261207.json. Reuses the reference states of churn_control.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from churn_control import SHARD_STARTS, TASKS, load, where
from paired_panda_assets import digest
from paired_panda_fit import actor_digest, mse, select_batch, write_json
from paired_panda_rollout import policy_action, setup_cpu, torch_obs

PROTOCOL = Path("update_size_20261207.json")
SIZES = (96, 384)
ARMS = tuple(f"{kind}_{size}_{j}" for size in SIZES
             for kind, count in (("correct", 2), ("shuffle", 2), ("noise", 4)) for j in range(1, count + 1))


def sources(task):
    names = {Path(__file__).name, "churn_control.py", TASKS[task]["module"] + ".py", "paired_panda_fit.py",
             "paired_panda_rollout.py", PROTOCOL.name}
    return {name: digest(Path(name)) for name in sorted(names)}


def fit_steps(make_actor, source_actor, demo, steps, width=40, seed=202):
    """paired_panda_fit.fit with a free number of steps and a single demonstration."""
    actor = make_actor()
    actor.load_state_dict(source_actor.state_dict(), strict=True)
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.0001)
    rng = np.random.RandomState(seed)
    losses = []
    for _ in range(steps):
        x, y = select_batch([demo], rng.uniform(size=(1, width)))
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(actor(x, deterministic=True), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    actor.eval()
    return actor, losses


def build(task, demo_fit, control_fit, out):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    config, rollout, policy = load(task)
    receipt = json.loads((demo_fit / "fit.json").read_text())
    control = json.loads((control_fit / "fit.json").read_text())
    assert control["completed"] and control["task"] == task
    stored = torch.load(demo_fit / "actors.pt", map_location="cpu", weights_only=True)
    assert digest(demo_fit / "actors.pt") == control["demonstration_actors_sha256"]
    base = {k: v.clone() for k, v in policy.actor.state_dict().items()}
    assert all(torch.equal(base[k], stored["published"][k]) for k in base)
    initial = policy.make_actor()
    initial.load_state_dict(base, strict=True)
    with np.load(control_fit / "reference_states.npz", allow_pickle=False) as data:
        x = torch_obs(data["obs"])
    tensors = [k for k in base if base[k].is_floating_point()]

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

    demos = {}
    for i, name in enumerate(("target_1", "target_2"), start=1):
        seed = next(d["seed"] for d in receipt["demos"] if d["arm"] == name)
        with np.load(demo_fit / f"demo_{seed}.npz", allow_pickle=False) as data:
            demo = {k: data[k] for k in data.files}
        order = np.random.RandomState(303 + i).permutation(len(demo["action"]))
        demos[i] = (seed, demo, {"obs": demo["obs"], "action": demo["action"][order]})
    # The loop must be the registered update before it is trusted at other sizes.
    check, _ = fit_steps(policy.make_actor, initial, demos[1][1], 24)
    assert all(torch.equal(v, stored["target_1"][k]) for k, v in check.state_dict().items())

    weights, record = {"published": base}, {}
    for steps in SIZES:
        correct = {}
        for i, (seed, demo, wrong) in demos.items():
            for kind, data in (("correct", demo), ("shuffle", wrong)):
                actor, losses = fit_steps(policy.make_actor, initial, data, steps)
                name = f"{kind}_{steps}_{i}"
                weights[name] = {k: v.clone() for k, v in actor.state_dict().items()}
                record[name] = {"demonstration_seed": seed, "steps": steps, "first_loss": losses[0],
                                "last_loss": losses[-1], "mse_on_true_demonstration": mse(actor, demo)}
                if kind == "correct":
                    correct[i] = weights[name]
        target = float(np.mean([size(state) for state in correct.values()]))
        layer_norm = {k: float(np.mean([float(torch.linalg.norm(state[k] - base[k])) for state in correct.values()]))
                      for k in tensors}
        for j in range(1, 5):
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
            c = (low + high) / 2
            name = f"noise_{steps}_{j}"
            weights[name] = along(c)
            assert abs(size(weights[name]) / target - 1) < 0.01
            record[name] = {"steps": steps, "c": c, "target_function_size": target}
    assert set(weights) == {"published", *ARMS}
    hashes = {}
    for name, state in weights.items():
        record.setdefault(name, {}).update(function_size=size(state), norm_ratio=norm_ratio(state))
        policy.actor.load_state_dict(state, strict=True)
        hashes[name] = actor_digest(policy.actor)
    assert len(set(hashes.values())) == len(weights)
    torch.save(weights, out / "actors.pt")
    write_json(out / "fit.json", {
        "completed": True, "task": task, "where": where(), "sources": sources(task),
        "control_fit_sha256": digest(control_fit / "fit.json"), "reproduced_24_step_target_1": True,
        "arms": record, "actor_digests": hashes, "trained_sha256": digest(out / "actors.pt"),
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
    for name in ("published", *ARMS):
        policy.actor.load_state_dict(weights[name], strict=True)
        assert actor_digest(policy.actor) == receipt["actor_digests"][name]
    earlier = {}
    for line in (prior / f"shard_{shard}" / "per_seed.jsonl").read_text().splitlines():
        row = json.loads(line)
        earlier[row["seed"]] = row
    names = ["published", *ARMS, "published_repeat"]
    first = config["first"] + SHARD_STARTS * shard
    seeds = list(range(first, first + SHARD_STARTS))
    assert sorted(earlier) == seeds
    rows = []
    for seed in seeds:
        episodes = {}
        for arm in names:
            policy.actor.load_state_dict(weights[arm.removesuffix("_repeat")], strict=True)
            with rollout.World(seed) as world:
                episodes[arm] = rollout.episode(world, policy_action(policy))[0]
        initial = episodes["published"]["initial_sha256"]
        assert all(arm["initial_sha256"] == initial for arm in episodes.values())
        assert episodes["published"] == episodes["published_repeat"]
        old = earlier[seed]["arms"]["published"]
        assert initial == earlier[seed]["initial_sha256"]
        assert episodes["published"]["trajectory_sha256"] == old["trajectory_sha256"]
        rows.append({"seed": seed, "initial_sha256": initial, "arms": episodes})
    row_path = out / "per_seed.jsonl"
    with row_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(out / "report.json", {
        "completed": True, "task": task, "shard": shard, "where": where(), "seconds": time.monotonic() - started,
        "first_seed": seeds[0], "last_seed": seeds[-1], "n_starts": len(rows), "arms": names,
        "fit_sha256": digest(directory / "fit.json"), "per_seed_sha256": digest(row_path),
        "protocol_sha256": digest(PROTOCOL),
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
