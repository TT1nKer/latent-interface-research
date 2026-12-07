"""Behaviour cloning on shifted demonstrations with an anchor to the published actor's own actions.

Registered in anchored_teaching_20261208.json. Reuses the demonstrations, shift and test seeds of
shifted_teaching_20261207.json and ties every start to that run by the published trajectory hash.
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
from paired_panda_fit import actor_digest, mse, select_batch, write_json
from paired_panda_rollout import policy_action, setup_cpu, torch_obs
from shifted_teaching import published
from shifted_world import SHIFTS, shifted

SHIFT = "both_xy_1.5"
SIZES = (384, 1536)
ANCHOR_SEEDS = range(772000, 772128)
SIZE_SEEDS = range(772128, 772256)
SOURCES = ("anchored_teaching.py", "shifted_teaching.py", "shifted_world.py", "churn_control.py",
           "pick_place_rollout.py", "paired_panda_fit.py", "paired_panda_rollout.py")


def sources(protocol):
    return {name: digest(Path(name)) for name in (*SOURCES, protocol)}


def visited(policy, seeds, makers):
    states = []
    for seed in seeds:
        for make in makers:
            with make(seed) as world:
                states.append(rollout.episode(world, policy_action(policy))[1]["obs"])
    return np.concatenate(states)


def fit_anchored(make_actor, source, demos, anchor_x, anchor_y, steps, width=40, seed=202):
    """Each step: 40 demonstration transitions (split evenly over demos) and 40 anchor states, equal weight."""
    actor = make_actor()
    actor.load_state_dict(source.state_dict(), strict=True)
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.0001)
    rng, pick = np.random.RandomState(seed), np.random.RandomState(seed + 1)
    per = width // len(demos)
    losses = []
    for _ in range(steps):
        x, y = select_batch(demos, rng.uniform(size=(len(demos), per)))
        idx = torch.as_tensor(pick.randint(len(anchor_y), size=width))
        optimizer.zero_grad(set_to_none=True)
        demo_loss = torch.nn.functional.mse_loss(actor(x, deterministic=True), y)
        states = {k: v[idx] for k, v in anchor_x.items()}  # torch_obs gives a dict of tensors
        anchor_loss = torch.nn.functional.mse_loss(actor(states, deterministic=True), anchor_y[idx])
        (demo_loss + anchor_loss).backward()
        optimizer.step()
        losses.append((float(demo_loss.detach()), float(anchor_loss.detach())))
    actor.eval()
    return actor, losses


def build(collection, out, protocol):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    policy = published()
    log = json.loads((collection / "collection.json").read_text())
    assert log["completed"] and log["shift"] == SHIFT and len(log["accepted"]) == 4
    base = {k: v.clone() for k, v in policy.actor.state_dict().items()}
    initial = policy.make_actor()
    initial.load_state_dict(base, strict=True)
    makers = (lambda seed: shifted(seed, **SHIFTS[SHIFT]), rollout.World)
    anchor_x = torch_obs(visited(policy, ANCHOR_SEEDS, makers))
    with torch.inference_mode():
        anchor_y = policy.actor(anchor_x, deterministic=True).clone()
    x_shift = torch_obs(visited(policy, SIZE_SEEDS, makers[:1]))
    x_plain = torch_obs(visited(policy, SIZE_SEEDS, makers[1:]))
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
    for steps in SIZES:
        correct = []
        runs = [(f"correct_{steps}_{i}", [d], d, seed) for i, seed, d, _ in demos]
        runs += [(f"shuffle_{steps}_{i}", [w], d, seed) for i, seed, d, w in demos]
        runs += [(f"pooled_{steps}", [d for _, _, d, _ in demos], None, None),
                 (f"pooledshuffle_{steps}", [w for _, _, _, w in demos], None, None)]
        for name, data, true, seed in runs:
            actor, losses = fit_anchored(policy.make_actor, initial, data, anchor_x, anchor_y, steps)
            weights[name] = {k: v.clone() for k, v in actor.state_dict().items()}
            entry = {"steps": steps, "demonstration_seed": seed, "first_losses": losses[0], "last_losses": losses[-1]}
            if true is not None:
                entry["mse_on_true_demonstration"] = mse(actor, true)
            else:
                entry["mse_on_true_demonstrations"] = [mse(actor, d) for _, _, d, _ in demos]
            record[name] = entry
            if name.startswith("correct_"):
                correct.append(weights[name])
        target = float(np.mean([size(state) for state in correct]))
        layer_norm = {k: float(np.mean([float(torch.linalg.norm(state[k] - base[k])) for state in correct]))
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
        "completed": True, "shift": SHIFT, "where": where(), "sources": sources(protocol), "sizes": list(SIZES),
        "demonstrations": log["accepted"], "collection_sha256": digest(collection / "collection.json"),
        "anchor_states": int(len(anchor_y)), "arms": record, "actor_digests": hashes,
        "trained_sha256": digest(out / "actors.pt"),
    })


def evaluate(directory, prior, first, count, out, protocol):
    setup_cpu()
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    policy = published()
    receipt = json.loads((directory / "fit.json").read_text())
    assert receipt["completed"] and receipt["sources"] == sources(protocol)
    assert digest(directory / "actors.pt") == receipt["trained_sha256"]
    weights = torch.load(directory / "actors.pt", map_location="cpu", weights_only=True)
    earlier = {}
    for path in prior.glob("shard_*/per_seed.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            earlier[row["seed"]] = row
    names = [*weights, "published_repeat"]
    rows = []
    for seed in range(first, first + count):
        row = {"seed": seed}
        for label, make in (("shifted", lambda: shifted(seed, **SHIFTS[SHIFT])), ("training_range", lambda: rollout.World(seed))):
            episodes = {}
            for arm in names:
                policy.actor.load_state_dict(weights[arm.removesuffix("_repeat")], strict=True)
                with make() as world:
                    summary = rollout.episode(world, policy_action(policy))[0]
                episodes[arm] = {k: summary[k] for k in ("initial_sha256", "trajectory_sha256", "success", "held",
                                                         "final_distance", "goal_height", "maximum_cube_height")}
            assert len({e["initial_sha256"] for e in episodes.values()}) == 1
            assert episodes["published"] == episodes["published_repeat"]
            assert episodes["published"] == earlier[seed][label]["published"]
            row[label] = episodes
        rows.append(row)
    path = out / "per_seed.jsonl"
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(out / "report.json", {
        "completed": True, "where": where(), "seconds": time.monotonic() - started, "first_seed": first,
        "n_starts": len(rows), "arms": names, "fit_sha256": digest(directory / "fit.json"),
        "per_seed_sha256": digest(path), "protocol_sha256": digest(Path(protocol)),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    make = modes.add_parser("build")
    make.add_argument("--collection", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--protocol", required=True)
    test = modes.add_parser("evaluate")
    test.add_argument("--fit", type=Path, required=True)
    test.add_argument("--prior-eval", type=Path, required=True)
    test.add_argument("--first", type=int, required=True)
    test.add_argument("--count", type=int, required=True)
    test.add_argument("--out", type=Path, required=True)
    test.add_argument("--protocol", required=True)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.collection, args.out, args.protocol)
    else:
        evaluate(args.fit, args.prior_eval, args.first, args.count, args.out, args.protocol)


if __name__ == "__main__":
    main()
