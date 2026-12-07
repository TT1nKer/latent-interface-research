"""Anchored cloning on many shifted demonstrations. Registered in many_demonstrations_20261208.json."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pick_place_rollout as rollout
from anchored_teaching import SHIFT, ANCHOR_SEEDS, SIZE_SEEDS, fit_anchored, visited
from churn_control import where
from paired_panda_assets import digest
from paired_panda_fit import actor_digest, mse, write_json
from paired_panda_rollout import policy_action, setup_cpu, torch_obs
from pick_place_teacher import PickPlaceTeacher
from shifted_teaching import published
from shifted_world import SHIFTS, shifted

STEPS = 3072
SETS = {"16": 16, "64": 64}
SOURCES = ("many_demonstrations.py", "anchored_teaching.py", "shifted_teaching.py", "shifted_world.py",
           "churn_control.py", "pick_place_rollout.py", "pick_place_teacher.py", "paired_panda_fit.py",
           "paired_panda_rollout.py")


def sources(protocol):
    return {name: digest(Path(name)) for name in (*SOURCES, protocol)}


def collect(first, limit, out, protocol):
    """128 demonstrations: shifted starts where the teacher holds the goal and the published actor fails."""
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    policy = published()
    attempts, accepted, arrays = [], [], {}
    for seed in range(first, first + limit):
        with shifted(seed, **SHIFTS[SHIFT]) as world:
            learner = rollout.episode(world, policy_action(policy))[0]
        with shifted(seed, **SHIFTS[SHIFT]) as world:
            summary, data = rollout.episode(world, PickPlaceTeacher())
        ok = bool(summary["success"] and summary["held"] and not learner["success"])
        attempts.append({"seed": seed, "published_success": learner["success"], "teacher_success": summary["success"],
                         "teacher_held": summary["held"], "eligible": ok})
        if ok:
            accepted.append(seed)
            arrays[seed] = data
        if len(accepted) == 128:
            break
    np.savez_compressed(out / "demonstrations.npz", seeds=np.array(accepted),
                        obs=np.stack([arrays[s]["obs"] for s in accepted]),
                        action=np.stack([arrays[s]["action"] for s in accepted]))
    write_json(out / "collection.json", {"completed": len(accepted) == 128, "shift": SHIFT, "accepted": accepted,
                                         "where": where(), "sources": sources(protocol), "attempts": attempts,
                                         "demonstrations_sha256": digest(out / "demonstrations.npz")})
    assert len(accepted) == 128, f"only {len(accepted)} eligible demonstrations in {limit} seeds"


def combined(obs, action):
    """One transition table from several demonstrations: state t paired with action t."""
    return {"obs": np.concatenate([o[:-1] for o in obs]), "action": np.concatenate(list(action))}


def build(collection, out, protocol):
    setup_cpu()
    out.mkdir(parents=True, exist_ok=True)
    policy = published()
    log = json.loads((collection / "collection.json").read_text())
    assert log["completed"] and digest(collection / "demonstrations.npz") == log["demonstrations_sha256"]
    with np.load(collection / "demonstrations.npz", allow_pickle=False) as data:
        obs, action = data["obs"], data["action"]
    assert len(obs) == 128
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

    shuffled = np.stack([a[np.random.RandomState(303 + i).permutation(len(a))] for i, a in enumerate(action)])
    groups = {"A": np.arange(0, 64), "B": np.arange(64, 128)}
    weights, record = {"published": base}, {}
    for label, n in SETS.items():
        correct = []
        for g, idx in groups.items():
            idx = idx[:n]
            for kind, acts in (("correct", action), ("shuffle", shuffled)):
                actor, losses = fit_anchored(policy.make_actor, initial, [combined(obs[idx], acts[idx])],
                                             anchor_x, anchor_y, STEPS)
                name = f"{kind}_{label}_{g}"
                weights[name] = {k: v.clone() for k, v in actor.state_dict().items()}
                fits = [mse(actor, {"obs": obs[i], "action": action[i]}) for i in idx]
                record[name] = {"demonstrations": int(n), "group": g, "first_losses": losses[0],
                                "last_losses": losses[-1], "mean_mse_on_true_demonstrations": float(np.mean(fits))}
                if kind == "correct":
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
            name = f"noise_{label}_{j}"
            weights[name] = along((low + high) / 2)
            assert abs(size(weights[name]) / target - 1) < 0.01
            record[name] = {"c": (low + high) / 2, "target_function_size": target}
    hashes = {}
    for name, state in weights.items():
        record.setdefault(name, {}).update(function_size_shifted=size(state), function_size_training_range=size(state, x_plain))
        policy.actor.load_state_dict(state, strict=True)
        hashes[name] = actor_digest(policy.actor)
    assert len(set(hashes.values())) == len(weights)
    torch.save(weights, out / "actors.pt")
    write_json(out / "fit.json", {
        "completed": True, "shift": SHIFT, "where": where(), "sources": sources(protocol), "steps": STEPS,
        "collection_sha256": digest(collection / "collection.json"), "anchor_states": int(len(anchor_y)),
        "arms": record, "actor_digests": hashes, "trained_sha256": digest(out / "actors.pt"),
    })


def main():
    import anchored_teaching
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    c = modes.add_parser("collect")
    c.add_argument("--first", type=int, required=True)
    c.add_argument("--limit", type=int, required=True)
    b = modes.add_parser("build")
    b.add_argument("--collection", type=Path, required=True)
    e = modes.add_parser("evaluate")
    e.add_argument("--fit", type=Path, required=True)
    e.add_argument("--prior-eval", type=Path, required=True)
    e.add_argument("--first", type=int, required=True)
    e.add_argument("--count", type=int, required=True)
    for m in (c, b, e):
        m.add_argument("--out", type=Path, required=True)
        m.add_argument("--protocol", required=True)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.first, args.limit, args.out, args.protocol)
    elif args.stage == "build":
        build(args.collection, args.out, args.protocol)
    else:
        # The anchored run's evaluation loop, with this run's source list in the receipt check.
        anchored_teaching.sources = sources
        anchored_teaching.evaluate(args.fit, args.prior_eval, args.first, args.count, args.out, args.protocol)


if __name__ == "__main__":
    main()
