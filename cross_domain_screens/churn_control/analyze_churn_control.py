"""Score the registered no-demonstration control from per-start records (churn_control_20261206.json)."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panda_push"))
from analyze_paired_panda import file_sha  # noqa: E402
from analyze_panda_susceptibility import top_k_multiplicities  # noqa: E402

DEMOS = ["pilot_1", "pilot_2", "target_1", "target_2", "target_3", "target_4"]
TARGETS = DEMOS[2:]
FAMILIES = {"noise_fn": [f"noise_fn_{j}" for j in range(1, 5)], "noise_small": ["noise_small_1", "noise_small_2"],
            "noise_w": ["noise_w_1", "noise_w_2"], "shuffle": ["shuffle_1", "shuffle_2"]}
CONTROLS = [name for family in FAMILIES.values() for name in family]
SHARDS = {"push": 8, "pick_place": 24}
THRESHOLD = 0.05


def settling_step(distance):
    if distance[-1] >= THRESHOLD:
        return None
    outside = np.flatnonzero(distance >= THRESHOLD)
    return int(outside[-1] + 1) if len(outside) else 0


def read(task, prior, control, fit_path):
    """Merge the earlier demonstration arms with the control arms, start by start."""
    fit_sha = file_sha(fit_path)
    merged = []
    for shard in range(SHARDS[task]):
        part = control / f"shard_{shard}"
        report = json.loads((part / "report.json").read_text())
        assert report["completed"] and report["task"] == task and report["fit_sha256"] == fit_sha
        assert file_sha(part / "per_seed.jsonl") == report["per_seed_sha256"]
        new = [json.loads(s) for s in (part / "per_seed.jsonl").read_text().splitlines()]
        old = [json.loads(s) for s in (prior / f"shard_{shard}" / "per_seed.jsonl").read_text().splitlines()]
        with np.load(prior / f"shard_{shard}" / "trajectories.npz", allow_pickle=False) as data:
            index = data["arms"].tolist().index("published")
            obs = data["obs"][:, index]
            distance = np.linalg.norm(obs[:, :, :3] - obs[:, :, 3:6], axis=2)
            assert data["seed"].tolist() == [r["seed"] for r in old] == [r["seed"] for r in new]
        for i, (a, b) in enumerate(zip(old, new)):
            assert a["initial_sha256"] == b["initial_sha256"]
            assert a["arms"]["published"]["trajectory_sha256"] == b["arms"]["published"]["trajectory_sha256"]
            assert b["arms"]["published"] == b["arms"]["published_repeat"]
            arms = {name: a["arms"][name]["success"] for name in ["published", *DEMOS]}
            arms.update({name: b["arms"][name]["success"] for name in CONTROLS})
            merged.append({"seed": a["seed"], "success": arms, "settling_step": settling_step(distance[i]),
                           "final_distance": a["arms"]["published"]["final_distance"]})
    return merged


def pooled_lift(joint, count, n, pairs):
    expected = sum(count[a] * count[b] for a, b in pairs) / n if n else 0
    return sum(joint[a, b] for a, b in pairs) / expected if expected else float("nan")


def score(rows, draws=10000, seed=20261207):
    rows = sorted(rows, key=lambda r: r["seed"])
    names = DEMOS + CONTROLS
    position = {name: i for i, name in enumerate(names)}
    ok = np.array([r["success"]["published"] for r in rows])
    fail = np.array([[not r["success"][name] for name in names] for r in rows])
    lost = (fail & ok[:, None]).astype(float)
    rescued = (~fail & ~ok[:, None]).astype(float)
    seeds = np.array([r["seed"] for r in rows])
    final = np.array([r["final_distance"] for r in rows])
    settle = np.array([r["settling_step"] if r["success"]["published"] else -1 for r in rows])
    solved = np.flatnonzero(ok)
    by_settling = solved[np.lexsort((seeds[solved], -final[solved], -settle[solved]))]
    idx = lambda group: [position[name] for name in group]  # noqa: E731
    demo, noise = idx(DEMOS), idx(FAMILIES["noise_fn"])
    pairs = {"demo_demo": list(itertools.combinations(demo, 2)),
             "noise_fn_demo": list(itertools.product(noise, demo)),
             "noise_fn_noise_fn": list(itertools.combinations(noise, 2)),
             **{f"{family}_demo": list(itertools.product(idx(members), demo))
                for family, members in FAMILIES.items() if family != "noise_fn"}}
    target_positive = lost[:, idx(TARGETS)].any(axis=1)
    flag_noise = lost[:, noise[:2]].any(axis=1)
    flag_pilot = lost[:, demo[:2]].any(axis=1)

    def statistics(w):
        n, failures = float(w[ok].sum()), float(w[~ok].sum())
        count = w @ lost
        joint = lost.T @ (lost * w[:, None])
        loss_rate, rescue_rate = count / n, (w @ rescued) / failures if failures else np.zeros(len(names))
        lifts = {key: pooled_lift(joint, count, n, value) for key, value in pairs.items()}
        k = int(w[flag_noise].sum())
        chosen = top_k_multiplicities(w[by_settling].astype(int), k)
        noise_hits = float(w[flag_noise & target_positive].sum())
        settling_hits = float(chosen[target_positive[by_settling]].sum())
        return {"n": n, "loss_rate": loss_rate, "rescue_rate": rescue_rate, "lifts": lifts,
                "rho_loss": loss_rate[noise].mean() / loss_rate[demo].mean() if loss_rate[demo].mean() else float("nan"),
                "rho_rescue": (rescue_rate[noise].mean() / rescue_rate[demo].mean()
                               if rescue_rate[demo].mean() else float("nan")),
                "R": lifts["noise_fn_demo"] / lifts["demo_demo"] if lifts["demo_demo"] else float("nan"),
                "k": k, "noise_hits": noise_hits, "settling_hits": settling_hits,
                "screen_difference": 1000 * (noise_hits - settling_hits) / n if n else 0.0}

    observed = statistics(np.ones(len(rows)))
    rng = np.random.RandomState(seed)
    keys = ("rho_loss", "rho_rescue", "R", "screen_difference")
    samples = np.empty((draws, len(keys)))
    for b in range(draws):
        w = np.bincount(rng.randint(len(rows), size=len(rows)), minlength=len(rows)).astype(float)
        drawn = statistics(w)
        samples[b] = [drawn[key] for key in keys]
    interval = {key: np.nanquantile(samples[:, i], [0.025, 0.975]).tolist() for i, key in enumerate(keys)}

    counts = lost.sum(axis=0).astype(int)
    if counts[demo].min() < 10:
        label = "insufficient_events"
    elif observed["rho_loss"] < 0.25:
        label = "noise_inert"
    elif interval["R"][0] >= 0.5:
        label = "generic_fragility"
    elif interval["R"][1] < 0.5:
        label = "demonstration_specific"
    else:
        label = "indeterminate"

    def jaccard(group_a, group_b):
        values = [(lost[:, a] * lost[:, b]).sum() / max(1, np.maximum(lost[:, a], lost[:, b]).sum())
                  for a in group_a for b in group_b if a != b]
        return float(np.mean(values))

    n = int(ok.sum())
    k_pilot = int(flag_pilot.sum())
    return {
        "starts": len(rows), "eligible": n, "baseline_failures": int((~ok).sum()), "label": label,
        "magnitude": {"rho_loss": observed["rho_loss"], "rho_loss_95": interval["rho_loss"],
                      "rho_rescue": observed["rho_rescue"], "rho_rescue_95": interval["rho_rescue"]},
        "location": {"R": observed["R"], "R_95": interval["R"], "lift": observed["lifts"],
                     "jaccard": {"demo_demo": jaccard(demo, demo), "noise_fn_demo": jaccard(noise, demo),
                                 "noise_fn_noise_fn": jaccard(noise, noise),
                                 **{f"{family}_demo": jaccard(idx(members), demo)
                                    for family, members in FAMILIES.items() if family != "noise_fn"}}},
        "screen": {"noise_flags": observed["k"], "target_positive": int(target_positive.sum()),
                   "noise_captured": int(observed["noise_hits"]), "settling_captured": int(observed["settling_hits"]),
                   "noise_minus_settling_per_1000": observed["screen_difference"],
                   "noise_minus_settling_95": interval["screen_difference"],
                   "pilot_flags": k_pilot, "pilot_captured": int((flag_pilot & target_positive).sum()),
                   "captured_by_noise_and_pilot": int((flag_noise & flag_pilot & target_positive).sum())},
        "arms": {name: {"losses": int(counts[position[name]]), "rescues": int(rescued[:, position[name]].sum())}
                 for name in names},
        "starts_by_number_of_arms_lost": {
            "demonstration_updates": np.bincount(lost[ok][:, demo].sum(axis=1).astype(int), minlength=7).tolist(),
            "noise_fn": np.bincount(lost[ok][:, noise].sum(axis=1).astype(int), minlength=5).tolist(),
            "lost_under_some_noise_fn_given_number_of_demonstration_losses": [
                float(lost[ok][lost[ok][:, demo].sum(axis=1) == c][:, noise].any(axis=1).mean())
                if (lost[ok][:, demo].sum(axis=1) == c).any() else None for c in range(7)]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SHARDS)
    parser.add_argument("prior_eval", type=Path)
    parser.add_argument("control_eval", type=Path)
    parser.add_argument("control_fit", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit = json.loads(args.control_fit.read_text())
    assert fit["completed"] and fit["task"] == args.task
    rows = read(args.task, args.prior_eval, args.control_eval, args.control_fit)
    result = {"task": args.task, "fit_sha256": file_sha(args.control_fit),
              "target_function_size": fit["target_function_size"],
              "function_size": {**{k: v["function_size"] for k, v in fit["demonstration"].items()},
                                **{k: v["function_size"] for k, v in fit["control"].items()}},
              "norm_ratio": {**{k: v["norm_ratio"] for k, v in fit["demonstration"].items()},
                             **{k: v["norm_ratio"] for k, v in fit["control"].items()}},
              **score(rows)}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
