"""Score the registered shrinking-noise and scene-nudge arms (sensitivity_floor_20261207.json)."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panda_push"))
from analyze_paired_panda import file_sha  # noqa: E402
from analyze_churn_control import CONTROLS, DEMOS, SHARDS, pooled_lift  # noqa: E402

DIVISORS = (16, 256, 4096)
NUDGES = ["nudge_1e-6", "nudge_1e-5", "nudge_1e-4", "nudge_1e-3"]
NOISE = [f"noise_{j}_d{k}" for k in DIVISORS for j in (1, 2)]
FAMILIES = {**{f"noise_d{k}": [f"noise_1_d{k}", f"noise_2_d{k}"] for k in DIVISORS}, **{n: [n] for n in NUDGES}}
EARLIER = {"noise_fn": [f"noise_fn_{j}" for j in range(1, 5)], "noise_small": ["noise_small_1", "noise_small_2"],
           "noise_w": ["noise_w_1", "noise_w_2"], "shuffle": ["shuffle_1", "shuffle_2"]}


def records(directory, shards, fit_sha=None, task=None):
    rows = []
    for shard in range(shards):
        part = directory / f"shard_{shard}"
        report = json.loads((part / "report.json").read_text())
        assert report["completed"] and file_sha(part / "per_seed.jsonl") == report["per_seed_sha256"]
        if fit_sha is not None:
            assert report["fit_sha256"] == fit_sha and report["task"] == task
        rows.extend(json.loads(s) for s in (part / "per_seed.jsonl").read_text().splitlines())
    return {row["seed"]: row for row in rows}


def read(task, prior, control, floor, floor_fit):
    old, middle = records(prior, SHARDS[task]), records(control, SHARDS[task])
    new = records(floor, SHARDS[task], file_sha(floor_fit), task)
    assert sorted(old) == sorted(middle) == sorted(new)
    merged = []
    for seed in sorted(old):
        a, b, c = old[seed]["arms"], middle[seed]["arms"], new[seed]["arms"]
        reference = a["published"]["trajectory_sha256"]
        assert b["published"]["trajectory_sha256"] == c["published"]["trajectory_sha256"] == reference
        assert c["published"] == c["published_repeat"]
        success = {name: a[name]["success"] for name in ["published", *DEMOS]}
        success.update({name: b[name]["success"] for name in CONTROLS})
        success.update({name: c[name]["success"] for name in NOISE + NUDGES})
        merged.append({"seed": seed, "success": success})
    return merged


def score(rows, draws=10000, seed=20261208):
    families = {**EARLIER, **FAMILIES}
    names = DEMOS + [name for members in families.values() for name in members]
    position = {name: i for i, name in enumerate(names)}
    ok = np.array([r["success"]["published"] for r in rows])
    fail = np.array([[not r["success"][name] for name in names] for r in rows])
    lost = (fail & ok[:, None]).astype(float)
    rescued = (~fail & ~ok[:, None]).astype(float)
    demo = [position[name] for name in DEMOS]
    members = {family: [position[name] for name in group] for family, group in families.items()}
    demo_pairs = list(itertools.combinations(demo, 2))

    def statistics(w):
        n = float(w[ok].sum())
        count = w @ lost
        joint = lost.T @ (lost * w[:, None])
        base = pooled_lift(joint, count, n, demo_pairs)
        demo_rate = count[demo].mean()
        out = {}
        for family, group in members.items():
            lift = pooled_lift(joint, count, n, list(itertools.product(group, demo)))
            out[family] = (count[group].mean() / demo_rate if demo_rate else float("nan"),
                           lift / base if base else float("nan"), lift)
        return base, out

    base, observed = statistics(np.ones(len(rows)))
    rng = np.random.RandomState(seed)
    samples = np.empty((draws, len(members), 2))
    for b in range(draws):
        w = np.bincount(rng.randint(len(rows), size=len(rows)), minlength=len(rows)).astype(float)
        _, drawn = statistics(w)
        samples[b] = [drawn[family][:2] for family in members]
    counts = lost.sum(axis=0).astype(int)
    failures = int((~ok).sum())
    result = {}
    for i, (family, group) in enumerate(members.items()):
        rho, ratio, lift = observed[family]
        rho_interval = np.nanquantile(samples[:, i, 0], [0.025, 0.975]).tolist()
        ratio_interval = np.nanquantile(samples[:, i, 1], [0.025, 0.975]).tolist()
        if counts[group].max() < 10:
            reading = "inert"
        elif rho >= 0.5 and ratio_interval[0] >= 0.5:
            reading = "reproduces"
        else:
            reading = "weaker"
        jaccard = float(np.mean([(lost[:, a] * lost[:, b]).sum() / max(1, np.maximum(lost[:, a], lost[:, b]).sum())
                                 for a in group for b in demo]))
        result[family] = {"registered_here": family in FAMILIES, "reading": reading,
                          "losses": [int(counts[g]) for g in group],
                          "rescues": [int(rescued[:, g].sum()) for g in group],
                          "rho": rho, "rho_95": rho_interval, "R": None if np.isnan(ratio) else ratio,
                          "R_95": [None if np.isnan(v) else v for v in ratio_interval],
                          "lift_against_demonstrations": None if np.isnan(lift) else lift,
                          "jaccard_with_demonstrations": jaccard}
    any_demo = lost[:, demo].any(axis=1)
    union = {family: lost[:, group].any(axis=1) for family, group in members.items()}
    return {"starts": len(rows), "eligible": int(ok.sum()), "baseline_failures": failures,
            "demonstration_losses": [int(counts[d]) for d in demo],
            "demonstration_rescues": [int(rescued[:, d].sum()) for d in demo],
            "lift_demonstration_demonstration": base, "families": result,
            "lost_under_any_demonstration": int(any_demo.sum()),
            "share_of_family_losses_also_lost_under_some_demonstration": {
                family: float((flags & any_demo).sum() / flags.sum()) if flags.sum() else None
                for family, flags in union.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SHARDS)
    for name in ("prior_eval", "control_eval", "floor_eval", "floor_fit"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit = json.loads(args.floor_fit.read_text())
    assert fit["completed"] and fit["task"] == args.task
    rows = read(args.task, args.prior_eval, args.control_eval, args.floor_eval, args.floor_fit)
    result = {"task": args.task, "fit_sha256": file_sha(args.floor_fit),
              "target_function_size": fit["target_function_size"], "noise_arms": fit["noise"],
              "nudges_m": fit["nudges_m"], **score(rows)}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
