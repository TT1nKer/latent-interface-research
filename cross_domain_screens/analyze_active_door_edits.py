"""Evaluate task-conditioned teaching setups on unseen native BabyAI door layouts."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import mean

from native_door_queries import ENVIRONMENT, LOCATIONS, ORIENTATIONS, NativeEvaluator, choose_query


PROTOCOL = Path(__file__).with_name("active_demo_edits_20261128.json")
FIXED = ("no_query", *ORIENTATIONS)
METHODS = (*FIXED, "predicted_nearest", "set_valued")
STYLES = ("near", "far")


def heldout_rooms(evaluator, index, color, first_seed=21_280_000):
    start = first_seed + 1000 * index
    rooms = []
    for seed in range(start, start + 1000):
        if color in evaluator.view(seed).colors.values():
            rooms.append(seed)
            if len(rooms) == 4:
                return rooms
    raise ValueError("Four held-out rooms containing the witness color were unavailable")


def evaluate_beliefs(evaluator, seeds, meaning, beliefs):
    # Zero means abstention when an assumed expert leaves no compatible explanation.
    mask = 0
    if beliefs:
        for index, seed in enumerate(seeds):
            view = evaluator.view(seed)
            target = view.decide(beliefs)
            if evaluator.run(seed, "original", meaning, target):
                mask |= 1 << index
    return mask


def run_group(index):
    source_seed = 11_280_000 + index
    evaluator = NativeEvaluator()
    try:
        views = {turn: evaluator.view(source_seed, turn) for turn in ORIENTATIONS}
        original = views["original"]
        meanings = tuple(sorted(original.targets))
        rows = []
        for meaning in meanings:
            witness = original.expert_choice(meaning, "near")
            if not evaluator.run(source_seed, "original", meaning, witness):
                raise ValueError("Invalid first demonstration")
            beliefs = original.compatible(meanings, witness)
            choices = {mode: mode for mode in ORIENTATIONS}
            choices["no_query"] = None
            choices["predicted_nearest"] = choose_query(views, beliefs, assume_nearest=True)
            choices["set_valued"] = choose_query(views, beliefs)
            # The learner commits to all teaching choices before test rooms are generated.
            test_seeds = heldout_rooms(evaluator, index, original.colors[witness])
            row = {
                "source_seed": source_seed, "meaning": meaning, "first_door": witness,
                "first_actions": len(original.routes[witness]), "initial_candidates": beliefs,
                "test_seeds": test_seeds, "styles": {},
            }
            for style in STYLES:
                scores = {}
                for method in METHODS:
                    turn = choices[method]
                    compatible = assumed = beliefs
                    opened = None
                    setup = demo = 0
                    if turn is not None:
                        view = views[turn]
                        opened = view.expert_choice(meaning, style)
                        if not evaluator.run(source_seed, turn, meaning, opened):
                            raise ValueError("Invalid second demonstration")
                        compatible = view.compatible(beliefs, opened)
                        assumed = tuple(h for h in beliefs if view.expert_choice(h, "near") == opened)
                        setup = len(ORIENTATIONS[turn])
                        demo = len(view.routes[opened])
                    if meaning not in compatible:
                        raise ValueError("A valid demonstration ruled out the actual meaning")
                    scores[method] = {
                        "turn": turn, "opened": opened, "setup": setup, "demo": demo,
                        "compatible": compatible, "assuming_nearest": assumed,
                        "success_mask": evaluate_beliefs(evaluator, test_seeds, meaning, compatible),
                        "assuming_nearest_mask": evaluate_beliefs(evaluator, test_seeds, meaning, assumed),
                    }
                row["styles"][style] = scores
            rows.append(row)
        return rows, len(evaluator.receipts)
    finally:
        evaluator.env.close()


def summarize_method(rows, style, method):
    scores = [row["styles"][style][method] for row in rows]
    by_family = {}
    for family in ("color", "location"):
        selected = [score for row, score in zip(rows, scores, strict=True)
                    if (row["meaning"] in LOCATIONS) == (family == "location")]
        by_family[family] = sum(s["success_mask"] == 15 for s in selected)
    return {
        "all_four": sum(s["success_mask"] == 15 for s in scores),
        "individual_rooms": sum(s["success_mask"].bit_count() for s in scores),
        "single_remaining_meaning": sum(len(s["compatible"]) == 1 for s in scores),
        "all_four_by_goal_family": by_family,
        "mean_setup_turns": mean(s["setup"] for s in scores),
        "mean_second_demo_actions": mean(s["demo"] for s in scores),
        "mean_extra_cost": mean(s["setup"] + s["demo"] for s in scores),
        "chosen_setups": dict(sorted(Counter(s["turn"] or "no_query" for s in scores).items())),
        "assumed_nearest": {
            "truth_eliminated": sum(row["meaning"] not in score["assuming_nearest"]
                                    for row, score in zip(rows, scores, strict=True)),
            "empty": sum(not s["assuming_nearest"] for s in scores),
            "all_four": sum(s["assuming_nearest_mask"] == 15 for s in scores),
        },
    }


def quantile(values, q):
    index = (len(values) - 1) * q
    lo = int(index)
    return values[lo] + (index - lo) * (values[min(lo + 1, len(values) - 1)] - values[lo])


def primary_comparison(groups, style, scores):
    best = min(FIXED, key=lambda m: (-scores[m]["all_four"], scores[m]["mean_extra_cost"]))
    diffs = []
    for group in groups:
        wins = {m: sum(row["styles"][style][m]["success_mask"] == 15 for row in group)
                for m in ("set_valued", *FIXED)}
        diffs.append(tuple(wins["set_valued"] - wins[m] for m in FIXED))
    n = len(groups)
    total = sum(map(len, groups))
    gain = min(map(sum, zip(*diffs))) / total
    rng = random.Random(20261128)
    draws = []
    for _ in range(4000):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        draws.append(min(map(sum, zip(*sample))) / total)
    draws.sort()
    lower, upper = quantile(draws, .025), quantile(draws, .975)
    cost_difference = scores["set_valued"]["mean_extra_cost"] - scores[best]["mean_extra_cost"]
    return {
        "best_fixed": best, "gain": gain, "room_bootstrap95": [lower, upper],
        "mean_extra_cost_difference": cost_difference,
        "passes": gain >= .05 and lower > 0 and cost_difference <= 1,
    }


def main(detail, output):
    if detail.exists() or output.exists():
        raise FileExistsError("Choose fresh output paths")
    runtime = {pkg: version(pkg) for pkg in ("minigrid", "gymnasium", "numpy", "pygame")}
    if runtime["minigrid"] != "3.0.0" or runtime["gymnasium"] != "1.1.1":
        raise ValueError("Install the registered simulator versions")
    groups, physical_runs = [], 0
    for index in range(96):
        group, runs = run_group(index)
        groups.append(group)
        physical_runs += runs
    rows = [row for group in groups for row in group]
    if len(rows) != 768 or any(len({r["meaning"] for r in group}) != 8 for group in groups):
        raise ValueError("Incomplete room or hidden goal")
    scores, primary = {}, {}
    for style in STYLES:
        scores[style] = {m: summarize_method(rows, style, m) for m in METHODS}
        primary[style] = primary_comparison(groups, style, scores[style])
    with detail.open("x") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=stream)
    code = [Path(__file__), Path(__file__).with_name("native_door_queries.py")]
    report = {
        "environment": ENVIRONMENT, "runtime": runtime,
        "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
        "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in code},
        "detail_sha256": sha256(detail.read_bytes()).hexdigest(),
        "source_rooms": len(groups), "tasks": len(rows), "test_rooms_per_task": 4,
        "native_unique_executions": physical_runs,
        "mean_first_demo_actions": mean(row["first_actions"] for row in rows),
        "scores": scores, "primary": primary, "keep_training_branch": all(p["passes"] for p in primary.values()),
    }
    with output.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print(json.dumps(primary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.detail, args.out)
