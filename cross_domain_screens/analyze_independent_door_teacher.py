"""Test inference about hidden tasks using the released BabyAI demonstration policy."""
import argparse
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import random

from minigrid.utils.baby_ai_bot import BabyAIBot, DisappearedBoxError

from analyze_active_door_edits import heldout_rooms, quantile
from native_door_queries import LOCATIONS, NativeEvaluator


PROTOCOL = Path(__file__).with_name("independent_door_teacher_20261128.json")
DECODERS = ("possible", "uniform_valid", "soft", "hard_ties", "hard_coordinate", "hard_fallback")


def demonstrate(evaluator, seed, turn, meaning):
    view = evaluator.start_episode(seed, turn, meaning)
    env = evaluator.env
    bot = BabyAIBot(env)
    previous = None
    for step in range(1, env.max_steps + 1):
        try:
            action = bot.replan(previous)
        except (AssertionError, DisappearedBoxError) as exc:
            return {"opened": None, "steps": step - 1, "status": type(exc).__name__}
        _, reward, terminated, truncated, _ = env.step(action)
        previous = action
        if terminated or truncated:
            if reward <= 0:
                return {"opened": None, "steps": step, "status": "native_failure_or_timeout"}
            opened = tuple(map(int, env.front_pos))
            if opened not in view.targets[meaning] or not env.grid.get(*opened).is_open:
                raise ValueError("Successful native demonstration ended at an invalid door")
            distance = len(view.routes[opened])
            shortest = min(len(view.routes[pos]) for pos in view.targets[meaning])
            return {"opened": opened, "steps": step, "status": "success", "excess_target_distance": distance - shortest}
    raise ValueError("Native timeout failed to terminate the demonstration")


def likelihood(view, meaning, observed, method):
    targets = view.targets[meaning]
    if observed not in targets:
        return 0
    if method == "possible":
        return 1
    if method == "uniform_valid":
        return Fraction(1, len(targets))
    distances = {pos: len(view.routes[pos]) for pos in targets}
    shortest = min(distances.values())
    closest = [pos for pos, dist in distances.items() if dist == shortest]
    if method == "hard_coordinate":
        return int(observed == min(closest))
    if method == "hard_ties":
        return Fraction(1, len(closest)) if observed in closest else 0
    if method == "soft":
        weights = {pos: Fraction(1, 2 ** (dist - shortest)) for pos, dist in distances.items()}
        return weights[observed] / sum(weights.values())
    raise ValueError(method)


def posterior(meanings, evidence, method):
    weights = dict.fromkeys(meanings, 1)
    rule = "hard_ties" if method == "hard_fallback" else method
    for view, observed in evidence:
        for meaning in meanings:
            weights[meaning] *= likelihood(view, meaning, observed, rule)
    if method == "hard_fallback" and not any(weights.values()):
        return posterior(meanings, evidence, "possible")
    return {h: weight for h, weight in weights.items() if weight}


def transfer(evaluator, seeds, meaning, weights):
    mask = 0
    if not weights:
        return mask
    for index, seed in enumerate(seeds):
        view = evaluator.view(seed)
        def rank(door):
            mass = sum(w for h, w in weights.items() if door in view.targets[h])
            return -mass, len(view.routes[door]), door
        target = min(view.colors, key=rank)
        if evaluator.run(seed, "original", meaning, target):
            mask |= 1 << index
    return mask


def check_family_certificate(original, reversed_view):
    pairs = 0
    for meaning, first_options in original.targets.items():
        for first in first_options:
            for second in reversed_view.targets[meaning]:
                if (first != second) != (meaning in LOCATIONS):
                    raise ValueError("Half-turn failed to separate goal families")
                pairs += 1
    return pairs


def run_group(index):
    seed = 31_280_000 + index
    evaluator = NativeEvaluator()
    try:
        source = evaluator.view(seed)
        reverse = evaluator.view(seed, "back")
        pairs = check_family_certificate(source, reverse)
        meanings = tuple(sorted(source.targets))
        rows = []
        for meaning in meanings:
            first = demonstrate(evaluator, seed, "original", meaning)
            second = demonstrate(evaluator, seed, "back", meaning)
            observations = [(source, first["opened"]), (reverse, second["opened"])]
            seeds = []
            if first["opened"] is not None:
                seeds = heldout_rooms(evaluator, index, source.colors[first["opened"]], first_seed=41_280_000)
            stages = {}
            for count in (1, 2):
                evidence = observations[:count]
                available = all(door is not None for _, door in evidence)
                results = {}
                for method in DECODERS:
                    weights = posterior(meanings, evidence, method) if available else {}
                    results[method] = {
                        "success_mask": transfer(evaluator, seeds, meaning, weights),
                        "truth_excluded": available and meaning not in weights,
                        "empty_on_successful_demos": available and not weights,
                    }
                stages[count] = results
            rows.append({
                "source_seed": seed, "goal": meaning, "first": first, "second": second,
                "test_seeds": seeds, "stages": stages,
            })
        return rows, pairs
    finally:
        evaluator.env.close()


def summarize(groups, pairs):
    rows = [r for group in groups for r in group]
    complete = [r for r in rows if all(r[s]["status"] == "success" for s in ("first", "second"))]
    totals = {}
    for stage in (1, 2):
        totals[stage] = {}
        for method in DECODERS:
            values = [row["stages"][stage][method] for row in rows]
            totals[stage][method] = {
                "all_four": sum(v["success_mask"] == 15 for v in values),
                "individual_rooms": sum(v["success_mask"].bit_count() for v in values),
                "truth_excluded": sum(v["truth_excluded"] for v in values),
                "empty_on_successful_demos": sum(v["empty_on_successful_demos"] for v in values),
            }
    paired = []
    for group in groups:
        scores = [r["stages"][2] for r in group]
        soft = sum(s["soft"]["success_mask"] == 15 for s in scores)
        fixed = sum(s["hard_fallback"]["success_mask"] == 15 for s in scores)
        paired.append(soft - fixed)
    n = len(rows)
    gain = sum(paired) / n
    rng = random.Random(20261128)
    draws = sorted(sum(rng.choices(paired, k=len(groups))) / n for _ in range(4000))
    lower, upper = quantile(draws, .025), quantile(draws, .975)
    excluded = totals[2]["hard_ties"]["truth_excluded"]
    incompatible_choices = sum(any(r[s]["excess_target_distance"] > 0 for s in ("first", "second")) for r in complete)
    if excluded != incompatible_choices:
        raise ValueError("Nearest-target elimination is inconsistent with realized target distances")
    silent = []
    for row in complete:
        hard = row["stages"][2]["hard_ties"]
        if hard["truth_excluded"] and not hard["empty_on_successful_demos"]:
            silent.append(row)
    newly_wrong = [r for r in silent if not r["stages"][1]["hard_ties"]["truth_excluded"]]
    paired_rooms = {}
    for row in newly_wrong:
        before = row["stages"][1]["hard_ties"]["success_mask"].bit_count()
        after = row["stages"][2]["hard_ties"]["success_mask"].bit_count()
        transition = f"{before}_to_{after}"
        paired_rooms[transition] = paired_rooms.get(transition, 0) + 1
    silent_diagnostic = {
        "rows_with_wrong_nonempty_set": len(silent),
        "truth_was_still_possible_after_one_demo": len(newly_wrong),
        "correct_heldout_rooms_before_and_after_on_those_rows": dict(sorted(paired_rooms.items())),
        "all_four_on_these_rows": {
            m: sum(r["stages"][2][m]["success_mask"] == 15 for r in silent)
            for m in ("hard_ties", "uniform_valid", "soft")
        },
    }
    return {
        "source_rooms": len(groups), "tasks": n, "both_demonstrations_completed": len(complete),
        "all_valid_target_pairs_checked": pairs,
        "observed_goal_family_correct": sum((r["first"]["opened"] != r["second"]["opened"]) ==
                                            (r["goal"] in LOCATIONS) for r in complete),
        "target_strictly_farther_in_at_least_one_valid_demo": incompatible_choices,
        "scores": totals,
        "posthoc_nonempty_wrong_explanations": silent_diagnostic,
        "primary": {
            "soft_minus_hard_with_fallback": gain, "paired_room_bootstrap95": [lower, upper],
            "hard_with_ties_excluded_truth_rate": excluded / n,
            "passes": len(complete) / n >= .95 and excluded / n >= .05 and gain >= .05 and lower > 0,
        },
    }


def main(detail, output):
    if detail.exists() or output.exists():
        raise FileExistsError("Choose fresh output paths")
    if version("minigrid") != "3.0.0" or version("gymnasium") != "1.1.1":
        raise ValueError("Install the registered simulator versions")
    groups, checked = [], 0
    for index in range(96):
        group, pairs = run_group(index)
        groups.append(group)
        checked += pairs
    summary = summarize(groups, checked)
    if summary["tasks"] != 768:
        raise ValueError("Incomplete balanced panel")
    with detail.open("x") as stream:
        for group in groups:
            for row in group:
                print(json.dumps(row, separators=(",", ":")), file=stream)
    summary["protocol_sha256"] = sha256(PROTOCOL.read_bytes()).hexdigest()
    summary["detail_sha256"] = sha256(detail.read_bytes()).hexdigest()
    summary["native_demonstrator_sha256"] = sha256(Path(inspect.getfile(BabyAIBot)).read_bytes()).hexdigest()
    summary["runtime"] = {pkg: version(pkg) for pkg in ("minigrid", "gymnasium", "numpy", "pygame")}
    with output.open("x") as stream:
        print(json.dumps(summary, indent=2, allow_nan=False), file=stream)
    print(json.dumps(summary["primary"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.detail, args.out)
