"""Choose a fourth demonstration setup from three observed start/end pairs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from analyze_blocks_repair_execution import act, collect_support, demonstration, infer, partial_worlds
from blocks_repair_world import (
    TABLE, fingerprint, load_environment, observe, on_relations, plan, rollout, trajectory, transfer,
)


PROTOCOL = Path(__file__).with_name("active_demo_edits_20261128.json")


def unstack(domain, state, block):
    if state[block] == TABLE or block in state:
        raise ValueError("Preparation attempted to unstack a blocked or loose block")
    return trajectory(domain, state, transfer(block, state[block], TABLE))[-1]


def removable(state):
    occupied = set(state)
    return [x for x, support in enumerate(state) if support != TABLE and x not in occupied]


def hides_uncertain_link(state, block, uncertain):
    while state[block] != TABLE:
        if (block, state[block]) in uncertain:
            return True
        block = state[block]
    return False


def prepare(domain, start, first_three):
    common_end = frozenset.intersection(*(demo.end for demo in first_three))
    common_start = frozenset.intersection(*(demo.start for demo in first_three))
    uncertain = common_end & common_start
    selected = start
    count = 0
    while True:
        choices = [x for x in removable(selected) if hides_uncertain_link(selected, x, uncertain)]
        if not choices:
            break
        selected = unstack(domain, selected, min(choices))
        count += 1

    blind = start
    for _ in range(count):
        block = min(removable(blind), key=lambda x: fingerprint(f"blind-top|{x}|{blind[x]}"))
        blind = unstack(domain, blind, block)

    tops = start
    top_blocks = removable(tops)
    for block in top_blocks:
        tops = unstack(domain, tops, block)

    flat = (TABLE,) * len(start)
    clear_plan = plan(start, dict(enumerate(flat)))
    cleared = trajectory(domain, start, clear_plan)[-1]
    if cleared != flat or len(clear_plan) != 2 * len(on_relations(start)):
        raise ValueError("Could not reproduce the full physical reset")
    return {
        "skip": (None, 0),
        "unchanged": (start, 0),
        "clear_all": (cleared, len(clear_plan) // 2),
        "clear_tops": (tops, len(top_blocks)),
        "blind_equal_edits": (blind, count),
        "selected_links": (selected, count),
    }


def run_task(domain, starts, goal, checkpoint, worlds):
    first_three = collect_support(domain, starts[:3], goal)
    base_cost = sum(demo.moves for demo in first_three)
    preparations = prepare(domain, observe(starts[3], 3), first_three)
    results = {}
    for method, (start, setup) in preparations.items():
        bank = list(first_three)
        fourth_cost = 0
        if start is not None:
            expert_states = trajectory(domain, start, plan(start, goal))
            fourth = demonstration(expert_states, 3)
            bank.append(fourth)
            fourth_cost = fourth.moves
        evidence = infer(bank, "first_last")
        successes = []
        for world in worlds:
            commands = act("first_last", evidence, checkpoint, observe(world, 109))
            outcome = rollout(domain, world, commands, goal, [2])[2]
            if outcome["illegal"]:
                raise ValueError("Illegal primitive in downstream execution")
            successes.append(outcome["success"])
        results[method] = {
            "prepare": setup, "fourth_demo": fourth_cost, "initial_three": base_cost,
            "total": base_cost + setup + fourth_cost, "branches": successes,
        }
    return results


def summarize(rows):
    result = {}
    for method in rows[0]["methods"]:
        values = [row["methods"][method] for row in rows]
        result[method] = {
            "all_four": sum(all(v["branches"]) for v in values),
            "branch_successes": [sum(v["branches"][i] for v in values) for i in range(4)],
            "mean_preparation": mean(v["prepare"] for v in values),
            "mean_fourth_demo": mean(v["fourth_demo"] for v in values),
            "mean_total_transfers": mean(v["total"] for v in values),
        }
    selected = result["selected_links"]
    full = result["clear_all"]
    delta = 1 - selected["mean_total_transfers"] / full["mean_total_transfers"]
    paired = Counter()
    for row in rows:
        active = all(row["methods"]["selected_links"]["branches"])
        blind = all(row["methods"]["blind_equal_edits"]["branches"])
        paired[f"selected_{int(active)}_blind_{int(blind)}"] += 1
    return {
        "templates": len({r["template"] for r in rows}), "tasks": len(rows),
        "methods": result, "selected_relative_cost_reduction": delta,
        "selected_vs_blind_paired": dict(sorted(paired.items())),
        "development_cost_gate": selected["all_four"] >= full["all_four"] - 1 and delta >= 0.05,
    }


def main(source, detail, output):
    if detail.exists() or output.exists():
        raise FileExistsError("Choose fresh output paths")
    domain, problems = load_environment(source)
    rows = []
    for problem in problems:
        if len(problem.start) < 8:
            continue
        goals, starts, prefix, worlds = partial_worlds(domain, problem)
        checkpoint = observe(prefix[-1], 108)
        for side, goal in enumerate(goals):
            methods = run_task(domain, starts, goal, checkpoint, worlds)
            rows.append({"template": problem.name, "side": side, "methods": methods})
    report = summarize(rows)
    if (report["templates"], report["tasks"]) != (90, 180):
        raise ValueError("Incomplete paired task set")
    with detail.open("x") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=stream)
    report["protocol_sha256"] = sha256(PROTOCOL.read_bytes()).hexdigest()
    report["detail_sha256"] = sha256(detail.read_bytes()).hexdigest()
    report["source_manifest_sha256"] = sha256((source / "manifest.json").read_bytes()).hexdigest()
    with output.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--detail", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.source, args.detail, args.out)
