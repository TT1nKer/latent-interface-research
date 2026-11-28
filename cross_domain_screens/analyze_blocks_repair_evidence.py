"""Explain the observed ceiling and charge the physical preparation of a reset demonstration."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from analyze_blocks_repair_execution import act, collect_support, infer, partial_worlds
from blocks_repair_world import TABLE, load_environment, observe, on_relations, plan, render, rollout, trajectory


def raw_rgb_digest(domain, starts, goal):
    signature = sha256()
    for layout, start in enumerate(starts):
        states = trajectory(domain,start,plan(start,goal))
        signature.update(len(states).to_bytes(4))
        for s in states:
            image = render(s,layout)
            signature.update(image.width.to_bytes(4))
            signature.update(image.height.to_bytes(4))
            signature.update(image.tobytes())
    return signature.digest()


def analyze(source, detail):
    records = [json.loads(line) for line in detail.read_text().splitlines()]
    panel = {r["name"]:r for r in records if r["panel"] == "partial"}
    domain, problems = load_environment(source)
    collision = Counter()
    identical_rgb = 0
    costs = []
    for p in problems:
        if p.name not in panel:
            continue
        row = panel[p.name]
        goals, starts, prefix, worlds = partial_worlds(domain, p)
        a, b, c, d, *_ = p.chain
        jointly_preinstalled = all(s[a] == b and s[c] == d for s in starts[:4])
        assert jointly_preinstalled == row["same_four_passive_trajectories"]
        if jointly_preinstalled:
            if raw_rgb_digest(domain,starts[:4],goals[0]) != raw_rgb_digest(domain,starts[:4],goals[1]):
                raise ValueError("The putative collision differs in the raw RGB observations")
            identical_rgb += 1
        shared_needs = (goals[0] | goals[1]).items() - on_relations(worlds[-1])
        assert len(shared_needs) == 3
        pair_wins = sum(all(f["first_last"]["2"]["success"] for f in g["branches"].values()) for g in row["goals"])
        collision[jointly_preinstalled, pair_wins] += 1
        flat = (TABLE,)*len(p.start)
        teardown = plan(starts[3],dict(enumerate(flat)))
        assert trajectory(domain,starts[3],teardown)[-1] == flat
        preparation = len(teardown)//2
        assert preparation == len(on_relations(starts[3]))
        checkpoint = observe(prefix[-1],108)
        for goal, original in zip(goals,row["goals"],strict=True):
            bank = collect_support(domain,starts,goal)
            limit = original["teachers"]["reset"] + preparation
            k = 0
            total = 0
            for demo in bank:
                if total+demo.moves > limit:
                    break
                total += demo.moves
                k += 1
            assert k >= 3
            stats = dict(preparation=preparation, reset_with_setup=limit,
                         ordinary_four=sum(s.moves for s in bank[:4]), budget_unused=limit-total)
            for name, count in (("within",k),("one_extra",min(k+1,len(bank)))):
                evidence = infer(bank[:count],"first_last")
                reached = []
                for world in worlds:
                    commands = act("first_last",evidence,checkpoint,observe(world,109))
                    reached.append(rollout(domain,world,commands,goal,[2])[2]["success"])
                stats[name+"_success"] = all(reached)
                stats[name+"_moves"] = sum(s.moves for s in bank[:count])
                stats[name+"_demos"] = count
            costs.append(stats)
    return dict(input_rollout_sha256=sha256(detail.read_bytes()).hexdigest(), templates=len(panel), tasks=len(costs),
                evidence_groups=[dict(identical_observed_support=identical,both_tasks_solved_count=wins,templates=n)
                                 for (identical,wins),n in sorted(collision.items())],
                exact_rgb_collision_templates=identical_rgb,
                cost_means={k:mean(r[k] for r in costs) for k in costs[0] if not k.endswith("success")},
                passive_first_last_all_four_within_reset_cost=sum(r["within_success"] for r in costs),
                passive_first_last_all_four_one_more_demo=sum(r["one_extra_success"] for r in costs),
                note="Descriptive check after scoring. Preparing the fourth reset demonstration starts from its paired passive start. "
                "One legal relocation per non-table block is necessary and sufficient to clear it. The same first three demos are used. "
                "Within-budget counts whole passive demonstrations. The one-extra comparator may exceed that budget.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("rollouts",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    report = analyze(args.source,args.rollouts)
    with args.out.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
