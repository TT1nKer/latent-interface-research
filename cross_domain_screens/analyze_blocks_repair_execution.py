"""Execute native and paired partial-goal repairs with unsegmented RGB demonstrations."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

from blocks_repair_world import (
    TABLE, fingerprint, load_environment, observe, on_relations, plan, rollout, trajectory, transfer,
)

PROTOCOL = Path(__file__).with_name("blocks_repair_execution_20261128.json")
BASELINES = ("one_end", "four_ends", "first_last", "stale", "restore")
FAULTS = ("intact", "undo_a", "undo_b", "undo_both")
BUDGETS = (2, 4)


@dataclass(frozen=True)
class Demo:
    end: frozenset
    start: frozenset
    always: frozenset
    digest: str
    moves: int


def demonstration(states, layout):
    views = [observe(s, layout) for s in states]
    edges = [on_relations(s) for s in views]
    digest = sha256(json.dumps(views, separators=(",", ":")).encode()).hexdigest()
    return Demo(edges[-1], edges[0], frozenset.intersection(*edges), digest, len(views)-1)


def infer(demos, rule):
    if not demos:
        raise ValueError("A successful support demonstration is required")
    if rule == "one_end":
        return dict(demos[0].end), frozenset()
    common = frozenset.intersection(*(d.end for d in demos))
    if rule == "first_last":
        priority = common - frozenset.intersection(*(d.start for d in demos))
    elif rule == "path":
        priority = common - frozenset.intersection(*(d.always for d in demos))
    else:
        priority = frozenset()
    return dict(common), priority


def act(rule, evidence, before, now):
    """All inputs are decoded images or summaries of decoded support images."""
    goal, priority = evidence
    pending = frozenset((x,y) for x,y in goal.items() if before[x] != y)
    if rule == "stale":
        return plan(before, goal, priority, pending)
    if rule == "restore":
        return plan(now, dict(enumerate(before))) + plan(before, goal, priority, pending)
    return plan(now, goal, priority, pending)


def undo(domain, state, contacts):
    commands = []
    for x, y in contacts:
        if state[x] != y or x in state:
            raise ValueError("The intervention must move a clear, installed block")
        commands.extend(transfer(x, y, TABLE))
    return trajectory(domain, state, commands)[-1]


def native_episode(domain, problem):
    target = problem.goal
    states = trajectory(domain, problem.start, plan(problem.start, target))
    support = demonstration(states, 0)
    if support.end != frozenset(target.items()):
        raise ValueError("The official single-tower goal differs from the observed terminal links")
    evidence = infer([support], "one_end")
    made, candidates = set(), []
    for t in range(1, len(states)-1):
        current = on_relations(states[t])
        made.update(current-on_relations(states[t-1]))
        free = [(x,y) for x,y in current & made & support.end if x not in states[t]]
        if free and not support.end <= current:
            candidates.append((abs(2*t-(len(states)-1)), t, min(free)))
    if not candidates:
        return dict(name=problem.name, eligible=False, moves=support.moves)
    _, t, contact = min(candidates)
    physical = states[t]
    before = observe(physical, 1)
    damage = undo(domain, physical, [contact])
    assert on_relations(damage) == on_relations(physical)-{contact}
    budget = 2*len(physical)+2
    row = {}
    for label, world in (("intact", physical), ("undone", damage)):
        now = observe(world, 2)
        row[label] = {}
        for name in ("stale", "restore", "one_end"):
            commands = act(name, evidence, before, now)
            row[label][name] = rollout(domain, world, commands, target, (budget,))[budget]
    return dict(name=problem.name, eligible=True, demonstration_moves=support.moves, fork=t, branches=row)


def partial_worlds(domain, problem):
    a, b, c, d, *backbone = problem.chain
    common = dict(zip(backbone, backbone[1:]))
    contacts = ((a,b), (c,d))
    flat = (TABLE,)*len(problem.start)
    # A reachable shared prefix first makes both candidate contacts.
    partial = {**dict(contacts), **dict(zip(backbone[1:], backbone[2:]))}
    prefix = trajectory(domain, flat, plan(flat, partial))
    checkpoint = prefix[-1]
    assert on_relations(checkpoint) == frozenset(partial.items())
    worlds = [checkpoint, undo(domain, checkpoint, contacts[:1]), undo(domain, checkpoint, contacts[1:]),
              undo(domain, checkpoint, contacts)]
    union = frozenset(common.items()) | frozenset(contacts)
    assert len(union-on_relations(worlds[-1])) == 3
    assert len(plan(worlds[-1], dict(union))) == 6
    starts = []
    rng = random.Random(int.from_bytes(fingerprint(f"blocks-repair-starts|{problem.name}")))
    for _ in range(12):
        initial = list(flat)
        for x,y in contacts:
            if rng.random() < 0.75:
                initial[x] = y
        for x,y in common.items():
            if rng.random() < 0.5:
                initial[x] = y
        starts.append(tuple(initial))
    tasks = [{**common, x:y} for x,y in contacts]
    return tasks, starts, prefix, worlds


def collect_support(domain, starts, goal):
    return [demonstration(trajectory(domain, s, plan(s, goal)), i) for i,s in enumerate(starts)]


def task_rollouts(domain, supports, swapped_reset, target, before, worlds):
    passive, reset = supports[:12], [*supports[:3], supports[12]]
    reset_moves = sum(d.moves for d in reset)
    k, teaching_moves = 0, 0
    for d in passive:
        if teaching_moves + d.moves > reset_moves:
            break
        k += 1
        teaching_moves += d.moves
    assert k >= 3
    evidence = {m: infer(passive[:4], m) for m in (*BASELINES, "path")}
    evidence.update(reset=infer(reset, "four_ends"), passive_budget=infer(passive[:k], "four_ends"),
                    swapped_reset=infer(swapped_reset, "four_ends"))
    results = {}
    for fault, physical in zip(FAULTS, worlds, strict=True):
        now = observe(physical, 109)
        results[fault] = {m: rollout(domain, physical, act(m, e, before, now), target, BUDGETS)
                          for m,e in evidence.items()}
    return dict(teachers=dict(passive4=sum(d.moves for d in passive[:4]), reset=reset_moves,
                              matched_moves=teaching_moves, matched_number=k), branches=results)


def partial_episode(domain, problem):
    goals, starts, prefix, worlds = partial_worlds(domain, problem)
    flat = (TABLE,)*len(problem.start)
    observations = [observe(s, 108) for s in prefix]
    assert observations[-1] == worlds[0]
    banks = [collect_support(domain, [*starts, flat], g) for g in goals]
    rows = []
    for side in (0, 1):
        other = banks[1-side]
        rows.append(task_rollouts(domain, banks[side], [*other[:3], other[12]], goals[side], observations[-1], worlds))
    identical = all(d1.digest == d2.digest for d1, d2 in zip(banks[0][:4], banks[1][:4]))
    return dict(name=problem.name, objects=len(problem.start), same_four_passive_trajectories=identical,
                common_prefix_transfers=len(prefix)-1, goals=rows)


def summarize_native(rows):
    eligible = [r["branches"] for r in rows if r["eligible"]]
    methods = ("stale", "restore", "one_end")
    scores = {}
    for m in methods:
        scores[m] = dict(both=sum(all(b[s][m]["success"] for s in b) for b in eligible),
                         by_branch={s:sum(b[s][m]["success"] for b in eligible) for s in ("intact","undone")},
                         mean_primitives={s:mean(b[s][m]["primitives"] for b in eligible) for s in ("intact","undone")})
    return dict(attempted=len(rows), eligible=len(eligible), excluded=[r["name"] for r in rows if not r["eligible"]],
                scores=scores)


def joint(goal, method, budget):
    return int(all(goal["branches"][s][method][budget]["success"] for s in FAULTS))


def percentile(sorted_vals, q):
    i = (len(sorted_vals)-1)*q
    lo = int(i)
    return sorted_vals[lo] + (i-lo)*(sorted_vals[min(lo+1, len(sorted_vals)-1)]-sorted_vals[lo])


def summarize_partial(rows):
    goals = [g for r in rows for g in r["goals"]]
    methods = tuple(goals[0]["branches"]["intact"])
    by_budget = {}
    for budget in BUDGETS:
        scores = {}
        for m in methods:
            scored = [g["branches"][s][m][budget] for g in goals for s in FAULTS]
            scores[m] = dict(all_four=sum(joint(g,m,budget) for g in goals),
                             successes={s:sum(g["branches"][s][m][budget]["success"] for g in goals) for s in FAULTS},
                             mean_primitives=mean(x["primitives"] for x in scored),
                             illegal_primitives=sum(x["illegal"] for x in scored))
        by_budget[budget] = scores
    contributions = [[mean(joint(g,"path",2)-joint(g,m,2) for g in r["goals"]) for m in BASELINES] for r in rows]
    n = len(rows)
    diff = min(map(mean, zip(*contributions)))
    rng = random.Random(20261128)
    draws = sorted(min(map(sum,zip(*(contributions[rng.randrange(n)] for _ in range(n)))))/n for _ in range(5000))
    lo, hi = percentile(draws, .025), percentile(draws, .975)
    relaxed_diff = (by_budget[4]["path"]["all_four"]-max(by_budget[4][m]["all_four"] for m in BASELINES))/len(goals)
    collisions = sum(r["same_four_passive_trajectories"] for r in rows)
    teacher = {k:mean(g["teachers"][k] for g in goals) for k in goals[0]["teachers"]}
    return dict(templates=n, tasks=len(goals), branches_per_task=len(FAULTS), by_budget=by_budget,
                templates_with_identical_passive_support=collisions,
                passive_all_four_upper_bound_from_collisions=1-collisions/(2*n),
                teacher_means=teacher, mean_budget_matched_demo_counts=dict(Counter(g["teachers"]["matched_number"] for g in goals)),
                primary=dict(gain_over_strongest=diff, paired_template_bootstrap95=[lo,hi],
                             relaxed_gain_over_strongest=relaxed_diff,
                             keep_trajectory_specific_rule=n>=60 and diff>=.05 and lo>0 and relaxed_diff>=-.02))


def main(source, out, detail):
    if out.exists() or detail.exists():
        raise FileExistsError("Use new result paths")
    domain, problems = load_environment(source)
    native = [native_episode(domain,p) for p in problems]
    partial = [partial_episode(domain,p) for p in problems if len(p.start)>=8]
    with detail.open("x") as f:
        for panel, rows in (("native",native), ("partial",partial)):
            for row in rows:
                f.write(json.dumps(dict(panel=panel,**row),separators=(",",":"))+"\n")
    summary = dict(protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                   source_manifest_sha256=sha256((source/"manifest.json").read_bytes()).hexdigest(),
                   detail_sha256=sha256(detail.read_bytes()).hexdigest(),native=summarize_native(native),
                   partial=summarize_partial(partial))
    with out.open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(summary["partial"]["primary"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--detail",type=Path,required=True)
    a=cli.parse_args()
    main(a.source,a.out,a.detail)
