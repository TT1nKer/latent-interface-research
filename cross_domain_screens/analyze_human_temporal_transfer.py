"""Analyze cross-person positive demonstrations under the frozen 2026-11-29 protocol."""

import argparse
import itertools
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from human_temporal_data import DEFAULT_DATA, MANIFEST_SHA, MODES, native_analysis, observation, read_archive
from human_temporal_worlds import belief, grid_routes, outcome_truth, safe_switch, true_rule_bit


N_MAP = 128
BUDGETS = ("deadline", "unlimited", "fastest_only")
COUNTS = ("initial", "always_gain", "always_loss", "guard_gain", "guard_loss",
          "changed_plans", "adopted_changes", "random_gain_expected", "random_loss_expected",
          "before_all4", "always_all4", "guard_all4", "random_all4_expected", "oracle", "cost_only")


def rate(num, denom):
    return num/denom if denom else None


def metrics(raw):
    n = raw["pairs"] * N_MAP
    groups = n // 4
    initial = raw["initial"]
    return {
        "pairs":raw["pairs"], "decisions":n, "counts":{k:raw[k] for k in COUNTS},
        "freeze": initial/n, "always": (initial+raw["always_gain"]-raw["always_loss"])/n,
        "guard": (initial+raw["guard_gain"]-raw["guard_loss"])/n,
        "guard_over_freeze": (raw["guard_gain"]-raw["guard_loss"])/n,
        "always_loss_per_initial":rate(raw["always_loss"], initial),
        "guard_retained_gross_gains":rate(raw["guard_gain"],raw["always_gain"]),
        "adopted_fraction_of_changes":rate(raw["adopted_changes"],raw["changed_plans"]),
        "random":(initial+raw["random_gain_expected"]-raw["random_loss_expected"])/n,
        "cost_only":raw["cost_only"]/n, "oracle":raw["oracle"]/n,
        "freeze_all4":raw["before_all4"]/groups, "always_all4":raw["always_all4"]/groups,
        "guard_all4":raw["guard_all4"]/groups, "random_all4":raw["random_all4_expected"]/groups}


@lru_cache(None)
def random_group_probability(changed, adopted, must_take, must_keep):
    if must_take > adopted or must_keep > changed-adopted:
        return 0.
    return (math.perm(adopted, must_take) * math.perm(changed-adopted, must_keep)
            / math.perm(changed, must_take+must_keep))


class Experiment:
    def __init__(self):
        layouts = [grid_routes(seed) for seed in range(11290000, 11290000 + N_MAP)]
        self.menus = dict(zip(BUDGETS, zip(*(row[0] for row in layouts))))
        self.world_stats = {"maps": N_MAP, "independently_replayed_routes":sum(r[1] for r in layouts),
                            "unconstrained_fastest_range":[min(r[2] for r in layouts),max(r[2] for r in layouts)]}

    @lru_cache(None)
    def plans(self, obs, budget, uniform):
        tiers = belief(obs, uniform).tiers
        return tuple(m.choose(tiers) for m in self.menus[budget])

    @lru_cache(None)
    def oracle_cost(self, truth, budget):
        good = sum(1 << i for i, v in enumerate(truth) if v)
        menus = self.menus[budget]
        oracle = sum(bool(m.feasible & good) for m in menus)
        cost = sum(truth[m.choose(((1 << 96)-1,))] for m in menus)
        return oracle, cost

    @lru_cache(None)
    def pair(self, initial, additional, rule, budget, uniform):
        old = self.plans((initial,), budget, uniform)
        both = tuple(sorted((initial, additional)))
        new = self.plans(both, budget, uniform)
        surviving = belief(both, uniform).surviving
        assert surviving & true_rule_bit(rule)
        truth = outcome_truth(rule)
        oracle, cost = self.oracle_cost(truth, budget)
        old_truth = [truth[i] for i in old]
        new_truth = [truth[i] for i in new]
        guarded, changed, adopted = [], 0, 0
        for x, y in zip(old, new):
            switch = x != y and safe_switch(x,y,surviving)
            changed += x != y
            adopted += switch
            guarded.append(truth[y] if switch else truth[x])
        wins = sum(y and not x for x,y in zip(old_truth,new_truth))
        losses = sum(x and not y for x,y in zip(old_truth,new_truth))
        guard_wins = sum(y and not x for x,y in zip(old_truth,guarded))
        guard_losses = sum(x and not y for x,y in zip(old_truth,guarded))
        fraction = adopted/changed if changed else 0.
        random_groups = 0.
        for i in range(0, N_MAP, 4):
            block = list(zip(old_truth[i:i+4], new_truth[i:i+4]))
            if all(x or y for x,y in block):
                random_groups += random_group_probability(changed, adopted,
                    sum(y and not x for x,y in block), sum(x and not y for x,y in block))
        group_score = lambda seq: sum(all(seq[i:i+4]) for i in range(0,N_MAP,4))
        return Counter(dict(zip(COUNTS, (sum(old_truth), wins, losses, guard_wins, guard_losses,
            changed, adopted, fraction*wins, fraction*losses, group_score(old_truth),
            group_score(new_truth), group_score(guarded), random_groups, oracle, cost))), pairs=1)


def mean(rows, field):
    values = [r[field] for r in rows]
    return sum(values)/len(values)


def run_controlled(trials, rules, experiment):
    totals = {}
    coverage = {}
    for group, rule in rules.items():
        triplets = Counter()
        own_transitions = set()
        for a,b in itertools.permutations(range(1,6), 2):
            for mode,t in itertools.product(MODES, range(9)):
                first, within, other = (trials[group,p,mode,index][0] for p,index in
                                         ((a,t),(a,t+1),(b,t+1)))
                if not all(rule.accepts(x) for x in (first,within,other)):
                    continue
                own_transitions.add((a,mode,t))
                triplets[observation(first),observation(other),observation(within)] += 1
        coverage[group] = {"scheduled":540, "valid":sum(triplets.values()),
                           "unique_matched_within":len(own_transitions)}
        for uniform, budget in itertools.product((False,True), BUDGETS):
            name = ("uniform" if uniform else "bayes") + "_" + budget
            counts = {"cross":Counter(), "within":Counter()}
            for (initial, other, own), freq in triplets.items():
                for who,second in (("cross",other),("within",own)):
                    c = experiment.pair(initial,second,rule,budget,uniform)
                    for k,v in c.items():
                        counts[who][k] += freq*v
            totals.setdefault(name, {})[group] = {who:metrics(row) for who,row in counts.items()}
    decision = {}
    for name, by_group in totals.items():
        rows = [v["cross"] for v in by_group.values()]
        excess = [v["cross"]["always_loss_per_initial"]-v["within"]["always_loss_per_initial"]
                  for v in by_group.values()]
        gains = sum(r["counts"]["always_gain"] for r in rows)
        retained = rate(sum(r["counts"]["guard_gain"] for r in rows),gains)
        losses = sum(r["always_loss_per_initial"] >= .01 for r in rows)
        guard_losses = sum(r["counts"]["guard_loss"] for r in rows)
        lift = mean(rows,"guard_over_freeze")
        decision[name] = {
            "macro_all4_tasks": {k:mean(rows,k) for k in ("freeze","always","guard","random","cost_only",
                       "oracle","freeze_all4","always_all4","guard_all4","random_all4","guard_over_freeze")},
            "macro_tasks_1_to_3": {k:mean(rows[:3],k) for k in ("freeze","always","guard","random","oracle")},
            "tasks_regression_ge_1pct": losses,"guard_losses":guard_losses,
            "pooled_retained_gain":retained, "within_to_cross_excess_loss_by_task":excess,
            "person_specificity_3_of_4":sum(x>0 for x in excess)>=3,
            "fixed_guard_gate":bool(losses>=2 and guard_losses==0 and retained is not None and retained>=.5 and lift>=.02)}
    return {"triplets_by_task":coverage,"truth_eliminations":0,"by_task":totals,"comparison":decision}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    trials, truth=read_archive(args.data)
    experiment=Experiment()
    result={"source_manifest_sha256":MANIFEST_SHA,"worlds":experiment.world_stats,"native":{},"controlled":{}}
    for name, rules in truth.items():
        result["native"][name]=native_analysis(trials,rules,name=="file")
        result["controlled"][name]=run_controlled(trials,rules,experiment)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
