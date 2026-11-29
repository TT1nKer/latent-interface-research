"""Search alternate routes and assess transfer when demonstrations can be incorrect."""

import argparse
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from human_temporal_data import DEFAULT_DATA, MODES, NEVER, PERMS, observation, read_archive
from human_temporal_worlds import ACCEPTED, Menu, belief, grid_routes, outcome_truth, true_rule_bit


EDGES = tuple(itertools.permutations(range(4), 2))
ATOM = tuple(sum(1 << j for j,(a,b) in enumerate(EDGES) if p.index(a)<p.index(b))
             | ((3 & ~contact) << 12) for p,contact in itertools.product(PERMS,range(4)))
POLICIES = ("always", "two_plan", "search", "atomic_ranking", "one_good_search", "admissible_oracle")


@lru_cache(None)
def possible_atoms(obs):
    variations, contact = obs
    order_part = 0
    for j in range(24):
        if variations & (1<<j):
            order_part |= ATOM[j*4] & 4095
    return order_part | ((3 & ~contact) << 12)


@lru_cache(None)
def admissible(surviving, plausible_atoms, old):
    preserve = plausible_atoms & ATOM[old]
    mask = sum(1<<j for j, atoms in enumerate(ATOM) if atoms & preserve == preserve)
    exact = sum(1<<j for j, accepts in enumerate(ACCEPTED)
                if not (ACCEPTED[old] & surviving & ~accepts))
    assert mask == exact and mask & (1<<old)
    return mask


def rank_atoms(plausible):
    scores = {}
    for j, aa in enumerate(ATOM):
        k=(aa & plausible).bit_count()
        scores[k]=scores.get(k,0) | (1<<j)
    return tuple(scores[k] for k in sorted(scores,reverse=True))


class Replan:
    def __init__(self):
        self.menus = tuple(grid_routes(i)[0][0] for i in range(11300000,11300256))

    @lru_cache(None)
    def plans(self, obs):
        return tuple(m.choose(belief(obs).tiers) for m in self.menus)

    @lru_cache(None)
    def evaluate(self, first, second, rule):
        both = tuple(sorted((first,second)))
        proposed, old = self.plans(both), self.plans((first,))
        joint = belief(both)
        either = belief((first,)).surviving | belief((second,)).surviving
        joint_atoms = possible_atoms(first) & possible_atoms(second)
        either_atoms = possible_atoms(first) | possible_atoms(second)
        simple = rank_atoms(joint_atoms)
        truth = outcome_truth(rule)
        good = sum(1<<i for i,x in enumerate(truth) if x)
        counter = Counter({"pairs":1,"maps":len(self.menus),"initial":sum(truth[i] for i in old),
                    "true_excluded_by_both":int(not joint.surviving & true_rule_bit(rule)),
                    "true_excluded_by_either":int(not either & true_rule_bit(rule))})
        for x,y,menu in zip(old,proposed,self.menus):
            jointly = admissible(joint.surviving,joint_atoms,x) & menu.feasible
            robust = admissible(either,either_atoms,x) & menu.feasible
            assert robust & jointly == robust
            restricted = Menu(jointly,menu.by_cost)
            two = y if jointly & (1<<y) else x
            best = restricted.choose(joint.tiers)
            substitute = best != x and two == x and x != y
            counter["alternative_used_after_veto"] += substitute
            counter["alternative_rescued_after_veto"] += substitute and not truth[x] and truth[best]
            counter["alternative_lost_after_veto"] += substitute and truth[x] and not truth[best]
            results=(truth[y],truth[two],truth[best],truth[restricted.choose(simple)],
                     truth[Menu(robust,menu.by_cost).choose(joint.tiers)], bool(jointly & good))
            for label, ok in zip(POLICIES,results):
                counter[label+"_gains"] += ok and not truth[x]
                counter[label+"_losses"] += truth[x] and not ok
        return counter


def summarize(c):
    value=dict(c)
    n=c["maps"]
    value["success"]={"freeze":c["initial"]/n}
    value["success"].update({label:(c["initial"]+c[label+"_gains"]-c[label+"_losses"])/n for label in POLICIES})
    return value


def analyze(exp,trials,rules):
    totals={}
    for g,rule in rules.items():
        inputs = {}
        n_missing = 0
        for a,b in itertools.permutations(range(1,6),2):
            for mode,t in itertools.product(MODES,range(9)):
                first,other,own=(trials[g,p,mode,i][0] for p,i in ((a,t),(b,t+1),(a,t+1)))
                if NEVER in first[:4] or NEVER in other[:4]:
                    n_missing += 1
                    continue
                va,vb=rule.accepts(first),rule.accepts(other)
                strata=["blind", "both_valid" if va and vb else "both_invalid" if not va and not vb
                        else "only_first_valid" if va else "only_second_valid"]
                if va and vb and rule.accepts(own):
                    strata.append("matched_clean")
                pair=(observation(first),observation(other))
                for s in strata:
                    inputs.setdefault(s,Counter())[pair] += 1
        by_stratum={}
        for s,inputs_s in inputs.items():
            counts=Counter()
            for (first,second),freq in inputs_s.items():
                for key,val in exp.evaluate(first,second,rule).items():
                    counts[key]+=freq*val
            by_stratum[s]=summarize(counts)
        assert by_stratum["blind"]["pairs"]+n_missing==540
        totals[g]={"missing_color":n_missing,"strata":by_stratum}
    macro={}
    for s in ("matched_clean","blind"):
        records=[rec["strata"][s] for rec in totals.values()]
        macro[s]={k:sum(r["success"][k] for r in records)/4 for k in ("freeze",*POLICIES)}
    clean=macro["matched_clean"]
    losses=sum(r["strata"]["matched_clean"]["search_losses"] for r in totals.values())
    gate=(clean["search"]>=clean["two_plan"]+.01 and clean["search"]>=clean["always"]
          and clean["search"]>=clean["atomic_ranking"]+.005 and losses==0)
    return {"by_instruction":totals,"macro_four_instructions":macro,"extra_planning_gate":gate}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    trials,truth=read_archive(args.data)
    exp=Replan()
    result={name:analyze(exp,trials,rules) for name,rules in truth.items()}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
