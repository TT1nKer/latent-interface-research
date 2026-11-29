"""Evaluate error-tolerant transfer on two highly distinct human demonstration archives."""

import argparse
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from analyze_human_temporal_replan import Replan
from human_reward_world import DEFAULT_HO, REWARDS, STARTS, read_ho, reward_menu
from human_temporal_data import DEFAULT_DATA, NEVER, MODES, observation, read_archive
from human_temporal_worlds import ACCEPTED, Menu, belief, true_rule_bit


METHODS=("always","one_of_two","two_of_three","three_of_three","vote","protected_oracle","shortest")


@lru_cache(None)
def admitted(old_mask,rules,masks):
    return sum(1<<j for j,acc in enumerate(masks) if not (old_mask & rules & ~acc))


class Rice:
    def __init__(self):
        self.engine=Replan()
        self.n=len(self.engine.menus)

    @staticmethod
    def info(evs):
        b=belief(tuple(sorted(evs)))
        return b.surviving,b.tiers

    @lru_cache(None)
    def first(self,e):
        return self.engine.plans((e,))

    def menu(self,i):
        return self.engine.menus[i],ACCEPTED


class Ho:
    def __init__(self):
        self.menus=[]
        for s in STARTS:
            routes=reward_menu(s)
            masks=tuple(rec[0] for rec in routes)
            buckets={}
            for i,(_,path) in enumerate(routes):
                buckets[len(path)]=buckets.get(len(path),0) | (1<<i)
            menu=Menu((1<<len(routes))-1,tuple(buckets[k] for k in sorted(buckets)))
            self.menus.append((menu,masks))
        self.n=len(self.menus)

    @staticmethod
    def info(evs):
        s=255
        for e in evs:
            s &= e
        return s,s

    @lru_cache(None)
    def first(self,e):
        return tuple(menu.choose(reward_tiers(e,masks)) for menu,masks in self.menus)

    def menu(self,i):
        return self.menus[i]


@lru_cache(None)
def reward_tiers(s,masks):
    scores={}
    for i,m in enumerate(masks):
        n=(m&s).bit_count()
        scores[n]=scores.get(n,0)|(1<<i)
    return tuple(scores[k] for k in sorted(scores,reverse=True))


class Transfer:
    def __init__(self,domain):
        self.domain=domain

    @lru_cache(maxsize=64)
    def policies(self,a,b,c):
        d=self.domain
        h1,h2,h3=(d.info((e,))[0] for e in (a,b,c))
        _,r2=d.info((a,b))
        three,r3=d.info((a,b,c))
        majority=(h1&h2)|(h1&h3)|(h2&h3)
        assert three and three & majority == three
        olds=[d.first(x) for x in (a,b,c)]
        result=[]
        for i in range(d.n):
            m,masks=d.menu(i)
            x,y,z=(plans[i] for plans in olds)
            old_mask=masks[x]
            ranks2=reward_tiers(r2,masks) if isinstance(r2,int) else r2
            ranks3=reward_tiers(r3,masks) if isinstance(r3,int) else r3
            safe=[]
            for rules,ranks in ((h1|h2,ranks2),(majority,ranks3),(three,ranks3)):
                choices=m.feasible & admitted(old_mask,rules,masks)
                safe.append((m.choose(ranks) if choices==m.feasible else Menu(choices,m.by_cost).choose(ranks),choices))
            choices=safe[1][1]
            oracle_mask=union_masks(choices,masks)
            vote=y if y==z else x
            shortest=m.choose((m.feasible,))
            actions=(m.choose(ranks3),safe[0][0],safe[1][0],safe[2][0],vote)
            result.append((old_mask, *(masks[j] for j in actions),oracle_mask,masks[shortest]))
        return tuple(result)

    @lru_cache(None)
    def score(self,a,b,c,truth):
        masks=[self.domain.info((e,))[0] for e in (a,b,c)]
        correct=sum(bool(m&truth) for m in masks)
        stats=Counter(pairs=1,decisions=self.domain.n)
        for row in self.policies(a,b,c):
            previous=bool(row[0]&truth)
            stats["initial"]+=previous
            for label,mask in zip(METHODS,row[1:]):
                now=bool(mask&truth)
                stats[label+"_gains"]+=now and not previous
                stats[label+"_losses"]+=previous and not now
        if correct>=2:
            assert stats["two_of_three_losses"]==0
        return correct,stats


@lru_cache(None)
def union_masks(choices,masks):
    out=0
    while choices:
        bit=choices & -choices
        out |= masks[bit.bit_length()-1]
        choices-=bit
    return out


def aggregate(evidence,scorer,truth):
    strata={}
    for (a,b,c),freq in evidence.items():
        correct,stat=scorer.score(a,b,c,truth)
        for label in ("all",f"correct_{correct}"):
            row=strata.setdefault(label,Counter())
            for k,v in stat.items():
                row[k]+=v*freq
    return strata


def summarize(row):
    scores={"freeze":row["initial"]/row["decisions"]}
    scores.update({k:(row["initial"]+row[k+"_gains"]-row[k+"_losses"])/row["decisions"] for k in METHODS})
    return {**row,"success":scores}


def domain_summary(groups):
    totals={}
    for row in groups:
        for stratum,vals in row["strata"].items():
            totals.setdefault(stratum,Counter()).update(vals)
    out_groups=[]
    for row in groups:
        out_groups.append({**row,"strata":{s:summarize(v) for s,v in row["strata"].items()}})
    all_scores=[g["strata"]["all"]["success"] for g in out_groups]
    macro={k:sum(r[k] for r in all_scores)/len(all_scores) for k in all_scores[0]}
    gross=totals["all"]
    loss=gross["two_of_three_losses"]/gross["initial"]
    passed=(macro["two_of_three"]-macro["freeze"]>=.01 and loss<=.01 and
            all(totals.get(f"correct_{i}",{}).get("two_of_three_losses",0)==0 for i in (2,3)))
    return {"groups":out_groups,"pooled":{s:summarize(v) for s,v in totals.items()},
            "macro":macro,"unfiltered_loss_per_initial":loss,"domain_gate":passed}


def rice(trials,rules,scorer):
    groups=[]
    for g,rule in rules.items():
        ev=Counter()
        for people in itertools.permutations(range(1,6),3):
            for m,t in itertools.product(MODES,range(8)):
                firsts=[trials[g,p,m,t+i][0] for i,p in enumerate(people)]
                if all(NEVER not in f[:4] for f in firsts):
                    ev[tuple(observation(f) for f in firsts)]+=1
        groups.append({"task":g,"scheduled":1440,"missing":1440-sum(ev.values()),
                       "strata":aggregate(ev,scorer,true_rule_bit(rule))})
    return domain_summary(groups)


def distinct_teachers(evidence):
    triples=Counter()
    for a,b,c in itertools.product(evidence,repeat=3):
        multiplicity=evidence[a]*(evidence[b]-(a==b))*(evidence[c]-(a==c)-(b==c))
        if multiplicity>0:
            triples[a,b,c]=multiplicity
    n=sum(evidence.values())
    assert sum(triples.values())==n*(n-1)*(n-2)
    return triples


def ho(rows,scorer):
    groups=[]
    for h,cond in itertools.product(range(8),("do","show")):
        evidence=Counter(v for (r,style,_),v in rows.items() if r==h and cond==style)
        ev=distinct_teachers(evidence)
        n=sum(evidence.values())
        groups.append({"reward":"".join("x" if x else "o" for x in REWARDS[h]),"style":cond,
                       "participants":n,"demonstrations_at_max_points":sum(nc for e,nc in evidence.items() if e & (1<<h)),
                       "scheduled":sum(ev.values()),"strata":aggregate(ev,scorer,1<<h)})
    result=domain_summary(groups)
    verified_optima=sum(any(mask & (1<<h) for mask in masks)
                        for _,masks in scorer.domain.menus for h in range(8))
    assert verified_optima==len(STARTS)*8
    result["known_reward_oracle"]={"optimal_complete_routes_found":verified_optima,
                                   "start_reward_conditions":len(STARTS)*8,"success":1.0}
    result["posthoc_leave_one_teacher_out"]=leave_one_teacher_out(rows,scorer)
    return result


def leave_one_teacher_out(rows,scorer):
    @lru_cache(None)
    def changes(h,counts):
        triples=distinct_teachers(dict(counts))
        sums=Counter()
        for (a,b,c),freq in triples.items():
            _,raw=scorer.score(a,b,c,1<<h)
            for k in ("two_of_three","vote"):
                sums[k]+=(raw[k+"_gains"]-raw[k+"_losses"])*freq
        n=sum(triples.values())*len(STARTS)
        return sums["two_of_three"]/n,sums["vote"]/n

    deltas=[]
    for omit in {k[2] for k in rows}:
        folds=[]
        for h,style in itertools.product(range(8),("do","show")):
            counts=Counter(v for (r,cond,p),v in rows.items() if r==h and cond==style and p!=omit)
            folds.append(changes(h,tuple(sorted(counts.items()))))
        deltas.append(tuple(sum(col)/len(col) for col in zip(*folds)))
    guard=[x for x,_ in deltas]
    return {"teachers":len(guard),"macro_guard_gain_range":[min(guard),max(guard)],
            "omissions_reaching_one_point":sum(x>=.01 for x in guard),
            "omissions_with_vote_gain_above_guard":sum(y>x for x,y in deltas)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rice-data",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--ho-data",type=Path,default=DEFAULT_HO)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    trials,truths=read_archive(args.rice_data)
    rice_scorer=Transfer(Rice())
    result={"rice":{name:rice(trials,rules,rice_scorer) for name,rules in truths.items()}}
    result["ho"]=ho(read_ho(args.ho_data),Transfer(Ho()))
    result["cross_domain_gate"]=all(v["domain_gate"] for v in (*result["rice"].values(),result["ho"]))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
