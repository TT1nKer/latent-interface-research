import itertools
import unittest
from fractions import Fraction

from analyze_human_temporal_replan import ATOM, admissible, possible_atoms
from analyze_human_temporal_transfer import random_group_probability
from human_reward_world import GOAL, HOME, REWARDS, STARTS, best_route, next_cell, reward_menu, tile
from human_temporal_data import NEVER, Rule, observation
from human_temporal_worlds import ACCEPTED, ORDERS, PERMS, belief


class TransferChecks(unittest.TestCase):
    def test_ties_and_absent_order_predecessor(self):
        rule=Rule((),(),((0,1),))
        self.assertTrue(rule.accepts((0,0,1,2,NEVER,NEVER)))
        self.assertFalse(rule.accepts((0,0,1,2,NEVER,NEVER),strict=True))
        self.assertTrue(rule.accepts((NEVER,)*6))
        self.assertFalse(rule.accepts((NEVER,)*6,strong=True))
        self.assertFalse(rule.accepts((NEVER,1,2,3,NEVER,NEVER)))
        self.assertEqual(observation((0,0,1,2,NEVER,1))[0].bit_count(),2)

    def test_integer_policy_matches_joint_fraction_posterior(self):
        evidence=(observation((0,0,1,2,NEVER,1)),observation((3,0,1,2,NEVER,NEVER)))
        weights=[]
        for order,forbid in itertools.product(ORDERS,range(4)):
            w=Fraction(1)
            for linearizations,contact in evidence:
                w *= (Fraction((linearizations&order).bit_count(),order.bit_count() * 2**(2-forbid.bit_count()))
                      if not forbid&contact else 0)
            weights.append(w)
        scores=[sum(w for i,w in enumerate(weights) if w and mask&(1<<i)) for mask in ACCEPTED]
        prior=belief(evidence)
        self.assertEqual(prior.surviving,sum(1<<i for i,w in enumerate(weights) if w))
        tiers=tuple(sum(1<<i for i,n in enumerate(scores) if n==v) for v in sorted(set(scores),reverse=True))
        self.assertEqual(tiers,prior.tiers)
        plausible=possible_atoms(evidence[0])&possible_atoms(evidence[1])
        for old in range(len(ATOM)):
            allowed=admissible(prior.surviving,plausible,old)
            self.assertTrue(allowed & (1<<old))

    def test_matched_random_switch_without_replacement(self):
        selections=list(itertools.combinations(range(5),2))
        expected=sum(0 in p and 1 not in p and 2 not in p for p in selections)/len(selections)
        self.assertEqual(random_group_probability(5,2,1,2),expected)

    def test_native_reward_readout_with_independent_bellman_recursion(self):
        cells=(*STARTS,HOME)
        for i,reward in enumerate(REWARDS):
            values={s:1000 for s in cells}
            values[GOAL]=0
            for _ in range(len(cells)):
                prev=dict(values)
                for s in cells:
                    dests=[next_cell(s,a) for a in "<>^v"]
                    values[s]=min(prev[n]+(reward["opc".index(tile(n))] if tile(n) in "opc" else 0) for n in dests)
            for s in cells:
                self.assertEqual(best_route(s,reward)[1],values[s])
                self.assertTrue(any(mask & (1<<i) for mask,path in reward_menu(s)))


if __name__=="__main__":
    unittest.main()
