"""Regression tests for the grounded task checker and the information boundary."""
from itertools import product
import os
from pathlib import Path
import random
import unittest

from analyze_blocks_repair_execution import Demo, act, infer, partial_worlds
from blocks_repair_world import Problem, TABLE, load_environment, on_relations, plan, read_scene, render, rollout, trajectory


class ObservationTest(unittest.TestCase):
    def test_rgb_and_column_shuffle(self):
        state = (TABLE, 0, TABLE, 2, 3)
        images = [render(state, i) for i in range(12)]
        self.assertGreater(len({i.tobytes() for i in images}), 1)
        for img in images:
            self.assertEqual(read_scene(img),state)

    def test_path_and_endpoint_evidence_differ_without_gold(self):
        goal = frozenset({(1,0),(3,2)})
        demo = Demo(goal,goal,frozenset({(1,0)}),"fixture",2)
        self.assertEqual(infer([demo],"first_last"),(dict(goal),frozenset()))
        self.assertEqual(infer([demo],"path"),(dict(goal),frozenset({(3,2)})))
        state = (TABLE,)*4
        self.assertEqual(act("path",infer([demo],"path"),state,state)[:2],[("pick-up",3),("stack",3,2)])


class PhysicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ.get("BLOCKS_REPAIR_INPUT")
        if not root:
            raise unittest.SkipTest("Set BLOCKS_REPAIR_INPUT to the official PDDL input directory")
        cls.domain, _ = load_environment(Path(root))

    def test_every_four_block_start_and_seeded_targets(self):
        states=[]
        for state in product(range(-1,4), repeat=4):
            non_table=[x for x in state if x!=TABLE]
            if len(set(non_table))!=len(non_table):
                continue
            valid=True
            for i in range(4):
                seen=set()
                while i!=TABLE and i not in seen:
                    seen.add(i)
                    i=state[i]
                valid &= i==TABLE
            if valid:
                states.append(state)
        self.assertEqual(len(states),73)
        rng=random.Random(35)
        for start in states:
            for target in rng.sample(states,8):
                for goal in (dict(enumerate(target)),dict(on_relations(target))):
                    end = trajectory(self.domain,start,plan(start,goal))[-1]
                    self.assertTrue(all(end[x]==y for x,y in goal.items()))

    def test_matched_forks_have_feasible_individual_and_infeasible_joint_goal(self):
        p = Problem("fixture-8",(TABLE,)*8,tuple(range(8)))
        goals,_,prefix,worlds=partial_worlds(self.domain,p)
        for world in worlds:
            for goal in goals:
                self.assertTrue(rollout(self.domain,world,plan(world,goal),goal,[2])[2]["success"])
        union=goals[0]|goals[1]
        self.assertFalse(rollout(self.domain,worlds[-1],plan(worlds[-1],union),union,[2])[2]["success"])
        self.assertEqual(worlds[0],prefix[-1])

    def test_invalid_command_has_no_effect_and_spends_budget(self):
        s=(TABLE,TABLE,TABLE)
        bad=[("unstack",0,1),("stack",0,1),("pick-up",0),("stack",0,1)]
        out=rollout(self.domain,s,bad,{0:1},[1,2])
        self.assertEqual(out[1],dict(success=False,primitives=2,illegal=2))
        self.assertEqual(out[2],dict(success=True,primitives=4,illegal=2))
