"""Logic test of the scripted teacher on an idealised kinematic stand-in.

This is NOT a physics check. The stand-in has no contacts, friction, inertia or
inverse kinematics. It only shows that the phase machine terminates inside the
50-step horizon and never emits an out-of-range action. Physical validity is
established solely by the registered collection stage in PyBullet.
"""
import unittest

import numpy as np

from pick_place_teacher import CUBE, REST_Z, PickPlaceTeacher


class Stand:
    def __init__(self, rng, tracking):
        self.tracking = tracking
        self.hand = np.array([0.038, 0.0, 0.197])   # reset pose seen in the archived PandaPush observations
        self.width = 0.0                            # neutral joints start with closed fingers
        self.cube = np.r_[rng.uniform(-0.15, 0.15, 2), REST_Z]
        height = 0.0 if rng.random_sample() < 0.3 else rng.uniform(0, 0.2)
        self.goal = np.r_[rng.uniform(-0.15, 0.15, 2), REST_Z + height]
        self.offset = None

    def obs(self):
        return {"observation": np.r_[self.hand, np.zeros(3), self.width, self.cube, np.zeros(9), 0.0],
                "achieved_goal": self.cube.copy(), "desired_goal": self.goal.copy()}

    def step(self, action):
        assert action.shape == (4,) and action.dtype == np.float32
        assert np.isfinite(action).all() and np.abs(action).max() <= 1.000001
        self.hand = self.hand + self.tracking * 0.05 * action[:3]
        self.hand[2] = max(self.hand[2], 0.0)
        width = float(np.clip(self.width + self.tracking * 0.2 * action[3], 0, 0.08))
        if self.offset is not None:
            if action[3] > 0 and width > CUBE + 0.005:
                self.offset = None
            else:
                width = CUBE
        elif width <= CUBE < self.width and np.linalg.norm(self.hand - self.cube) < 0.012:
            self.offset, width = self.cube - self.hand, CUBE
        self.width = width
        if self.offset is None:
            self.cube[2] = REST_Z
        else:
            self.cube = self.hand + self.offset
            self.cube[2] = max(self.cube[2], REST_Z)


def run(seed, tracking):
    stand, teacher = Stand(np.random.RandomState(seed), tracking), PickPlaceTeacher()
    distances = []
    for _ in range(50):
        stand.step(teacher(stand.obs()))
        distances.append(np.linalg.norm(stand.cube - stand.goal))
    return np.array(distances), teacher


class TeacherLogic(unittest.TestCase):
    def test_reaches_and_holds_the_goal_inside_the_horizon(self):
        for tracking in (1.0, 0.7):
            for seed in range(300):
                distance, teacher = run(seed, tracking)
                self.assertTrue((distance[-5:] < 0.05).all(), (tracking, seed, distance[-1]))
                self.assertEqual(teacher.regrasps, 0)
                self.assertEqual(teacher.phases[-1], "place")

    def test_phase_order_and_opening_before_descent(self):
        _, teacher = run(0, 0.7)
        order = [p for i, p in enumerate(teacher.phases) if i == 0 or p != teacher.phases[i-1]]
        self.assertEqual(order, ["above", "descend", "close", "lift", "carry", "place"])

    def test_empty_grasp_returns_to_the_approach(self):
        teacher = PickPlaceTeacher()
        teacher.phase, teacher.count = "close", 3
        obs = {"observation": np.r_[0, 0, 0.02, 0, 0, 0, 0.001, np.zeros(13)],
               "achieved_goal": np.array([0, 0, 0.02]), "desired_goal": np.array([0.1, 0, 0.1])}
        action = teacher(obs)
        self.assertEqual((teacher.phase, teacher.regrasps), ("above", 1))
        self.assertEqual(action[3], 1)


if __name__ == "__main__":
    unittest.main()
