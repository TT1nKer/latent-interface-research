"""Scripted pick-and-place demonstrator for PandaPickAndPlace-v1.

NumPy only, so the phase logic can be unit-tested without a simulator.
STATUS 2026-12-06: written from the environment source, never run in PyBullet.
Whether it produces eligible demonstrations is decided by the registered
collection stage, not by this file.

Source read on 2026-12-06 (panda-gym tag v1.1.1,
https://github.com/qgallouedec/panda-gym/tree/v1.1.1/panda_gym):
  envs/robots/panda.py  set_action: hand displacement target = action[:3] * 0.05 m,
                        finger-width target = width + action[3] * 0.2 m,
                        neutral joints close the fingers at reset (width 0).
                        get_obs: hand position (0:3), hand velocity (3:6), finger width (6).
  envs/tasks/pick_and_place.py  cube edge 0.04 m resting at z = 0.02 m, success when the
                        cube centre is strictly within 0.05 m of the goal, goal height up
                        to 0.2 m above rest and on the table with probability 0.3.
"""
import numpy as np

CUBE = 0.04
REST_Z = CUBE / 2
STEP = 0.05          # metres of commanded hand motion per unit action
HOVER = 0.08         # approach height above the cube centre
CLEARANCE = 0.03     # minimum carry height above the resting height
LOST = 0.035         # hand-to-cube distance that means the grasp was lost


def _capped(vector, cap):
    action = np.clip(np.asarray(vector, dtype=float) / STEP, -1, 1)
    norm = np.linalg.norm(action)
    return action * min(1.0, cap / max(norm, 1e-8))


class PickPlaceTeacher:
    """Open above the cube, descend, close, lift clear, carry, then servo the cube to the goal."""

    def __init__(self):
        self.phase = "above"
        self.count = 0
        self.regrasps = 0
        self.phases = []

    def _go(self, phase):
        self.phase = phase
        self.count = 0

    def __call__(self, obs):
        robot = np.asarray(obs["observation"], dtype=float)
        hand, width = robot[:3], float(robot[6])
        cube = np.asarray(obs["achieved_goal"], dtype=float)
        goal = np.asarray(obs["desired_goal"], dtype=float)
        carry_z = max(goal[2], REST_Z + CLEARANCE)

        if self.phase in ("lift", "carry", "place") and np.linalg.norm(cube - hand) > LOST:
            self.regrasps += 1
            self._go("above")
        if self.phase == "close" and self.count >= 3:
            if CUBE / 2 < width < CUBE + 0.01:
                self._go("lift")
            elif width <= CUBE / 2 or self.count >= 8:
                self.regrasps += 1
                self._go("above")
        if self.phase == "above":
            target = cube + np.array([0, 0, HOVER])
            if np.linalg.norm(target - hand) < 0.015 and width > 0.06:
                self._go("descend")
        if self.phase == "descend" and np.linalg.norm(cube - hand) < 0.008:
            self._go("close")
        if self.phase == "lift" and cube[2] >= min(carry_z, REST_Z + 0.015) - 0.002:
            self._go("carry")
        if self.phase == "carry" and np.linalg.norm(goal[:2] - cube[:2]) < 0.012:
            self._go("place")

        if self.phase == "above":
            move, grip = _capped(cube + np.array([0, 0, HOVER]) - hand, 1.0), 1.0
        elif self.phase == "descend":
            move, grip = _capped(cube - hand, 0.8), 1.0
        elif self.phase == "close":
            move, grip = _capped(cube - hand, 0.3), -1.0
        elif self.phase == "lift":
            move, grip = _capped([0, 0, carry_z - cube[2]], 0.6), -1.0
        elif self.phase == "carry":
            move, grip = _capped(np.r_[goal[:2], carry_z] - cube, 0.8), -1.0
        else:
            move, grip = _capped(0.6 * (goal - cube), 0.5), -1.0
        self.phases.append(self.phase)
        self.count += 1
        return np.r_[move, grip].astype(np.float32)
