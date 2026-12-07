"""PandaPickAndPlace-v1 starts moved outside the ranges the published actor was trained on.

The environment samples a start as usual, then the goal and the cube are moved by a fixed rule
before the snapshot that every arm restores. Training ranges in panda-gym 1.1.1
(panda_gym/envs/tasks/pick_and_place.py, read from the installed package on 2026-12-07):
goal x, y in [-0.15, 0.15], goal height above the cube's rest height in [0, 0.2] and exactly 0
with probability 0.3, cube x, y in [-0.15, 0.15].
"""
import numpy as np

import pick_place_rollout as rollout

REST = 0.02  # centre height of the 4 cm cube on the table
SHIFTS = {
    "none": {},
    "z_20_30": {"goal_z": (0.20, 0.30)},
    "z_25_35": {"goal_z": (0.25, 0.35)},
    "z_30_40": {"goal_z": (0.30, 0.40)},
    "goal_xy_1.5": {"goal_xy": 1.5},
    "goal_xy_2": {"goal_xy": 2.0},
    "cube_xy_1.5": {"cube_xy": 1.5},
    "cube_xy_2": {"cube_xy": 2.0},
    "both_xy_1.5": {"goal_xy": 1.5, "cube_xy": 1.5},
}


def shifted(seed, goal_z=None, goal_xy=1.0, cube_xy=1.0):
    """goal_z: (low, high) in metres above rest, the seed's own draw mapped linearly from [0, 0.2];
    a goal drawn on the table is first given the height of the seed's lateral goal offset rule below.
    goal_xy, cube_xy: factors applied to the sampled lateral offsets."""
    world = rollout.World(seed)
    sim, task = world.base.sim, world.base.task
    goal = np.array(task.goal, dtype=float)
    cube = np.array(sim.get_base_position("object"), dtype=float)
    goal[:2] *= goal_xy
    cube[:2] *= cube_xy
    if goal_z is not None:
        fraction = (goal[2] - REST) / 0.2
        if fraction <= 0:  # the 30 % of starts with the goal on the table: reuse a deterministic fraction
            fraction = np.random.RandomState(int(seed)).uniform()
        goal[2] = REST + goal_z[0] + fraction * (goal_z[1] - goal_z[0])
    task.goal = goal.copy()
    sim.set_base_pose("target", goal, [0.0, 0.0, 0.0, 1.0])
    sim.set_base_pose("object", cube, [0.0, 0.0, 0.0, 1.0])
    world.goal = goal.copy()
    world.client.removeState(world.snapshot)
    world.snapshot = world.client.saveState()
    obs = world.restore()
    assert np.allclose(obs["desired_goal"], goal, atol=1e-6) and np.allclose(obs["achieved_goal"], cube, atol=1e-6)
    return world
