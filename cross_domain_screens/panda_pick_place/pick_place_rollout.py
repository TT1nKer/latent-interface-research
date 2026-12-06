"""Native PandaPickAndPlace-v1 transitions for the second-skill start-selection study.

Reuses the PandaPush helpers unchanged so the actor update is the same code path.
STATUS 2026-12-06: not yet executed.
"""
import io
import json
import zipfile

import gym
import numpy as np
import panda_gym  # Registers PandaPickAndPlace-v1 (panda-gym 1.1.1, max_episode_steps=50).
import torch
from sb3_contrib.common.wrappers import TimeFeatureWrapper
from sb3_contrib.tqc.policies import MultiInputPolicy

from paired_panda_rollout import HORIZON, KEYS, World as PushWorld
from paired_panda_rollout import flatten, policy_action, replay, setup_cpu, sha_arrays, torch_obs  # noqa: F401

ENV_ID = "PandaPickAndPlace-v1"
THRESHOLD = 0.05   # pick_and_place.py: is_success = distance < distance_threshold
HELD_STEPS = 5     # registered demonstration eligibility: inside the goal on each of the last five steps
WIDTH_INDEX = 6 + 6  # flattened layout: achieved goal, desired goal, then hand position, velocity, finger width


class World(PushWorld):
    def __init__(self, seed):
        self.env = TimeFeatureWrapper(gym.make(ENV_ID))
        self.base = self.env.unwrapped
        self.env.seed(int(seed))
        self.env.reset()
        self.goal = self.base.task.get_goal().copy()
        self.client = self.base.sim.physics_client
        self.snapshot = self.client.saveState()


def settling_step(distance):
    """First step (reset is step 0) after which the cube stays inside the goal through the end, else None."""
    if distance[-1] >= THRESHOLD:
        return None
    outside = np.flatnonzero(distance >= THRESHOLD)
    return int(outside[-1] + 1) if len(outside) else 0


def episode(world, act):
    obs = world.restore()
    initial = world.physical_state(obs)
    states = [flatten(obs)]
    actions, rewards, successes = [], [], []
    for step in range(HORIZON):
        action = np.asarray(act(obs), dtype="<f4")
        assert action.shape == (4,) and np.isfinite(action).all() and np.max(np.abs(action)) <= 1.000001
        obs, reward, done, info = world.env.step(action)
        assert bool(done) == (step == HORIZON-1)
        actions.append(action.copy())
        rewards.append(float(reward))
        successes.append(bool(info["is_success"]))
        states.append(flatten(obs))
    states = np.array(states, dtype="<f8")
    actions = np.array(actions, dtype="<f4")
    rewards = np.array(rewards, dtype="<f8")
    successes = np.array(successes, dtype=np.uint8)
    dist = np.linalg.norm(states[:, :3]-states[:, 3:6], axis=1)
    # Second, independent success computation from the stored cube and goal coordinates.
    assert np.array_equal(successes, (dist[1:] < THRESHOLD).astype(np.uint8))
    assert np.isfinite(states).all() and states.shape == (HORIZON+1, 26)
    arrays = {"initial": initial, "obs": states, "action": actions, "reward": rewards, "success": successes}
    row = {"initial_sha256": sha_arrays(initial), "trajectory_sha256": sha_arrays(states, actions, rewards, successes),
           "success": bool(successes[-1]), "ever": bool(np.any(successes)), "reward_sum": float(rewards.sum()),
           "held": bool(successes[-HELD_STEPS:].all()), "settling_step": settling_step(dist),
           "initial_distance": float(dist[0]), "final_distance": float(dist[-1]),
           "minimum_distance": float(dist[1:].min()), "goal_height": float(states[0, 5]),
           "maximum_cube_height": float(states[:, 2].max()), "final_finger_width": float(states[-1, WIDTH_INDEX])}
    return row, arrays


def original_policy(world, checkpoint):
    with zipfile.ZipFile(checkpoint) as archive:
        config = json.loads(archive.read("data"))
        # Matches the public `data` file at revision b1c430a0 read on 2026-12-06.
        assert config["policy_kwargs"] == dict(net_arch=[512, 512, 512], n_critics=2, use_sde=False)
        state = torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
    policy = MultiInputPolicy(world.env.observation_space, world.env.action_space,
                              lr_schedule=lambda _: 0.001, **config["policy_kwargs"])
    policy.load_state_dict(state, strict=True)
    policy.set_training_mode(False)
    obs = world.restore()
    assert list(policy.observation_space.spaces) == list(KEYS)
    assert [len(obs[k]) for k in KEYS] == [3, 3, 20] and world.env.action_space.shape == (4,)
    assert obs["observation"][-1] == 1.
    with torch.inference_mode():
        raw = policy.actor(torch_obs(flatten(obs)[None, :]), deterministic=True).numpy()
    assert np.array_equal(policy.unscale_action(raw)[0], policy_action(policy)(obs))
    return policy
