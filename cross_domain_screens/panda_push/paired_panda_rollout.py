"""Native PandaPush transitions and a deterministic scripted demonstration controller."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import gym
import numpy as np
import panda_gym  # Registers the original PandaPush-v1 environment.
import torch
from sb3_contrib.common.wrappers import TimeFeatureWrapper
from sb3_contrib.tqc.policies import MultiInputPolicy


KEYS = ("achieved_goal", "desired_goal", "observation")
HORIZON = 50


def sha_arrays(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def flatten(obs):
    return np.concatenate([np.asarray(obs[k], dtype="<f8") for k in KEYS])


def torch_obs(flat):
    t = torch.as_tensor(flat, dtype=torch.float32)
    return {"achieved_goal":t[:, :3], "desired_goal":t[:, 3:6], "observation":t[:, 6:]}


class World:
    def __init__(self, seed):
        self.env = TimeFeatureWrapper(gym.make("PandaPush-v1"))
        self.base = self.env.unwrapped
        self.env.seed(int(seed))
        self.env.reset()
        self.goal = self.base.task.get_goal().copy()
        self.client = self.base.sim.physics_client
        self.snapshot = self.client.saveState()

    def restore(self):
        self.client.restoreState(self.snapshot)
        self.base.task.goal = self.goal.copy()
        self.env._current_step = 0
        self.env.env._elapsed_steps = 0
        return self.env._get_obs(self.base._get_obs())

    def physical_state(self, obs):
        state = []
        for i in range(self.client.getNumBodies()):
            body = self.client.getBodyUniqueId(i)
            xyz, orn = self.client.getBasePositionAndOrientation(body)
            lin, ang = self.client.getBaseVelocity(body)
            state.extend((*xyz, *orn, *lin, *ang))
            for j in range(self.client.getNumJoints(body)):
                state.extend(self.client.getJointState(body,j)[:2])
        return np.concatenate([np.asarray(state,dtype="<f8"), flatten(obs),
                               [float(self.env._current_step),float(self.env.env._elapsed_steps)]])

    def close(self):
        self.client.removeState(self.snapshot)
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class PushTeacher:
    """Approach above the cube, get behind it, then push along the goal direction."""
    def __init__(self):
        self.phase = "approach"
        self.retreat_xy = None

    def __call__(self, obs):
        hand = obs["observation"][:3]
        cube, goal = obs["achieved_goal"], obs["desired_goal"]
        delta = goal[:2]-cube[:2]
        distance = np.linalg.norm(delta)
        direction = delta/max(distance, 1e-8)
        behind = cube[:2] - 0.066 * direction
        if self.phase == "approach":
            target = np.r_[behind, 0.115]
            if np.linalg.norm(target-hand) < 0.020:
                self.phase = "descend"
        if self.phase == "descend":
            target = np.r_[behind, 0.023]
            if np.linalg.norm(target-hand) < 0.018:
                self.phase = "push"
        if self.phase == "push":
            target = np.r_[cube[:2] + min(distance, 0.04) * direction, 0.021]
            if distance < 0.035:
                self.phase = "hold"
                self.retreat_xy = hand[:2].copy()
        if self.phase == "hold":
            target = np.r_[self.retreat_xy, 0.13]
        action = np.clip((target-hand)/0.05, -1, 1)
        if self.phase == "push":
            speed = np.linalg.norm(action[:2])
            action[:2] *= min(1., 0.14/max(speed, 1e-8))
        return action.astype(np.float32)


def episode(world, act):
    obs = world.restore()
    initial = world.physical_state(obs)
    states = [flatten(obs)]
    actions, rewards, successes = [], [], []
    for step in range(HORIZON):
        action = np.asarray(act(obs), dtype="<f4")
        assert action.shape == (3,) and np.isfinite(action).all() and np.max(np.abs(action)) <= 1.000001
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
    dist = np.linalg.norm(states[:, :3]-states[:, 3:6],axis=1)
    assert np.array_equal(successes, (dist[1:]<0.05).astype(np.uint8))
    assert np.isfinite(states).all()
    arrays = {"initial":initial, "obs":states, "action":actions, "reward":rewards, "success":successes}
    row = {"initial_sha256":sha_arrays(initial), "trajectory_sha256":sha_arrays(states,actions,rewards,successes),
           "success":bool(successes[-1]), "ever":bool(np.any(successes)), "reward_sum":float(rewards.sum()),
           "initial_distance":float(dist[0]), "final_distance":float(dist[-1]), "minimum_distance":float(dist[1:].min())}
    return row, arrays


def replay(actions):
    iterator = iter(actions)
    return lambda obs: next(iterator)


def policy_action(policy):
    def choose(obs):
        with torch.inference_mode():
            return policy.predict(obs,deterministic=True)[0]
    return choose


def original_policy(world, checkpoint):
    with zipfile.ZipFile(checkpoint) as archive:
        config = json.loads(archive.read("data"))
        assert config["policy_kwargs"] == dict(net_arch=[512,512,512],n_critics=2,use_sde=False)
        state = torch.load(io.BytesIO(archive.read("policy.pth")),map_location="cpu",weights_only=True)
    policy = MultiInputPolicy(world.env.observation_space, world.env.action_space,
                              lr_schedule=lambda _: 0.001, **config["policy_kwargs"])
    policy.load_state_dict(state, strict=True)
    policy.set_training_mode(False)
    obs = world.restore()
    assert list(policy.observation_space.spaces) == list(KEYS)
    assert [len(obs[k]) for k in KEYS] == [3,3,19]
    assert obs["observation"][-1] == 1.
    with torch.inference_mode():
        raw = policy.actor(torch_obs(flatten(obs)[None,:]),deterministic=True).numpy()
    assert np.array_equal(policy.unscale_action(raw)[0],policy_action(policy)(obs))
    return policy


def setup_cpu():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261129)
    np.random.seed(20261129)
