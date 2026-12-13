"""Gymnasium wrapper. obs_v2=False keeps the released observation (all values / 5,000,000, float16); obs_v2=True scales
each feature to about [-3, 3] (A4). float16 storage is kept in both cases to keep replay buffers small."""
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pcrl import params as P
from pcrl2.sim import Sim2

ROW = 8


class Env2(gym.Env):
    metadata = {}

    def __init__(self, prob, start="existing", rng=None, obs_v2=False, dense=False):
        inst = prob.inst
        self.sim = Sim2(prob, start, rng or random.Random(0), dense=dense)
        self.obs_v2 = obs_v2
        self.action_space = spaces.Discrete(Sim2.N_ACTIONS)
        shape = (ROW * inst.n + 1,)
        lo, hi = (-10, 10) if obs_v2 else (-1, 1)
        self.observation_space = spaces.Box(low=lo, high=hi, shape=shape, dtype=np.float16)
        self._static = np.zeros(shape)
        if obs_v2:
            z = lambda v: (v - v.mean()) / (v.std() or 1.0)
            feats = (z(inst.x), z(inst.y), inst.demand, inst.estate / inst.estate.max(), inst.home)
        else:
            feats = (inst.x, inst.y, inst.demand, inst.estate, inst.home)
        for k, v in enumerate(feats):
            self._static[k:-1:ROW] = v

    def observation(self):
        s = self.sim
        obs = self._static.copy()
        at = s.POS[:s.m] * ROW + 5
        if self.obs_v2:
            for j in range(3):
                obs[at + j] = s.X[:s.m, j] / P.K
            obs[-1] = s.budget / P.BUDGET
            return obs.astype(np.float16)
        for j in range(3):
            obs[at + j] = s.X[:s.m, j]
        obs[-1] = s.budget
        return np.divide(obs, P.BUDGET).astype(np.float16)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset()
        return self.observation(), {}

    def step(self, action):
        reward, over = self.sim.step(int(action))
        return self.observation(), float(reward), bool(over), False, {}
