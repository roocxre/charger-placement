"""Gymnasium wrapper with the released observation (everything divided by the budget, float16)."""
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import params as P
from .core import Simulator

ROW = 5 + len(P.CHARGING_POWER)


class StationPlacement(gym.Env):
    metadata = {}

    def __init__(self, inst, start="existing", rng=None):
        self.sim = Simulator(inst, start, rng or random)
        self.action_space = spaces.Discrete(Simulator.N_ACTIONS)
        shape = (ROW * inst.n + 1,)
        self.observation_space = spaces.Box(low=-1, high=1, shape=shape, dtype=np.float16)
        self._static = np.zeros(shape)
        for k, v in enumerate((inst.x, inst.y, inst.demand, inst.estate, inst.home)):
            self._static[k:-1:ROW] = v

    def observation(self):
        obs = self._static.copy()
        for st in self.sim.state.plan:
            at = st.pos * ROW + 5
            obs[at:at + 3] = st.x
        obs[-1] = self.sim.budget
        return np.divide(obs, P.BUDGET).astype(np.float16)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset()
        return self.observation(), {}

    def step(self, action):
        reward, over = self.sim.step(int(action))
        return self.observation(), float(reward), bool(over), False, {}
