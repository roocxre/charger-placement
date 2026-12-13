"""DQN training with the released settings and checkpoint rule, and policy rollouts."""
import random
import time

import numpy as np

from . import params as P
from .core import Simulator
from .env import StationPlacement
from .metrics import report


def rollout(inst, start, policy, seed):
    """One episode in a fresh environment; the released pipeline scores the best plan of that episode."""
    env = StationPlacement(inst, start, rng=random.Random(seed))
    obs, _ = env.reset()
    done, actions = False, [0] * Simulator.N_ACTIONS
    while not done:
        a = int(policy(obs))
        actions[a] += 1
        obs, _, done, _, _ = env.step(a)
    sim = env.sim
    plan = sim.best_plan or sim.state.plan          # released: empty best plan if no step improved on the start
    out = report(inst, sim.state, sim.norms, plan, start)
    out.update(actions=actions, steps=sim.steps, best_score=100 * sim.best_score / P.EXISTING_SCORE, final_stations=len(sim.state.plan))
    return out


def fixed_policy(name, seed=0):
    if name.startswith("rule"):
        a = int(name[4:])
        return lambda obs: a
    if name == "alternate":
        it = iter(range(10 ** 9))
        return lambda obs: next(it) % 2
    r = random.Random(1000 + seed)
    return lambda obs: r.randrange(5)


CONTROLS = ["random", "alternate", "rule0", "rule1", "rule2", "rule3", "rule4"]


def train(inst, start, seed, timesteps=P.TOTAL_TIMESTEPS, threads=1, log=None):
    """Returns {tag: model parameters} for tags untrained, released_best (last checkpoint saved), final, plus training info."""
    import torch
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(threads)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = StationPlacement(inst, start)

    class Checkpoints(BaseCallback):
        """released SaveOnBestTrainingRewardCallback: mean reward of the last 3 finished episodes, every 400 steps"""
        def __init__(self):
            super().__init__()
            self.ep, self.cur, self.best, self.saved, self.params, self.curve = [], 0.0, -np.inf, [], None, []

        def _on_step(self):
            self.cur += float(self.locals["rewards"][0])
            if self.locals["dones"][0]:
                self.ep.append(round(self.cur, 6)); self.cur = 0.0
            if self.n_calls % P.CHECKPOINT_EVERY == 0 and self.ep:
                m = float(np.mean(self.ep[-3:]))
                self.curve.append((self.num_timesteps, m))
                if m > self.best:
                    self.best = m
                    self.saved.append(self.num_timesteps)
                    self.params = {k: v.clone() for k, v in self.model.policy.state_dict().items()}
            if log and self.n_calls % 20_000 == 0:
                log(f"{self.num_timesteps} steps, {len(self.ep)} episodes, {time.time() - t0:.0f}s")
            return True

    model = DQN("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **P.DQN)
    first = {k: v.clone() for k, v in model.policy.state_dict().items()}
    cb, t0 = Checkpoints(), time.time()
    model.learn(total_timesteps=timesteps, callback=cb, log_interval=10 ** 9)
    final = {k: v.clone() for k, v in model.policy.state_dict().items()}
    info = dict(seconds=time.time() - t0, episodes=len(cb.ep), checkpoints=cb.saved, curve=cb.curve)
    return model, dict(untrained=first, released_best=cb.params if cb.params is not None else first, final=final), info


def model_policy(model, params):
    model.policy.load_state_dict(params)
    return lambda obs: model.predict(obs, deterministic=True)[0]
