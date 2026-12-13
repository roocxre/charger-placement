"""DQN training for Implementation 2: the released network and settings (SB3 DQN, MlpPolicy 2x64, lr 1e-3, batch 128,
buffer 10,000, 200,000 steps, SB3 1.5.0 defaults written out), with the checkpoint rule chosen by the rung."""
import random
import time

import numpy as np

from pcrl import params as P
from pcrl2.config import EVAL_EPISODES_CKPT, EVAL_EVERY
from pcrl2.env import Env2
from pcrl2.model import pct


def make_env(prob, start, rung, seed):
    return Env2(prob, start, random.Random(seed), obs_v2=rung.obs_v2, dense=rung.dense_reward)


def rollout(prob, start, rung, policy, seed):
    """one episode; returns the episode's best plan (scored, as released) and its final plan"""
    env = make_env(prob, start, rung, seed)
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _, done, _, _ = env.step(int(policy(obs)))
    s = env.sim
    return dict(best_pos=s.best_plan[0], best_x=s.best_plan[1], final_pos=s.POS[:s.m].copy(), final_x=s.X[:s.m].copy(),
                train_score=pct(s.best), actions=list(s.actions), steps=s.steps, spent=s.spent(),
                random_sites=int(sum(int(p) in s.fallback_sites for p in s.best_plan[0])))


def train(prob, start, rung, seed, timesteps=P.TOTAL_TIMESTEPS, threads=1, log=None):
    import torch
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(threads)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = make_env(prob, start, rung, seed)
    kw = dict(P.DQN, optimize_memory_usage=True, replay_buffer_kwargs=dict(handle_timeout_termination=False))
    model = DQN("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **kw)
    first = {k: v.clone() for k, v in model.policy.state_dict().items()}

    class Checkpoints(BaseCallback):
        def __init__(self):
            super().__init__()
            self.ep, self.cur, self.best, self.saved, self.params, self.curve, self.evals = [], 0.0, -np.inf, [], None, [], []

        def _on_step(self):
            self.cur += float(self.locals["rewards"][0])
            if self.locals["dones"][0]:
                self.ep.append(round(self.cur, 6)); self.cur = 0.0
            t = self.num_timesteps
            if not rung.eval_ckpt:                      # released rule: mean reward of the last 3 episodes, every 400 steps
                if self.n_calls % P.CHECKPOINT_EVERY == 0 and self.ep:
                    m = float(np.mean(self.ep[-3:]))
                    self.curve.append((t, m))
                    if m > self.best:
                        self.best, self.params = m, self._copy()
                        self.saved.append(t)
            elif t > P.DQN["learning_starts"] and t % EVAL_EVERY == 0:      # A6: evaluation episodes once learning has started
                pol = lambda o: self.model.predict(o, deterministic=True)[0]
                sc = float(np.mean([rollout(prob, start, rung, pol, 10_000 + 7 * seed + e)["train_score"] for e in range(EVAL_EPISODES_CKPT)]))
                self.evals.append((t, sc))
                if sc > self.best:
                    self.best, self.params = sc, self._copy()
                    self.saved.append(t)
            if log and self.n_calls % 20_000 == 0:
                log(f"{t} steps, {len(self.ep)} episodes, {time.time() - t0:.0f}s")
            return True

        def _copy(self):
            return {k: v.clone() for k, v in self.model.policy.state_dict().items()}

    cb, t0 = Checkpoints(), time.time()
    model.learn(total_timesteps=timesteps, callback=cb, log_interval=10 ** 9)
    final = {k: v.clone() for k, v in model.policy.state_dict().items()}
    info = dict(seconds=time.time() - t0, episodes=len(cb.ep), checkpoints=cb.saved, curve=cb.curve, evals=cb.evals)
    return model, dict(untrained=first, selected=cb.params if cb.params is not None else first, final=final), info


def model_policy(model, params):
    model.policy.load_state_dict(params)
    return lambda obs: model.predict(obs, deterministic=True)[0]
