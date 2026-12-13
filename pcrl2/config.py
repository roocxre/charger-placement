"""The ablation ladder. Each rung adds one change to the one before; r0 is Implementation 1 (results reused, not rerun).

  fixed_env      A1-A3  every station owns its chargers (no shared lists, so no free chargers and no budget leak); capacity,
                        radius, service rate, coverage and assignment recomputed from the installed chargers at every step;
                        no assignment costs cached across steps or episodes; relocation refunds exactly what is removed
  obs_v2         A4     observation scaled per feature (coordinates standardised, prices / max, chargers / K, budget / B)
                        instead of everything divided by 5,000,000 (which turned demand <= 0.1 into exactly 0)
  dense_reward   A5     reward = score change at every step (the paper's r_i = score(p_i+1) - score(p_i)) instead of
                        "only new best scores"
  eval_ckpt      A6     keep the network that scores best on evaluation episodes (checked every 10,000 steps once learning
                        has started) instead of the best mean reward of the last 3 training episodes
  network        B1+B2  distances along the drive network and travel times from OpenStreetMap road speeds, for coverage,
                        assignment and travel time, instead of straight lines at 23 km/h
  demand_benefit B3     benefit weights each node's coverage by its charging demand instead of counting every junction alike
"""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Rung:
    fixed_env: bool = True
    obs_v2: bool = False
    dense_reward: bool = False
    eval_ckpt: bool = False
    network: bool = False
    demand_benefit: bool = False

    def as_dict(self):
        return asdict(self)


RUNGS = {
    "r1": Rung(),
    "r2": Rung(obs_v2=True),
    "r3": Rung(obs_v2=True, dense_reward=True),
    "r4": Rung(obs_v2=True, dense_reward=True, eval_ckpt=True),
    "r5": Rung(obs_v2=True, dense_reward=True, eval_ckpt=True, network=True),
    "r6": Rung(obs_v2=True, dense_reward=True, eval_ckpt=True, network=True, demand_benefit=True),
}
LABEL = {"r0": "Implementation 1 (released)", "r1": "+ environment fixed (A1-A3)", "r2": "+ observation scaling (A4)",
         "r3": "+ reward per step (A5)", "r4": "+ checkpoint by evaluation (A6)", "r5": "+ road network and speeds (B1-B2)",
         "r6": "+ demand-weighted benefit (B3)"}
FINAL = "r6"                     # Implementation 2's configuration
US = ["chicago_dense", "chicago_middle", "chicago_low", "newyork_dense", "newyork_middle", "newyork_low"]
ABLATION_AREAS = ["chicago_dense", "newyork_middle", "chicago_low"]     # one dense, one middle, one low; both cities
EVAL_EVERY = 10_000
EVAL_EPISODES_CKPT = 2
