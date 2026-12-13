"""Constants of the paper (Sec. 5.1) as they appear in the released code."""
import numpy as np

ALPHA, LAMBDA, OMEGA = 0.4, 0.5, 0.1
K = 8                                           # max chargers per station
RADIUS_MAX = 1000                               # m
INSTALL_FEE = np.array([300, 750, 28000])       # EUR per charger, by type
CHARGING_POWER = np.array([7, 22, 50])          # kW, by type
BATTERY = 85                                    # kWh per charge (E)
BUDGET = 5 * 10 ** 6                            # EUR
PRICE_PARKINGPLACE = 200 * 3.5 * 2              # EUR per (EUR/m2 rent); released value, undocumented in the paper
VELOCITY = 23 * 1000                            # m/h
INF = 10 ** 6                                   # waiting time of a saturated station
SCORE_FLOOR = -25
INITIAL_RADIUS = 50                             # m, neighbourhood used to size a new station

# score of the existing plan in normalised units: benefit 1, cost (alpha + 2 (1 - alpha)) / 3
EXISTING_SCORE = LAMBDA * 1 - (1 - LAMBDA) * (ALPHA + 2 * (1 - ALPHA)) / 3

# DQN: paper's values, and Stable-Baselines3 1.5.0 defaults written out (later SB3 releases changed some)
DQN = dict(learning_rate=1e-3, batch_size=128, buffer_size=10_000, learning_starts=50_000, tau=1.0, gamma=0.99,
           train_freq=4, gradient_steps=1, target_update_interval=10_000, exploration_fraction=0.1,
           exploration_initial_eps=1.0, exploration_final_eps=0.05, max_grad_norm=10)
TOTAL_TIMESTEPS = 200_000
CHECKPOINT_EVERY = 400
