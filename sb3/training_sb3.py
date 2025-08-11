from datetime import datetime
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import gymnasium as gym
import setup
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3 import DQN
# Create environment
env = gym.make("Grid2DEnv-v0")

# Create a vectorized environment for SB3 algorithms
vec_env = make_vec_env("Grid2DEnv-v0", n_envs=1)

# Train DQN with matching hyperparameters
dqn_model = DQN(
    "MlpPolicy", 
    vec_env,
    learning_rate=0.001,
    gamma=0.9,
    exploration_initial_eps=0.3,
    exploration_final_eps=0.05,  # No epsilon decay to match custom implementation
    batch_size=32,
    buffer_size=5000,
    target_update_interval=50 * 32,  # 50 episodes * ~32 steps per episode
    verbose=1
)
dqn_model.learn(total_timesteps=200000, log_interval=100)  # ~1000 episodes * 32 steps
dqn_model.save(f"sb3/dqn_grid_{datetime.now().strftime('%Y%m%d_%H%M%S')}")