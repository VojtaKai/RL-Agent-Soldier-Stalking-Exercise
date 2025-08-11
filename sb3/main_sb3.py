import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gymnasium as gym
from stable_baselines3 import DQN
import setup

env = gym.make("Grid2DEnv-v0")


model = DQN.load("sb3/dqn_grid_20250811_203049")

def main():

    obs, info = env.reset()

    is_done = False
    while not is_done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        if terminated or truncated:
            is_done = True

if '__main__' == __name__:
    main()