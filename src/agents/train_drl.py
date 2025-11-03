# src/agents/train_drl.py
import os
from stable_baselines3 import PPO, A2C, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from envs.pairs_env import PairsEnv
import joblib

def train_agent(prices_df, selected_pairs, save_path="../models/drl_agent.zip",
                total_timesteps:int = 100_000):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    env = DummyVecEnv([lambda: PairsEnv(prices_df, selected_pairs)])
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    model.save(save_path)
    return model

def load_agent(path: str):
    model = PPO.load(path)
    return model
