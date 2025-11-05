# src/agents/train_drl.py

import os
from stable_baselines3 import PPO, A2C, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from envs.pairs_env import PairsEnv
import joblib

def train_agent(prices_df, selected_pairs, save_path="../models/drl_agent.zip",
                total_timesteps:int = 100_000):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 1. Cria o ambiente não vetorizado
    def make_env():
        return PairsEnv(prices_df, selected_pairs)

    # 2. Cria o ambiente vetorizado (DummyVecEnv)
    env = DummyVecEnv([make_env]) 

    # 3. CORREÇÃO CRÍTICA: Normalizar e Sanear o ambiente.
    # O VecNormalize limpa automaticamente NaN/inf e normaliza as observações,
    # garantindo que o PyTorch receba apenas tensores válidos e estáveis.
    env = VecNormalize(env, norm_obs=True, norm_reward=False) 
    
    # 4. Inicializa o modelo
    model = PPO("MlpPolicy", env, verbose=1)
    
    # 5. Treinamento
    model.learn(total_timesteps=total_timesteps)
    model.save(save_path)
    
    # É boa prática salvar a normalização junto com o modelo
    # joblib.dump(env, os.path.join(os.path.dirname(save_path), "vec_normalize.pkl"))
    
    return model

def load_agent(path: str):
    model = PPO.load(path)
    return model