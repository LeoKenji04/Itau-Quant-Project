# src/envs/pairs_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class PairsEnv(gym.Env):
    """
    Ambiente simples multi-pair.
    Observation: for each pair we pass recent spread history (lookback), current zscore and current position.
    Action: MultiDiscrete per pair: 0 hold, 1 long spread, 2 short spread
    Reward: daily pnl net of cost
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, prices: pd.DataFrame, pairs: list, lookback: int = 20, cost: float = 0.0005):
        super().__init__()
        self.prices = prices
        self.pairs = pairs
        self.K = len(pairs)
        self.lookback = lookback
        self.cost = cost
        # obs vector length = K*(lookback + 2)  (spread history + current z + current pos)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.K*(lookback+2),), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([3]*self.K)
        # Precompute spreads and zscores
        self._precompute()
        self.reset()

    def _precompute(self):
        # build spread history arrays for each pair
        self.spreads = {}
        self.zscores = {}
        for (a,b) in self.pairs:
            s = self.prices[a] - self.prices[b]  # simple spread; for production use beta-adjusted
            self.spreads[(a,b)] = s.values
            # rolling zscore
            mu = pd.Series(s).rolling(window=20,min_periods=1).mean().shift(1)
            sd = pd.Series(s).rolling(window=20,min_periods=1).std().shift(1)
            z = (s - mu)/sd
            self.zscores[(a,b)] = z.fillna(0).values

    def reset(self):
        self.t = self.lookback
        self.positions = [0]*self.K
        self.equity = 1.0
        return self._get_obs()

    def _get_obs(self):
        obs = []
        for i, pair in enumerate(self.pairs):
            spread_hist = self.spreads[pair][self.t-self.lookback:self.t].tolist()
            current_z = float(self.zscores[pair][self.t]) if self.t < len(self.zscores[pair]) else 0.0
            obs.extend(spread_hist + [current_z, float(self.positions[i])])
        return np.array(obs, dtype=np.float32)

    def step(self, action):
        # action: array length K with 0/1/2
        pnl = 0.0
        for i, act in enumerate(action):
            a,b = self.pairs[i]
            # position mapping
            new_pos = 0
            if act == 1:
                new_pos = 1
            elif act == 2:
                new_pos = -1
            old_pos = self.positions[i]
            # cost if changed
            if new_pos != old_pos:
                pnl -= self.cost
            # compute return from t -> t+1 for pair approx as price returns difference
            if self.t+1 < len(self.spreads[(a,b)]):
                ret = (self.spreads[(a,b)][self.t+1] - self.spreads[(a,b)][self.t]) / max(abs(self.spreads[(a,b)][self.t]), 1e-8)
            else:
                ret = 0.0
            pnl += new_pos * ret
            self.positions[i] = new_pos
        self.equity *= (1 + pnl)
        self.t += 1
        done = self.t >= len(self.prices) - 1
        obs = self._get_obs()
        return obs, pnl, done, {}

    def render(self, mode='human'):
        print(f"t={self.t}, equity={self.equity:.4f}")
