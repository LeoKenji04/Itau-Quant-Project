# src/backtest.py
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from strategy import generate_hybrid_signals

def simular_backtest(preco_x: pd.Series, preco_y: pd.Series, beta: pd.Series, zscore: pd.Series,
                     entry: float = 2.0, exit: float = 0.5, stop_loss: float = 5.0, timeout: int = 20,
                     nome: str = "pair") -> Tuple[pd.Series, Dict]:
    """
    Simples backtest que usa sinais gerados por generate_hybrid_signals.
    Retorna (equity_series, metrics_dict).
    """
    signals = generate_hybrid_signals(zscore, entry_rev=entry, exit_rev=exit,
                                      entry_mom_lower=0.6, entry_mom_upper=1.5,
                                      exit_mom=0.2, timeout_rev=timeout, max_hold_mom=5,
                                      stop_loss=stop_loss)
    # positions series (shifted)
    pos = signals['position'].shift(1).fillna(0)
    ret_x = preco_x.pct_change().fillna(0)
    ret_y = preco_y.pct_change().fillna(0)
    # pnl approximation
    pnl = pos * (ret_x - beta.shift(1) * ret_y)
    equity = (1 + pnl).cumprod().fillna(method='ffill').fillna(1.0)
    # metrics
    total_days = pnl.shape[0]
    cagr = (equity.iloc[-1] ** (252 / total_days)) - 1 if total_days > 0 else 0.0
    vol = pnl.std() * np.sqrt(252) if pnl.std() > 0 else 0.0
    sharpe = cagr / vol if vol > 0 else 0.0
    drawdown = equity / equity.cummax() - 1
    max_dd = drawdown.min()
    # trades:
    trades = []
    cur = None
    for idx in range(len(signals)):
        if cur is None and signals['position'].iloc[idx] != 0:
            cur = {'pos': signals['position'].iloc[idx], 'start': signals.index[idx], 'pnl': 0.0}
        elif cur is not None and signals['position'].iloc[idx] == 0:
            trades.append(cur)
            cur = None
    hit_rate = np.mean([1 for t in trades if t['pnl'] > 0]) if trades else np.nan
    metrics = {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": max_dd, "HitRate": hit_rate, "NumTrades": len(trades)}
    return equity, metrics
