# src/backtest.py
import os
import json
import time
import datetime
import platform
import sys
import traceback
from typing import Tuple, List, Dict, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from strategy import generate_hybrid_signals


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _try_psutil_info():
    try:
        import psutil

        mem = psutil.virtual_memory()
        return {
            "total_memory_gb": round(mem.total / (1024 ** 3), 2),
            "available_memory_gb": round(mem.available / (1024 ** 3), 2),
        }
    except Exception:
        return {}


def _save_json(path: str, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=str)


def _save_text(path: str, text: str):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def _plot_and_save(fig, path: str):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_backtest_report(preco_x: pd.Series,
                         preco_y: pd.Series,
                         beta: pd.Series,
                         zscore: pd.Series,
                         signals: pd.DataFrame,
                         pnl: pd.Series,
                         equity: pd.Series,
                         metrics: Dict,
                         trades: List[Dict],
                         out_dir: str,
                         nome: str = 'pair') -> None:
    """Save plots and logs for a single backtest run into out_dir/nome/.

    Files produced:
    - equity_curve.png
    - drawdown.png
    - price_with_signals.png
    - returns_hist.png
    - rolling_sharpe.png
    - trades.csv
    - metrics.json
    - metrics.txt
    - run_info.json
    """
    folder = os.path.join(out_dir, nome)
    _ensure_dir(folder)

    # drawdown
    drawdown = equity / equity.cummax() - 1

    # equity curve
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(equity.index, equity.values, label='Equity')
    ax.set_title('Equity Curve')
    ax.set_ylabel('Account Value')
    ax.grid(True)
    _plot_and_save(fig, os.path.join(folder, 'equity_curve.png'))

    # drawdown plot
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(drawdown.index, drawdown.values, 0, color='red')
    ax.set_title('Drawdown')
    ax.set_ylabel('Drawdown')
    ax.grid(True)
    _plot_and_save(fig, os.path.join(folder, 'drawdown.png'))

    # price with entry/exit markers (use preco_x as reference)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(preco_x.index, preco_x.values, label='Price X')
    ax.plot((beta * preco_y).index, (beta * preco_y).values, label='beta * Price Y', alpha=0.8)
    # markers
    entries = signals[(signals['position'] != 0) & (signals['position'].shift(1) == 0)]
    exits = signals[(signals['position'] == 0) & (signals['position'].shift(1) != 0)]
    ax.scatter(entries.index, preco_x.reindex(entries.index), marker='^', color='g', label='Entry', zorder=5)
    ax.scatter(exits.index, preco_x.reindex(exits.index), marker='v', color='k', label='Exit', zorder=5)
    ax.set_title('Price and Signals')
    ax.legend()
    ax.grid(True)
    _plot_and_save(fig, os.path.join(folder, 'price_with_signals.png'))

    # returns histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(pnl.dropna(), bins=50, ax=ax, kde=True)
    ax.set_title('Pnl Distribution (per period)')
    _plot_and_save(fig, os.path.join(folder, 'returns_hist.png'))

    # rolling sharpe
    roll_window = 63
    roll_sharpe = (pnl.rolling(roll_window).mean() / pnl.rolling(roll_window).std()) * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(roll_sharpe.index, roll_sharpe.values, label='Rolling Sharpe (63d)')
    ax.axhline(0, color='k', linewidth=0.5)
    ax.set_title('Rolling Sharpe')
    ax.grid(True)
    _plot_and_save(fig, os.path.join(folder, 'rolling_sharpe.png'))

    # trades -> csv
    try:
        import csv

        csv_path = os.path.join(folder, 'trades.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
            writer = csv.writer(cf)
            writer.writerow(['entry_time', 'exit_time', 'position', 'pnl', 'days'])
            for t in trades:
                writer.writerow([t.get('start'), t.get('end'), t.get('pos'), t.get('pnl'), t.get('days')])
    except Exception:
        pass

    # metrics json + text
    _save_json(os.path.join(folder, 'metrics.json'), metrics)
    txt = '\n'.join([f"{k}: {v}" for k, v in metrics.items()])
    _save_text(os.path.join(folder, 'metrics.txt'), txt)

    # run info
    run_info = {
        'saved_at': datetime.datetime.utcnow().isoformat() + 'Z',
        'platform': platform.platform(),
        'python': sys.version,
    }
    run_info.update(_try_psutil_info())
    _save_json(os.path.join(folder, 'run_info.json'), run_info)


def simular_backtest(preco_x: pd.Series,
                     preco_y: pd.Series,
                     beta: pd.Series,
                     zscore: pd.Series,
                     entry: float = 2.0,
                     exit: float = 0.5,
                     stop_loss: float = 5.0,
                     timeout: int = 20,
                     nome: str = "pair",
                     out_dir: Optional[str] = None) -> Tuple[pd.Series, Dict]:
    """
    Backtest que usa sinais gerados por generate_hybrid_signals.
    Retorna (equity_series, metrics_dict).

    Se `out_dir` for fornecido, salva gráficos e logs em `out_dir/<nome>/`.
    """
    start_time = time.time()
    signals = generate_hybrid_signals(zscore, entry_rev=entry, exit_rev=exit,
                                      entry_mom_lower=0.6, entry_mom_upper=1.5,
                                      exit_mom=0.2, timeout_rev=timeout, max_hold_mom=5,
                                      stop_loss=stop_loss)

    # positions series (shifted for execution)
    pos = signals['position'].shift(1).fillna(0)
    ret_x = preco_x.pct_change().fillna(0)
    ret_y = preco_y.pct_change().fillna(0)

    # pnl approximation per period
    pnl = pos * (ret_x - beta.shift(1) * ret_y)
    equity = (1 + pnl).cumprod().fillna(method='ffill').fillna(1.0)

    # metrics
    total_days = pnl.shape[0]
    cagr = (equity.iloc[-1] ** (252 / total_days)) - 1 if total_days > 0 else 0.0
    vol = pnl.std() * np.sqrt(252) if pnl.std() > 0 else 0.0
    sharpe = cagr / vol if vol > 0 else 0.0
    drawdown = equity / equity.cummax() - 1
    max_dd = drawdown.min()

    # trades (entry/exit detection and realized pnl)
    trades = []
    entry_idx = None
    entry_pos = 0
    for i in range(len(signals)):
        cur_pos = signals['position'].iloc[i]
        idx = signals.index[i]
        if entry_idx is None and cur_pos != 0:
            entry_idx = idx
            entry_pos = cur_pos
        elif entry_idx is not None and cur_pos == 0:
            exit_idx = idx
            # realized pnl sum over the periods where pos was active (use pnl series)
            try:
                pnl_slice = pnl.loc[entry_idx:exit_idx]
                realized = pnl_slice.sum()
            except Exception:
                realized = float('nan')
            days = (exit_idx - entry_idx).days if hasattr(entry_idx, 'tzinfo') or isinstance(entry_idx, pd.Timestamp) else None
            trades.append({'start': entry_idx, 'end': exit_idx, 'pos': entry_pos, 'pnl': realized, 'days': days})
            entry_idx = None

    hit_rate = np.mean([1 for t in trades if t['pnl'] > 0]) if trades else np.nan
    metrics = {
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "MaxDD": max_dd,
        "HitRate": hit_rate,
        "NumTrades": len(trades)
    }

    # determine default output dir: env var BACKTEST_REPORT_DIR -> repo/models/backtest_reports
    if out_dir is None:
        out_dir = os.getenv('BACKTEST_REPORT_DIR')
    if out_dir is None:
        out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'backtest_reports'))

    # save artifacts if requested
    if out_dir:
        try:
            save_backtest_report(preco_x=preco_x,
                                 preco_y=preco_y,
                                 beta=beta,
                                 zscore=zscore,
                                 signals=signals,
                                 pnl=pnl,
                                 equity=equity,
                                 metrics=metrics,
                                 trades=trades,
                                 out_dir=out_dir,
                                 nome=nome)
        except Exception:
            # don't fail the backtest just because plots/logs failed
            traceback.print_exc()

    end_time = time.time()
    metrics['_runtime_seconds'] = round(end_time - start_time, 2)
    return equity, metrics
