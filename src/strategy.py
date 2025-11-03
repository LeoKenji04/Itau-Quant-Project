# src/strategy.py
import pandas as pd

def generate_hybrid_signals(z: pd.Series,
                            entry_rev: float = 2.0,
                            exit_rev: float = 0.5,
                            entry_mom_lower: float = 0.6,
                            entry_mom_upper: float = 1.5,
                            exit_mom: float = 0.2,
                            timeout_rev: int = 20,
                            max_hold_mom: int = 5,
                            stop_loss: float = 5.0) -> pd.DataFrame:
    """
    Gera sinais híbridos (regime REVERSION / MOMENTUM).
    position: +1 (long spread), -1 (short spread), 0 (flat)
    """
    n = len(z)
    df = pd.DataFrame(index=z.index)
    df['z'] = z
    df['position'] = 0
    df['regime'] = None
    pos = 0
    regime = None
    hold = 0
    entry_idx = None

    for i in range(1, n):
        zi = z.iloc[i]
        if pos == 0:
            # entrada
            if abs(zi) >= entry_rev:
                pos = 1 if zi < -entry_rev else -1
                regime = "REVERSION"
                hold = 0
                entry_idx = i
            elif entry_mom_lower < abs(zi) <= entry_mom_upper:
                # check momentum sign: if z increasing and positive -> short continuation
                dz = zi - z.iloc[i-1]
                if zi > 0 and dz > 0:
                    pos = -1
                    regime = "MOMENTUM"
                    entry_idx = i
                    hold = 0
                elif zi < 0 and dz < 0:
                    pos = 1
                    regime = "MOMENTUM"
                    entry_idx = i
                    hold = 0
        else:
            hold += 1
            # saída
            if regime == "REVERSION":
                if abs(zi) < exit_rev or abs(zi) > stop_loss or hold >= timeout_rev:
                    pos = 0
                    regime = None
            elif regime == "MOMENTUM":
                if abs(zi) < exit_mom or hold >= max_hold_mom:
                    pos = 0
                    regime = None
        df['position'].iloc[i] = pos
        df['regime'].iloc[i] = regime
    return df
