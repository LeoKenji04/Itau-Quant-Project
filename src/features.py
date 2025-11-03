# src/features.py
import numpy as np
import pandas as pd
from typing import Dict, Optional
from statsmodels.tsa.stattools import coint
from utils import calcular_spread_ols, calcular_zscore_rolante
import warnings

def compute_half_life(spread: pd.Series) -> Optional[float]:
    s = spread.dropna()
    if len(s) < 10:
        return None
    delta = s.diff().dropna()
    lagged = s.shift(1).dropna()
    # simple OLS estimator for coef phi
    try:
        phi = (lagged * delta).sum() / (lagged * lagged).sum()
    except Exception:
        return None
    if phi is None or phi <= 0 or phi >= 1:
        return None
    try:
        hl = -np.log(2) / np.log(phi)
    except Exception:
        return None
    return float(hl)

def pair_features(prices: pd.DataFrame, a: str, b: str, ols_window: int = 60) -> Dict:
    """
    Calcula features estatísticas para o par (a,b) usando pandas Series `prices`.
    Retorna dicionário de features.
    """
    x = prices[a].dropna()
    y = prices[b].dropna()
    aligned_x, aligned_y = x.align(y, join='inner')
    if len(aligned_x) < ols_window:
        return {}
    # cointegration pvalue
    try:
        _, pvalue, _ = coint(aligned_x, aligned_y)
    except Exception:
        pvalue = np.nan
    spread, beta = calcular_spread_ols(aligned_x, aligned_y, janela=ols_window)
    hl = compute_half_life(spread.dropna())
    std_beta = float(beta.dropna().std()) if beta.dropna().size > 0 else np.nan
    corr = aligned_x.pct_change().corr(aligned_y.pct_change())
    z = calcular_zscore_rolante(spread, janela=ols_window)
    feats = {
        "pair": f"{a}_{b}",
        "a": a, "b": b,
        "pvalue": float(pvalue) if not np.isnan(pvalue) else np.nan,
        "half_life": hl if hl is not None else np.nan,
        "std_beta": std_beta,
        "corr": float(corr) if not np.isnan(corr) else np.nan,
        "spread_mean": float(spread.mean()) if not np.isnan(spread.mean()) else np.nan,
        "spread_std": float(spread.std()) if not np.isnan(spread.std()) else np.nan,
        "z_skew": float(z.dropna().skew()) if hasattr(z.dropna(), 'skew') and z.dropna().size>0 else np.nan,
        "z_kurt": float(z.dropna().kurt()) if hasattr(z.dropna(), 'kurt') and z.dropna().size>0 else np.nan
    }
    return feats
