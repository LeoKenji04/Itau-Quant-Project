# src/utils.py
import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import Tuple, Optional

def calcular_spread_ols(preco_x: pd.Series, preco_y: pd.Series, janela: int = 60) -> Tuple[pd.Series, pd.Series]:
    """
    Regressão OLS rolante: X_t = alpha + beta * Y_t  (estimada usando janela até t-1).
    Retorna tuple (spread_series, beta_series) aligned with indices of preco_x.
    """
    preco_x = preco_x.dropna()
    preco_y = preco_y.dropna()
    aligned_x, aligned_y = preco_x.align(preco_y, join="inner")
    n = len(aligned_x)
    spread = pd.Series(index=aligned_x.index, dtype=float)
    beta_series = pd.Series(index=aligned_x.index, dtype=float)

    for i in range(janela, n):
        x_window = aligned_x.iloc[i-janela:i]
        y_window = aligned_y.iloc[i-janela:i]
        model = sm.OLS(x_window, sm.add_constant(y_window))
        res = model.fit()
        # Safely extract alpha/beta — sometimes fit may return fewer params
        try:
            alpha = res.params.iloc[0]
        except Exception:
            alpha = 0.0

        try:
            beta = res.params.iloc[1]
        except Exception:
            # fallback to last known beta if available, else NaN
            if i > janela and not np.isnan(beta_series.iloc[i-1]):
                beta = beta_series.iloc[i-1]
            else:
                beta = np.nan

        beta_series.iloc[i] = beta

        # compute spread; if beta is NaN, preserve previous spread or set NaN
        try:
            if np.isnan(beta):
                # if previous spread exists, repeat it to avoid gaps
                if i > janela and not np.isnan(spread.iloc[i-1]):
                    spread.iloc[i] = spread.iloc[i-1]
                else:
                    spread.iloc[i] = np.nan
            else:
                spread.iloc[i] = aligned_x.iloc[i] - (alpha + beta * aligned_y.iloc[i])
        except Exception:
            spread.iloc[i] = np.nan
    return spread, beta_series

def calcular_zscore_rolante(series: pd.Series, janela: int = 60) -> pd.Series:
    """
    Z-score rolante usando média/desvio até t-1 (shift(1)).
    """
    mean_r = series.rolling(window=janela, min_periods=1).mean().shift(1)
    std_r = series.rolling(window=janela, min_periods=1).std().shift(1)
    return (series - mean_r) / std_r
