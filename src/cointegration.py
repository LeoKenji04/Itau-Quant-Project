# src/cointegration.py
from statsmodels.tsa.stattools import coint
import pandas as pd
import numpy as np

def testar_cointegracao(preco_x: pd.Series, preco_y: pd.Series) -> float:
    """
    Retorna o p-value do teste Engle-Granger entre preco_x e preco_y.
    """
    x = preco_x.dropna()
    y = preco_y.dropna()
    if x.empty or y.empty:
        return np.nan
    aligned_x, aligned_y = x.align(y, join="inner")
    if len(aligned_x) < 10:
        return np.nan
    _, pvalue, _ = coint(aligned_x, aligned_y)
    return float(pvalue)
