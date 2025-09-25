from statsmodels.tsa.stattools import coint
import pandas as pd

def testar_cointegracao(preco_x, preco_y):
    """
    Hipótese nula: Não há cointegração entre as séries
    Isso significa que um P-valor menor que 0.05, rejeita-se a hipótese nula e há cointegração entre as séries
    """
    # Limpando os valores da base
    preco_x_clean = preco_x.dropna()
    preco_y_clean = preco_y.dropna()

    # Padronizando índice
    aligned_x, aligned_y = preco_x_clean.align(preco_y_clean, join = 'inner')

    score, pvalue, _ = coint(aligned_x, aligned_y)
    return pvalue