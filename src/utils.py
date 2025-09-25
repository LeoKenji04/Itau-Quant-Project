import pandas as pd
import numpy as np
import statsmodels.api as sm

def calcular_spread_ols(preco_x, preco_y, janela):
    """
    Calcula o spread usando regressão rolante OLS: X = beta * Y + alpha.
    O spread é os resíduos: X - (beta * Y + alpha).
    """

    spread = pd.Series(index = preco_x.index, dtype = float)
    beta_series = pd.Series(index = preco_x.index, dtype = float)

    for i in range(janela, len(preco_x)):
        # Janela de dados i-1 para evitar look-ahead bias
        y_window = preco_y.iloc[i - janela:i]
        x_window = preco_x.iloc[i - janela:i]

        # Adiciona o intecepto para a regressão
        model = sm.OLS(x_window, sm.add_constant(y_window))
        result = model.fit()
        
        # Definindo o Beta (estimador de Y) e o Alpha (constante de intercepto)
        beta = result.params[1]
        alpha = result.params[0]

        # Calcula o spread para o dia atual (i) usando os parâmentros estimados até i-1
        spread.iloc[i] = preco_x.iloc[i] - (alpha + beta * preco_y.iloc[i])
        beta_series.iloc[i] = beta

    return spread, beta_series

def calcular_zscore(series, janela):
    
    media = series.rolling(window = janela, min_periods = 1).mean()
    desvio = series.rolling(window = janela, min_periods = 1).std()

    # Normaliza a média e desvio de d0 com base nos valores de d-1 
    media_ontem = media.shift(1)
    desvio_ontem = desvio.shift(1)
    zscore = (series - media_ontem) / desvio_ontem
    return zscore