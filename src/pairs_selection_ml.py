# src/pairs_selection_ml.py

import os
import pandas as pd
import numpy as np
import joblib
import logging
from typing import List, Tuple

from features import pair_features
from data import baixar_dados, to_pandas
from backtest import simular_backtest
from utils import calcular_spread_ols, calcular_zscore_rolante
from models.baseline_lgb import BaselineLGB

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ============================================================
# 1️⃣ Construção do dataset supervisionado (features + label)
# ============================================================
def build_feature_label_dataset(universe: List[str],
                                prices_df: pd.DataFrame,
                                formation_window: int = 252,
                                horizon: int = 90,
                                step: int = 21) -> pd.DataFrame:
    """
    Cria dataset supervisionado para seleção de pares via ML.

    Para cada janela de formação, calcula features estatísticas dos pares
    (cointegração, correlação, beta, volatilidade, etc.) e rotula o par com
    base no desempenho futuro (Sharpe Ratio em backtest simplificado).

    Parameters
    ----------
    universe : list[str]
        Lista de tickers do universo de ativos.
    prices_df : pd.DataFrame
        DataFrame de preços ajustados.
    formation_window : int
        Janela de formação (dias).
    horizon : int
        Horizonte futuro (dias).
    step : int
        Passo entre janelas (dias).

    Returns
    -------
    df : pd.DataFrame
        Dataset com features e label (Sharpe futuro).
    """
    prices_df = prices_df.copy()
    dates = prices_df.index
    start = formation_window
    rows = []

    logger.info(f"Iniciando construção do dataset supervisionado: "
                f"{len(universe)} ativos | janela={formation_window} | horizonte={horizon}")

    for end_idx in range(start, len(dates) - horizon, step):
        formation_end = dates[end_idx]
        window_prices = prices_df.loc[:formation_end].iloc[-formation_window:]
        future_prices = prices_df.loc[formation_end:].iloc[:horizon + 1]

        for i in range(len(universe)):
            for j in range(i + 1, len(universe)):
                a, b = universe[i], universe[j]

                # 1️⃣ Cálculo das features do par
                feats = pair_features(window_prices, a, b, ols_window=60)
                if not feats:
                    continue

                # 2️⃣ Geração do label via mini-backtest no horizonte futuro
                try:
                    spread_form, beta_form = calcular_spread_ols(window_prices[a], window_prices[b], janela=60)
                    last_beta = beta_form.dropna().iloc[-1] if beta_form.dropna().size > 0 else 1.0
                    beta_future = pd.Series(index=future_prices.index, data=last_beta)

                    # Calcula z-score projetado
                    spread_extended = pd.concat([spread_form, pd.Series(index=future_prices.index)], axis=0)
                    z_future = calcular_zscore_rolante(spread_extended, janela=60).dropna()

                    # Executa backtest no período futuro (rótulo = Sharpe futuro)
                    _, metrics = simular_backtest(future_prices[a], future_prices[b],
                                                  beta_future, z_future)
                    label = metrics.get("Sharpe", 0.0)
                except Exception as e:
                    logger.debug(f"Falha ao gerar label para {a}-{b}: {e}")
                    label = 0.0

                feats["a"] = a
                feats["b"] = b
                feats["pair"] = f"{a}_{b}"
                feats["formation_end"] = formation_end
                feats["label"] = label

                rows.append(feats)

    df = pd.DataFrame(rows)
    logger.info(f"Dataset supervisionado gerado com {len(df)} pares e {df.shape[1]} features.")
    return df


# ============================================================
# 2️⃣ Treinamento do modelo baseline supervisionado (LightGBM)
# ============================================================
def train_baseline(df: pd.DataFrame,
                   model_path: str = "../models/lgb_baseline.pkl") -> Tuple[BaselineLGB, dict]:
    """
    Treina modelo LightGBM (BaselineLGB) para prever o Sharpe futuro dos pares.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset com features + label.
    model_path : str
        Caminho para salvar o modelo treinado.

    Returns
    -------
    model : BaselineLGB
        Modelo treinado.
    metrics : dict
        Métricas de validação.
    """
    df = df.dropna(subset=["label"])
    y = df["label"]
    X = df.drop(columns=["pair", "a", "b", "formation_end", "label"]).fillna(0)

    model = BaselineLGB()
    metrics = model.train(X, y)
    model.save_model(model_path)

    logger.info(f"Modelo supervisionado salvo em {model_path} | AUC={metrics.get('AUC',0):.3f}")
    return model, metrics

# ============================================================
# 3️⃣ Inferência dos top-k pares atuais (produção)
# ============================================================
def infer_topk(model_path: str,
               prices_df: pd.DataFrame,
               universe: List[str],
               k: int = 5) -> pd.DataFrame:
    
    # ... (código de inicialização do modelo)
    
    model = BaselineLGB()
    model.load_model(model_path)
    
    # Define as colunas de identificação para REMOÇÃO
    ID_COLS = ["pair", "a", "b", "formation_end"] # Essas são as colunas NÃO-numéricas
    
    rows = []
    for i in range(len(universe)):
        for j in range(i + 1, len(universe)):
            a, b = universe[i], universe[j]
            feats = pair_features(prices_df, a, b, ols_window=60)
            if not feats:
                continue

            # 1. Cria o DataFrame temporário (X)
            X = pd.DataFrame([feats])
            
            # 2. REMOVE as colunas de texto (IDs)
            # Remove as colunas que são strings (a, b, pair) para o modelo LGBM
            X = X.drop(columns=[col for col in ID_COLS if col in X.columns])
            
            # 3. Reindexa/Garante Ordem das Features e Trata NaN
            # Usa as feature_names salvas no modelo LGBM treinado para garantir que X tenha as colunas corretas na ordem correta
            if hasattr(model.model, "feature_name_"):
                # O LightGBM armazena a lista de features em .feature_name_
                X = X.reindex(columns=model.model.feature_name_, fill_value=0)
            
            X = X.fillna(0) # Trata qualquer NaN remanescente
            
            # 4. Inferência (Score)
            score = model.predict_proba(X)[0]
            
            rows.append({"pair": f"{a}_{b}", "score": float(score)})

    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    df_top = df.head(k)

    logger.info(f"Top-{k} pares selecionados:\n{df_top}")
    return df_top