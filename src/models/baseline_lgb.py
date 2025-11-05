# src/baseline_lgb.py

import lightgbm as lgb
import pandas as pd
import numpy as np
import joblib
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from lightgbm import early_stopping, log_evaluation

logger = logging.getLogger(__name__)


class BaselineLGB:
    """
    Modelo baseline de aprendizado supervisionado usando LightGBM.
    Treina para identificar pares de ativos com maior potencial de lucro
    com base em features históricas (cointegração, correlação, volatilidade etc.)
    """

    def __init__(self, params=None):
        default_params = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "metric": ["auc", "binary_logloss"],
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
        }
        self.params = params or default_params
        self.model = None

    def train(self, X: pd.DataFrame, y: pd.Series, test_size=0.2, random_state=42):
        """
        Treina o modelo LightGBM.
        X: features de pares
        y: labels (1 = bom par, 0 = ruim)
        """

        logger.info(f"Treinando modelo LightGBM em {X.shape[0]} pares...")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val)

        self.model = lgb.train(
            self.params,
            train_data,
            valid_sets=[train_data, val_data],
            num_boost_round=500,
            callbacks=[
                early_stopping(stopping_rounds=50, verbose=False), 
                log_evaluation(period=50)                         
            ]
        )

        y_pred = self.model.predict(X_val)
        auc = roc_auc_score(y_val, y_pred)
        acc = accuracy_score(y_val, (y_pred > 0.5).astype(int))
        logger.info(f"AUC: {auc:.3f} | Accuracy: {acc:.3f}")

        return {"AUC": auc, "Accuracy": acc}

    def predict_proba(self, X_new: pd.DataFrame) -> np.ndarray:
        """Retorna a probabilidade do par ser bom."""
        if self.model is None:
            raise ValueError("Modelo não treinado.")
        return self.model.predict(X_new)

    def save_model(self, path="models/baseline_lgb.pkl"):
        """Salva o modelo LightGBM treinado."""
        if self.model is None:
            raise ValueError("Modelo não treinado.")
        joblib.dump(self.model, path)
        logger.info(f"Modelo salvo em {path}")

    def load_model(self, path="models/baseline_lgb.pkl"):
        """Carrega modelo treinado."""
        self.model = joblib.load(path)
        logger.info(f"Modelo carregado de {path}")
