# src/main.py
import argparse
import logging
import os
import polars as pl
import pandas as pd
import warnings

from data import baixar_dados
from pairs_selection_ml import build_feature_label_dataset, train_baseline, infer_topk
from agents.train_drl import train_agent
from utils import calcular_spread_ols, calcular_zscore_rolante
from backtest import simular_backtest

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    # parse CLI args
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Load data and build dataset but skip training and backtest')
    parser.add_argument('--log-level', default='INFO', help='Logging level (DEBUG, INFO, WARNING, ERROR)')
    args = parser.parse_args()

    # configure warnings and logging
    # suppress pandas chained assignment warnings (these were flooding the terminal)
    pd.options.mode.chained_assignment = None
    warnings.filterwarnings('ignore', category=Warning)

    logging.getLogger().setLevel(args.log_level)

    # =============================
    # ⚙️ CONFIGURAÇÕES INICIAIS
    # =============================
    universe = [
        "PETR4.SA", "VALE3.SA", "ITUB4.SA", "ABEV3.SA", "SUZB3.SA", "WEGE3.SA",
        "PICK", "BZ=F", "GC=F", "HG=F", "ZC=F",
        "USDBRL=X", "DXY", "^TNX", "^BVSP", "SPY"
    ]
    data_inicio = "2015-01-01"
    data_fim = "2025-10-31"
    # prefer conservative cache created by tools/run_download_conservative.py
    cache_candidates = [
        "../raw_data/prices_all_conservative.parquet",
        "../raw_data/prices_all.parquet",
        "../data_raw/prices_all.parquet",
    ]
    cache = next((p for p in cache_candidates if os.path.exists(p)), cache_candidates[0])

    # =============================
    # 📥 DOWNLOAD / CACHE
    # =============================
    if os.path.exists(cache):
        logger.info("Usando cache local de preços.")
        df_pl = pl.read_parquet(cache)
    else:
        logger.info("Nenhum cache encontrado. Baixando dados do Yahoo Finance (modo conservador)...")
        df_pl = baixar_dados(
            universe,
            data_inicio,
            data_fim,
            cache_path=cache,
            batch_size=1,
            pause=5,
            max_retries=5,
            backoff_factor=2.0,
        )

    # Converte Polars -> Pandas para compatibilidade
    df = df_pl.to_pandas()

    # =============================
    # 🧠 CONSTRUÇÃO DO DATASET (ML)
    # =============================
    logger.info("Construindo dataset de features/labels (rolling windows). Isso pode demorar...")
    dataset = build_feature_label_dataset(universe, df, formation_window=252, horizon=90, step=21)

    os.makedirs("../models", exist_ok=True)

    # If dry-run, stop after dataset construction
    if args.dry_run:
        logger.info("Dry-run complete: dataset built. Skipping training and backtest as requested.")
        return

    # =============================
    # 🚀 TREINAMENTO BASELINE LGBM
    # =============================
    logger.info("Treinando baseline LightGBM...")
    model = train_baseline(dataset, model_path="../models/lgb_baseline.pkl")

    # =============================
    # 🔍 INFERÊNCIA DOS MELHORES PARES
    # =============================
    logger.info("Calculando top-K pares atuais via baseline...")
    topk = infer_topk("../models/lgb_baseline.pkl", df.iloc[-252:], universe, k=5)
    logger.info(f"Top-k selecionados:\n{topk}")

    # =============================
    # 🧩 SELEÇÃO DE PARES E DRL TRAINING
    # =============================
    pairs = [tuple(x.split("_")) for x in topk['pair'].tolist()]

    logger.info("Treinando agente DRL (Deep Reinforcement Learning)... isso pode levar um tempo.")
    agent = train_agent(df, pairs, save_path="../models/drl_agent.zip", total_timesteps=50_000)
    logger.info("Treinamento DRL concluído com sucesso.")

    # =============================
    # 📊 BACKTEST RÁPIDO PARA COMPARAR
    # =============================
    a, b = pairs[0]
    spread, beta = calcular_spread_ols(df[a], df[b], janela=60)
    zscore = calcular_zscore_rolante(spread, janela=60)
    equity, metrics = simular_backtest(df[a], df[b], beta, zscore)
    logger.info(f"Backtest pair {a}_{b}: {metrics}")

if __name__ == "__main__":
    main()
