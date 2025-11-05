# src/main.py
import argparse
import logging
import os
import polars as pl
import pandas as pd
import warnings
import datetime
import numpy as np

from data import baixar_dados
from pairs_selection_ml import build_feature_label_dataset, train_baseline, infer_topk
from agents.train_drl import train_agent
from utils import calcular_spread_ols, calcular_zscore_rolante
from backtest import simular_backtest

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Define o caminho do cache do dataset de features
DATASET_CACHE_PATH = "../models/feature_dataset_cache.parquet"

def main():
    # parse CLI args
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Load data and build dataset but skip training and backtest')
    parser.add_argument('--log-level', default='INFO', help='Logging level (DEBUG, INFO, WARNING, ERROR)')
    parser.add_argument('--drl-timesteps', type=int, default=50000, help='Total timesteps for DRL agent training')
    parser.add_argument('--force-rebuild', action='store_true', help='Force rebuilding the feature dataset, ignoring cache.') # Novo argumento para forçar reconstrução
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
    
    # Criar a pasta 'models' para o cache, se não existir
    os.makedirs("../models", exist_ok=True)
    
    # prefer conservative cache created by tools/run_download_conservative.py
    # ... (o bloco de cache de preços brutos permanece o mesmo)
    cache_candidates = [
        "../raw_data/prices_all_conservative.parquet",
        "../raw_data/prices_all.parquet",
        "../data_raw/prices_all.parquet",
    ]
    cache = next((p for p in cache_candidates if os.path.exists(p)), cache_candidates[0])

    # =============================
    # 📥 DOWNLOAD / CACHE DE PREÇOS BRUTOS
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

    # Mapeamento e filtragem (mantido o mesmo)
    def safe_name_local(ticker: str) -> str:
        return ticker.replace('/', '_').replace('^', '').replace('=', '_')

    safe_to_original = {safe_name_local(t): t for t in universe}

    rename_map = {col: safe_to_original[col] for col in df.columns if col in safe_to_original}
    if rename_map:
        logger.info(f"Renomeando colunas do cache que correspondem ao universo: {list(rename_map.items())}")
        df = df.rename(columns=rename_map)

    available = set(df.columns)
    present = [t for t in universe if t in available]
    missing = [t for t in universe if t not in available]
    if missing:
        logger.warning(f"Tickers faltando no cache e serão ignorados: {missing}")
    if not present:
        logger.error("Nenhum ticker do universo encontrado no cache. Abortando.")
        return
    universe = present

    # ===============================================
    # 🧠 CONSTRUÇÃO/CACHE DO DATASET DE FEATURES
    # ===============================================
    if os.path.exists(DATASET_CACHE_PATH) and not args.force_rebuild:
        logger.info(f"Usando cache local do dataset de features: {DATASET_CACHE_PATH}")
        dataset = pd.read_parquet(DATASET_CACHE_PATH)
    else:
        # A fase que demora
        logger.info("Construindo dataset de features/labels (rolling windows). Isso pode demorar...")
        # Use o step otimizado 63 para a execução final (ou 21 se o tempo não for problema)
        dataset = build_feature_label_dataset(universe, df, formation_window=252, horizon=90, step=63) 

        # 💾 SALVAR NO CACHE
        try:
            dataset.to_parquet(DATASET_CACHE_PATH)
            logger.info(f"Dataset de features salvo em cache: {DATASET_CACHE_PATH}")
        except Exception as e:
            logger.warning(f"Falha ao salvar o dataset de features em cache: {e}")
            
    # If dry-run, stop after dataset construction
    if args.dry_run:
        logger.info("Dry-run complete: dataset built. Skipping training and backtest as requested.")
        return

    # =============================
    # 🚀 TREINAMENTO BASELINE LGBM
    # =============================
    logger.info("Treinando baseline LightGBM...")
    # ... (O restante do código permanece o mesmo)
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

    # CORREÇÃO CRÍTICA: Sanear o DataFrame de Preços (df) antes de passar para o Ambiente DRL
    # (Este DataFrame alimenta o PairsEnv e gera os spreads/z-scores)
    # Substitui NaN por 0 e Infinitos por valores finitos.
    df = df.fillna(0.0)
    df = df.replace([np.inf, -np.inf], 0.0) # Ou use um valor limite se 0.0 for irrealista
    
    logger.info("Treinando agente DRL (Deep Reinforcement Learning)... isso pode levar um tempo.")
    agent = train_agent(df, pairs, save_path="../models/drl_agent.zip", total_timesteps=args.drl_timesteps)
    logger.info("Treinamento DRL concluído com sucesso.")

    # =============================
    # 📊 BACKTEST PARA TODOS OS PARES SELECIONADOS PELO ML
    # =============================
    logger.info("Executando backtest para todos os pares selecionados pelo baseline...")
    reports_dir = os.getenv('BACKTEST_REPORT_DIR') or os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'backtest_reports'))
    os.makedirs(reports_dir, exist_ok=True)

    summary = []
    ts = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    for (a, b) in pairs:
        pair_name = f"{a}_{b}_{ts}"
        try:
            logger.info(f"Backtesting pair {a} / {b} -> report: {pair_name}")
            spread, beta = calcular_spread_ols(df[a], df[b], janela=60)
            zscore = calcular_zscore_rolante(spread, janela=60)
            equity, metrics = simular_backtest(df[a], df[b], beta, zscore, nome=pair_name, out_dir=reports_dir)
            metrics['pair'] = f"{a}_{b}"
            metrics['report_name'] = pair_name
            summary.append(metrics)
            logger.info(f"Backtest complete for {a}_{b}: {metrics}")
        except Exception as e:
            logger.exception(f"Backtest failed for pair {a}_{b}: {e}")
            summary.append({'pair': f"{a}_{b}", 'error': str(e)})

    # save summary CSV
    try:
        summary_df = pd.DataFrame(summary)
        summary_path = os.path.join(reports_dir, f"summary_{ts}.csv")
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"Summary of backtests saved to: {summary_path}")
    except Exception:
        logger.exception("Failed to write backtest summary CSV.")

if __name__ == "__main__":
    main()