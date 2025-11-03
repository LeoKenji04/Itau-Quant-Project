# src/data.py
import os
import time
import logging
from typing import List, Optional
import polars as pl
import pandas as pd
import yfinance as yf

# ============================================================
# LOGGING CONFIG
# ============================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# FUNÇÃO INTERNA: DOWNLOAD EM LOTES
# ============================================================
def _batch_download(
    tickers: List[str],
    start: str,
    end: str,
    batch_size: int = 5,
    pause: int = 2,
    max_retries: int = 3,
    backoff_factor: float = 2.0
) -> pl.DataFrame:
    """
    Baixa dados do Yahoo Finance em lotes para evitar rate limit (Too Many Requests).

    Args:
        tickers: Lista de tickers a baixar.
        start: Data inicial no formato 'YYYY-MM-DD'.
        end: Data final no formato 'YYYY-MM-DD'.
        batch_size: Número de tickers por requisição.
        pause: Tempo de espera entre lotes (segundos).

    Returns:
        DataFrame Polars com preços ajustados.
    """
    logger.info(f"Baixando {len(tickers)} tickers: {tickers} | {start} -> {end}")
    all_data = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        logger.info(f"Baixando lote: {batch}")

        # Tentativa com retries exponenciais
        success = False
        for attempt in range(1, max_retries + 1):
            try:
                # desativar threads para evitar muitas conexões paralelas que disparam rate limits
                data = yf.download(batch, start=start, end=end, auto_adjust=True, progress=False, threads=False)
                if data is None or getattr(data, 'empty', False):
                    logger.warning(f"Nenhum dado retornado para {batch} (attempt {attempt}/{max_retries})")
                    raise ValueError("Empty result from yfinance")

                # Extrai apenas o fechamento ajustado
                if isinstance(data.columns, pd.MultiIndex):
                    data = data['Close']

                data = data.dropna(how='all')
                df_pl = pl.from_pandas(data.reset_index())
                all_data.append(df_pl)
                success = True
                break

            except Exception as e:
                logger.warning(f"Erro ao baixar lote {batch} (attempt {attempt}/{max_retries}): {e}")
                sleep_for = pause * (backoff_factor ** (attempt - 1))
                logger.info(f"Aguardando {sleep_for:.1f}s antes da próxima tentativa...")
                time.sleep(sleep_for)

        if not success:
            # fallback: baixar ticker a ticker para reduzir carga por requisição
            logger.info(f"Fazendo fallback por ticker para lote: {batch}")
            for tk in batch:
                tk_success = False
                for attempt in range(1, max_retries + 1):
                    try:
                        single = yf.download(tk, start=start, end=end, auto_adjust=True, progress=False, threads=False)
                        if single is None or getattr(single, 'empty', False):
                            logger.warning(f"Nenhum dado retornado para {tk} (attempt {attempt}/{max_retries})")
                            raise ValueError("Empty result from yfinance")

                        if isinstance(single.columns, pd.MultiIndex):
                            single = single['Close']
                        single = single.dropna(how='all')
                        df_pl = pl.from_pandas(single.reset_index())
                        all_data.append(df_pl)
                        tk_success = True
                        break
                    except Exception as e:
                        logger.warning(f"Erro ao baixar {tk} (attempt {attempt}/{max_retries}): {e}")
                        time.sleep(pause * (backoff_factor ** (attempt - 1)))

                # pequena pausa entre tickers
                time.sleep(max(0.5, pause / 2))

        # pausa entre lotes
        time.sleep(pause)

    if not all_data:
        raise ValueError("Nenhum dado retornado pelo Yahoo Finance.")

    df_pl = pl.concat(all_data, how="align")
    logger.info(f"Download concluído: {df_pl.shape}")
    return df_pl


# ============================================================
# FUNÇÃO WRAPPER PRINCIPAL: BAIXAR E CACHEAR DADOS
# ============================================================
def baixar_dados(
    tickers: List[str],
    data_inicial: str,
    data_final: str,
    cache_path: Optional[str] = None,
    # controle de taxa / retries
    batch_size: int = 5,
    pause: int = 2,
    max_retries: int = 3,
    backoff_factor: float = 2.0
) -> pl.DataFrame:
    """
    Função principal para baixar dados do Yahoo Finance com caching.

    Args:
        tickers: Lista de tickers (ex: ['PETR4.SA', 'VALE3.SA']).
        data_inicial: Data inicial ('YYYY-MM-DD').
        data_final: Data final ('YYYY-MM-DD').
        cache_path: Caminho opcional para salvar/ler cache (.parquet).

    Returns:
        DataFrame Polars com os dados baixados.
    """
    if cache_path and os.path.exists(cache_path):
        logger.info(f"Lendo cache existente em {cache_path}")
        return pl.read_parquet(cache_path)

    df_pl = _batch_download(
        tickers,
        start=data_inicial,
        end=data_final,
        batch_size=batch_size,
        pause=pause,
        max_retries=max_retries,
        backoff_factor=backoff_factor,
    )

    # Salva cache local
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        df_pl.write_parquet(cache_path)
        logger.info(f"Dados salvos em cache: {cache_path}")

    return df_pl


# ============================================================
# FUNÇÃO DE CONVERSÃO: POLARS → PANDAS
# ============================================================
def to_pandas(df_pl: pl.DataFrame) -> pd.DataFrame:
    """
    Converte DataFrame Polars para Pandas.
    Necessário pois bibliotecas como LightGBM, statsmodels, matplotlib
    e scikit-learn não suportam Polars nativamente.

    Args:
        df_pl: DataFrame Polars.

    Returns:
        DataFrame Pandas equivalente.
    """
    try:
        df_pd = df_pl.to_pandas()
        # Se existir coluna 'Date', transforma em índice
        if 'Date' in df_pd.columns:
            df_pd = df_pd.set_index('Date')
        return df_pd
    except Exception as e:
        logger.warning(f"Erro ao converter Polars → Pandas: {e}")
        return pd.DataFrame(df_pl)
