import logging
import sys, os

# Ensure repo root on sys.path so `from src.data import ...` works when running from tools/
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
    print('Inserted project root into sys.path ->', ROOT)

from src.data import baixar_dados

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    universe = [
        "PETR4.SA","VALE3.SA","ITUB4.SA","ABEV3.SA","SUZB3.SA","WEGE3.SA",
        "PICK","BZ=F","GC=F","HG=F","ZC=F","USDBRL=X","DXY","^TNX","^BVSP","SPY","EWZ"
    ]

    cache_abs = os.path.join(ROOT, 'raw_data', 'prices_all_conservative.parquet')

    try:
        # Conservative settings to avoid YF rate limits: serial requests, long pause, more retries
        df_pl = baixar_dados(
            universe,
            "2015-01-01",
            "2025-10-31",
            cache_path=cache_abs,
            batch_size=1,
            pause=20,              # seconds between requests
            max_retries=6,
            backoff_factor=2.5,
        )
        logger.info(f"Download finalizado. Shape: {df_pl.shape}")
        logger.info(f"Cache saved to: {cache_abs}")
    except Exception as e:
        logger.error(f"Falha no download conservador: {e}")

if __name__ == '__main__':
    main()
