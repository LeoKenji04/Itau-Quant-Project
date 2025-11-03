"""Create synthetic price data (per-ticker parquet + master parquet) for quick local testing.

Generates a reproducible geometric random-walk for each ticker and saves:
- raw_data/{safe_ticker}.parquet (Date index, Close column)
- raw_data/prices_all_conservative.parquet (master wide format: Date x tickers)

Usage:
  python create_sample_data.py --n 5 --start 2015-01-01 --end 2025-10-31
"""
import os
import sys
from pathlib import Path
import argparse
import logging
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def safe_name(ticker: str) -> str:
    return ticker.replace('/', '_').replace('^', '').replace('=', '_')


def synth_prices(n_days: int, start_price: float = 10.0, mu: float = 0.0001, sigma: float = 0.02, seed: int = None):
    rng = np.random.default_rng(seed)
    # geometric Brownian motion increments
    increments = rng.normal(loc=mu, scale=sigma, size=n_days)
    log_prices = np.log(start_price) + np.cumsum(increments)
    prices = np.exp(log_prices)
    return prices


def build_sample(universe, start, end, raw_dir: Path):
    dates = pd.date_range(start=start, end=end, freq='B')
    n = len(dates)
    master = pd.DataFrame(index=dates)

    for i, tk in enumerate(universe):
        seed = 1000 + i
        prices = synth_prices(n, start_price=10.0 + i, seed=seed)
        df = pd.DataFrame({'Date': dates, 'Close': prices}).set_index('Date')
        fn = raw_dir / f"{safe_name(tk)}.parquet"
        fn.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(fn)
        logger.info(f"Wrote sample per-ticker: {fn} (rows={len(df)})")
        master[tk] = df['Close']

    master = master.sort_index()
    master_fn = raw_dir / 'prices_all_conservative.parquet'
    master.to_parquet(master_fn)
    logger.info(f"Wrote master sample: {master_fn} (shape={master.shape})")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=5, help='How many tickers from the default universe to synthesize')
    p.add_argument('--start', type=str, default='2015-01-01')
    p.add_argument('--end', type=str, default='2025-10-31')
    p.add_argument('--raw-dir', type=str, default=str(ROOT / 'raw_data'))
    return p.parse_args()


def main():
    args = parse_args()
    universe = [
        "PETR4.SA","VALE3.SA","ITUB4.SA","ABEV3.SA","SUZB3.SA","WEGE3.SA",
        "PICK","BZ=F","GC=F","HG=F","ZC=F","USDBRL=X","DXY","^TNX","^BVSP","SPY","EWZ"
    ]
    sample = universe[:args.n]
    raw_dir = Path(args.raw_dir)
    build_sample(sample, args.start, args.end, raw_dir)


if __name__ == '__main__':
    main()
