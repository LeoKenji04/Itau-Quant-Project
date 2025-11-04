"""Incremental downloader: download one ticker at a time, save per-ticker parquet,
and update a combined prices_all_conservative.parquet incrementally.

This is designed to be robust against Yahoo Finance rate-limits by:
- downloading serially (one ticker at a time)
- using retries with exponential backoff
- adding optional jitter between requests
- saving each ticker immediately to disk so partial progress is preserved

Usage (quick smoke test):
  python incremental_downloader.py --sample 2 --pause 2 --jitter 1

For a full run prefer larger `pause` (15-30s) and `max_retries` > 4.
"""
import argparse
import logging
import os
import sys
import time
import random
from typing import List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
    print('Inserted project root into sys.path ->', ROOT)

import yfinance as yf
import pandas as pd
import requests
import contextlib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def safe_name(ticker: str) -> str:
    # create filesystem-safe name
    return ticker.replace('/', '_').replace('^', '').replace('=', '_')

@contextlib.contextmanager
def _with_temporary_env(env_vars: dict):
    """Context manager to temporarily set os.environ values and restore after.
    env_vars: dict of env var -> value. If value is None the var is removed.
    """
    old = {}
    try:
        for k, v in env_vars.items():
            old[k] = os.environ.get(k)
            if v is None:
                if k in os.environ:
                    del os.environ[k]
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                if k in os.environ:
                    del os.environ[k]
            else:
                os.environ[k] = v


def _load_proxies_from_file(path: str):
    """Load proxies from a newline-separated file. Lines starting with # or empty are skipped.
    Proxies should be full URLs like 'http://host:port' or 'socks5h://host:port'.
    Returns a list of proxy strings.
    """
    if not path:
        return []
    res = []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                res.append(line)
    except Exception:
        logger.warning(f"Could not read proxies file: {path}")
    return res


def download_ticker(ticker: str, start: str, end: str, max_retries: int, backoff_factor: float, pause: float,
                    proxies: List[str] = None, use_tor: bool = False) -> pd.DataFrame:
    """Download a single ticker with retries and exponential backoff.
    Adds optional proxy rotation and Tor support. Returns a pandas DataFrame with Date index and at least a 'Close' column.
    Raises Exception if all attempts fail.
    """
    # prepare proxies list
    proxies = proxies or []
    if use_tor:
        # default Tor SOCKS proxy on localhost
        proxies = proxies or ["socks5h://127.0.0.1:9050"]

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Downloading {ticker} (attempt {attempt}/{max_retries})")

            # choose proxy for this attempt: first attempt tries direct, subsequent attempts rotate proxies
            proxy_to_use = None
            if attempt > 1 and proxies:
                proxy_to_use = proxies[(attempt - 2) % len(proxies)]

            # If we have a proxy, temporarily set env vars so yfinance/requests honors it.
            env = {}
            if proxy_to_use:
                env = {
                    'HTTP_PROXY': proxy_to_use,
                    'HTTPS_PROXY': proxy_to_use,
                }

            # Use temporary env if any proxy is set
            if env:
                with _with_temporary_env(env):
                    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            else:
                df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)

            if df is None or getattr(df, 'empty', False):
                raise ValueError("Empty result from yfinance")

            # if multiindex (when batch), select Close
            if isinstance(df.columns, pd.MultiIndex):
                df = df['Close']

            # if a Series returned, convert to DataFrame
            if isinstance(df, pd.Series):
                df = df.to_frame(name='Close')

            # ensure Date as column/index
            if not isinstance(df.index, pd.DatetimeIndex):
                if 'Date' in df.columns:
                    df = df.reset_index().set_index('Date')

            # keep only Close column
            if 'Close' in df.columns:
                df = df[['Close']]

            # drop rows with all NaNs
            df = df.dropna(how='all')
            return df

        except Exception as e:
            msg = str(e)
            logger.warning(f"Error downloading {ticker} (attempt {attempt}): {msg}")
            # Simple heuristic to detect blocking: 403/blocked keywords
            if any(k in msg.lower() for k in ('403', 'forbidden', 'blocked', 'unusual traffic', 'captcha')):
                logger.info("Detected possible IP block or captcha from provider. Will attempt proxies if available.")

            if attempt == max_retries:
                raise
            sleep_for = pause * (backoff_factor ** (attempt - 1))
            logger.info(f"Sleeping {sleep_for:.1f}s before retrying {ticker}...")
            time.sleep(sleep_for)


def write_per_ticker(df: pd.DataFrame, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Save with pandas/parquet
    df.to_parquet(out_path, index=True)
    logger.info(f"Saved ticker parquet: {out_path} (rows={len(df)})")


def build_master(raw_dir: str, master_path: str):
    """Read all per-ticker parquets in raw_dir and build a wide master dataframe.
    Master will have Date index and one column per ticker (Close values).
    """
    files = [f for f in os.listdir(raw_dir) if f.endswith('.parquet') and f != os.path.basename(master_path)]
    if not files:
        logger.info("No per-ticker files found to build master.")
        return

    master = None
    for fn in files:
        ticker = fn.replace('.parquet', '')
        path = os.path.join(raw_dir, fn)
        try:
            df = pd.read_parquet(path)
            # ensure index is datetime
            if 'Date' in df.columns:
                df = df.set_index('Date')
            if 'Close' in df.columns:
                s = df['Close'].rename(ticker)
            else:
                # if only one column, take it
                s = df.iloc[:, 0].rename(ticker)

            if master is None:
                master = s.to_frame()
            else:
                master = master.join(s, how='outer')
        except Exception as e:
            logger.warning(f"Failed reading per-ticker file {path}: {e}")

    if master is not None:
        # sort index
        master = master.sort_index()
        os.makedirs(os.path.dirname(master_path), exist_ok=True)
        master.to_parquet(master_path, index=True)
        logger.info(f"Master saved: {master_path} (shape={master.shape})")


def incremental_download(
    universe: List[str],
    start: str,
    end: str,
    raw_dir: str,
    master_path: str,
    pause: float = 20.0,
    jitter: float = 0.0,
    max_retries: int = 6,
    backoff_factor: float = 2.5,
    sample: int = None,
    proxies: List[str] = None,
    use_tor: bool = False,
):
    os.makedirs(raw_dir, exist_ok=True)
    to_process = universe if sample is None else universe[:sample]

    for ticker in to_process:
        safe = safe_name(ticker)
        out_path = os.path.join(raw_dir, f"{safe}.parquet")
        if os.path.exists(out_path):
            logger.info(f"Per-ticker file exists, skipping: {out_path}")
            continue

        try:
            df = download_ticker(ticker, start, end, max_retries=max_retries, backoff_factor=backoff_factor, pause=pause,
                                 proxies=proxies, use_tor=use_tor)
            write_per_ticker(df, out_path)
        except Exception as e:
            logger.error(f"Failed to download {ticker} after {max_retries} attempts: {e}")

        # jittered pause between tickers
        sleep_for = pause + random.uniform(0, jitter)
        logger.info(f"Sleeping {sleep_for:.1f}s before next ticker...")
        time.sleep(sleep_for)

        # update master after each ticker so progress is incremental
        try:
            build_master(raw_dir, master_path)
        except Exception as e:
            logger.warning(f"Failed to update master after {ticker}: {e}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--sample', type=int, default=None, help='If set, only process first N tickers (smoke test)')
    p.add_argument('--pause', type=float, default=20.0, help='Base pause between tickers (seconds)')
    p.add_argument('--jitter', type=float, default=0.0, help='Max random jitter to add to pause (seconds)')
    p.add_argument('--start', type=str, default='2015-01-01')
    p.add_argument('--end', type=str, default='2025-10-31')
    p.add_argument('--raw-dir', type=str, default=os.path.join(ROOT, 'raw_data'))
    p.add_argument('--max-retries', type=int, default=6)
    p.add_argument('--backoff-factor', type=float, default=2.5)
    p.add_argument('--proxies-file', type=str, default=None, help='Path to newline-separated file with proxy URLs (http/socks)')
    p.add_argument('--use-tor', action='store_true', help='Route requests through local Tor SOCKS proxy (127.0.0.1:9050)')
    return p.parse_args()


def main():
    args = parse_args()

    universe = [
        "PETR4.SA","VALE3.SA","ITUB4.SA","ABEV3.SA","SUZB3.SA","WEGE3.SA",
        "PICK","BZ=F","GC=F","HG=F","ZC=F","USDBRL=X","DXY","^TNX","^BVSP","SPY",
    ]

    master_path = os.path.join(args.raw_dir, 'prices_all_conservative.parquet')

    # load proxies if provided
    proxies = _load_proxies_from_file(args.proxies_file) if getattr(args, 'proxies_file', None) else None

    incremental_download(
        universe=universe,
        start=args.start,
        end=args.end,
        raw_dir=args.raw_dir,
        master_path=master_path,
        pause=args.pause,
        jitter=args.jitter,
        max_retries=args.max_retries,
        backoff_factor=args.backoff_factor,
        sample=args.sample,
        proxies=proxies,
        use_tor=getattr(args, 'use_tor', False),
    )


if __name__ == '__main__':
    main()
