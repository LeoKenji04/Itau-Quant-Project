import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_DIR = os.path.join(ROOT, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
    print('Inserted src dir into sys.path ->', SRC_DIR)

import logging
from pairs_selection_ml import build_feature_label_dataset
from features import pair_features  # ensure features import path resolves when run from tools/
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def main():
    cache = os.path.join(ROOT, 'raw_data', 'prices_all_conservative.parquet')
    if not os.path.exists(cache):
        logger.warning('Cache not found: %s — falling back to synthetic sample for quick dry-run', cache)
        # build a small synthetic DataFrame: business days, 6 tickers
        import numpy as np
        dates = pd.date_range(end=pd.Timestamp.today(), periods=800, freq='B')
        universe = ["PETR4.SA","VALE3.SA","ITUB4.SA","ABEV3.SA","SUZB3.SA","WEGE3.SA"]
        rng = np.random.default_rng(42)
        data = {t: 10.0 + rng.standard_normal(len(dates)).cumsum() for t in universe}
        df = pd.DataFrame(data, index=dates)
        logger.info('Synthetic sample created: %s x %d', df.shape, len(universe))

    else:
        logger.info('Loading cache %s', cache)
        # read with polars then convert to pandas (as main does)
        import polars as pl
        df_pl = pl.read_parquet(cache)
        df = df_pl.to_pandas()

    # reduce universe and timeframe for quick test
    universe = df.columns.tolist()[:6]
    logger.info('Using reduced universe: %s', universe)

    # take a recent slice to speed up
    df_small = df.tail(600)

    logger.info('Running build_feature_label_dataset on small sample')
    ds = build_feature_label_dataset(universe, df_small, formation_window=60, horizon=21, step=7)
    logger.info('Quick dry run complete; dataset length: %d', len(ds))

if __name__ == '__main__':
    main()
