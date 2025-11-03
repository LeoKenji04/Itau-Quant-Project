import sys, traceback, os

# Ensure project root is on sys.path so `import src...` works when running this script from tools/
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
    print('Inserted project root into sys.path ->', ROOT)

print('Running check_imports.py with', sys.executable)

modules = [
    'numpy','pandas','polars','statsmodels','yfinance','sklearn','lightgbm','xgboost',
    'torch','stable_baselines3','gym','ta','vectorbt','shap','requests','bs4','ccxt',
    'python_dotenv','dask'
]

for m in modules:
    try:
        mod = __import__(m)
        vers = getattr(mod, '__version__', getattr(mod, 'VERSION', 'no __version__'))
        print(f'OK {m} -> {vers}')
    except Exception as e:
        print(f'ERR {m} -> {type(e).__name__}: {e}')

print('\n-- Project imports --')
try:
    from src.utils import calcular_spread_ols, calcular_zscore_rolante
    print('OK src.utils')
except Exception as e:
    print('ERR src.utils ->', type(e).__name__, e)

try:
    import src.features as feats
    print('OK src.features')
    import pandas as pd, numpy as np
    dates = pd.date_range('2020-01-01', periods=200)
    prices = pd.DataFrame({'A': np.cumsum(np.random.randn(200))+100, 'B': np.cumsum(np.random.randn(200))+50}, index=dates)
    print('Calling pair_features...')
    res = feats.pair_features(prices, 'A', 'B', ols_window=60)
    print('pair_features returned:', type(res))
    if isinstance(res, dict):
        print('keys:', list(res.keys()))
except Exception as e:
    tb = traceback.format_exc()
    print('ERR importing or running src.features:\n', tb)

print('\nDone.')
