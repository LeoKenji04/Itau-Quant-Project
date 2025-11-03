import sys, os, traceback

# Ensure project root is on sys.path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

print('Using python:', sys.executable)

mods = ['torch_scatter','torch_sparse','torch_cluster','torch_spline_conv']
for m in mods:
    try:
        __import__(m)
        print(m, 'OK')
    except Exception:
        print(m, 'ERR')
        traceback.print_exc()

print('\nTesting torch_geometric.nn import:')
try:
    from torch_geometric.nn import GATConv
    print('GATConv import OK')
except Exception:
    print('GATConv import ERR')
    traceback.print_exc()

print('\nDone')
