# src/models/gat_model.py
# NOTE: PyG may not be installed. This is an optional advanced module.
try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch_geometric.nn import GATConv
    HAS_PYG = True
except Exception:
    HAS_PYG = False

if HAS_PYG:
    class GATEncoder(nn.Module):
        def __init__(self, in_channels, hidden_channels=64, num_layers=2, heads=4):
            super().__init__()
            self.convs = nn.ModuleList()
            self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, concat=True))
            for _ in range(num_layers-1):
                self.convs.append(GATConv(hidden_channels*heads, hidden_channels, heads=heads, concat=True))
            self.readout = nn.Linear(hidden_channels*heads, hidden_channels)

        def forward(self, x, edge_index, edge_attr=None):
            for conv in self.convs:
                x = F.elu(conv(x, edge_index))
            x = self.readout(x)
            return x

    class PairScorer(nn.Module):
        def __init__(self, emb_dim, hidden=64):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(emb_dim*2, hidden), nn.ReLU(), nn.Linear(hidden,1))
        def forward(self, u_emb, v_emb):
            x = torch.cat([u_emb, v_emb], dim=-1)
            return self.mlp(x).squeeze(-1)
else:
    # fallback placeholders
    class GATEncoder:
        def __init__(self, *a, **k):
            raise RuntimeError("PyG not installed. Install torch-geometric to use GAT model.")
    class PairScorer:
        def __init__(self, *a, **k):
            pass
