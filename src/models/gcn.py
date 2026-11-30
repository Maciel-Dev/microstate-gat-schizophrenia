"""GCN baseline used to quantify the contribution of the GAT attention
mechanism (anteprojeto §3.2.3, item 2 da lista comparativa)."""
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, global_mean_pool


class GCNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, n_classes: int = 2,
                 dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x, edge_index, batch, edge_attr=None):
        # GCNConv accepts an edge_weight scalar (the PCC/PLV magnitude works well here).
        # No v2 a aresta tem vários atributos; o peso é o da 1ª coluna escolhida.
        if edge_attr is not None and edge_attr.dim() == 2:
            edge_attr = edge_attr[:, 0]
        ew = edge_attr.abs() if edge_attr is not None else None
        h = F.relu(self.conv1(x, edge_index, edge_weight=ew))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index, edge_weight=ew))
        z = global_mean_pool(h, batch)
        return self.head(z)
