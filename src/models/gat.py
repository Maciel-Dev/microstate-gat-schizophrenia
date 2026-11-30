"""Graph Attention Network classifier — anteprojeto §3.2.3 / fig. 5.

Two GAT layers → Global Pool → MLP → Softmax.
Edge weights (PCC/PLV) are passed to GATv2 as edge attributes when provided.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv, TransformerConv, global_max_pool, global_mean_pool


class GATClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32, n_heads: int = 4,
                 n_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GATv2Conv(in_dim, hidden_dim, heads=n_heads,
                               dropout=dropout, edge_dim=1, add_self_loops=True)
        self.norm1 = nn.LayerNorm(hidden_dim * n_heads)
        self.conv2 = GATv2Conv(hidden_dim * n_heads, hidden_dim, heads=1,
                               concat=False, dropout=dropout, edge_dim=1,
                               add_self_loops=True)
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x, edge_index, batch, edge_attr=None):
        ea = edge_attr.unsqueeze(-1) if edge_attr is not None else None
        h = self.conv1(x, edge_index, edge_attr=ea)
        h = F.leaky_relu(self.norm1(h), 0.2)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index, edge_attr=ea)
        h = F.leaky_relu(h, 0.2)
        z = global_mean_pool(h, batch)
        return self.head(z)


class GATv2Net(nn.Module):
    """GAT do pipeline v2: nós com identidade, arestas multibanda, residual.

    Diferenças em relação ao `GATClassifier`:

    * **identidade do eletrodo.** Com a montagem fixa de 16 canais, cada nó ganha
      um embedding aprendido da sua posição. Sem isso o GAT é invariante a
      permutação: não distingue teta em F3 de teta em O1, e a topografia é
      metade da literatura de EEG em esquizofrenia.
    * **aresta com vários atributos** (PCC + PLV/wPLI por banda): a atenção pode
      pesar a sincronia em alfa de um jeito e em gama de outro, em vez de receber
      um único número de banda larga.
    * **blocos residuais com LayerNorm**, que deixam empilhar 3 camadas sem o
      sinal do nó se diluir na média dos vizinhos (over-smoothing).
    * **leitura** média + máximo (`meanmax`; a média sozinha apaga um eletrodo que
      destoa) ou, como a montagem é fixa, os 16 nós concatenados em ordem
      (`flatten`), que preserva *qual* eletrodo carrega o sinal.
    """

    def __init__(self, in_dim: int, edge_dim: int, n_nodes: int = 16,
                 hidden_dim: int = 64, n_heads: int = 4, n_layers: int = 3,
                 dropout: float = 0.3, attn_dropout: float = 0.1,
                 node_emb_dim: int = 16, readout: str = "flatten", n_classes: int = 2,
                 conv: str = "gatv2", edge_readout_dim: int = 0):
        super().__init__()
        if hidden_dim % n_heads:
            raise ValueError("hidden_dim precisa ser múltiplo de n_heads")
        self.n_nodes = n_nodes
        self.node_emb = nn.Embedding(n_nodes, node_emb_dim) if node_emb_dim else None
        self.inp = nn.Linear(in_dim + (node_emb_dim or 0), hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        if conv not in ("gatv2", "transformer"):
            raise ValueError(conv)
        for _ in range(n_layers):
            if conv == "transformer":
                # atenção em que o atributo da aresta entra também na mensagem (Shi et al., 2021);
                # no GATv2 ele só modula o coeficiente de atenção
                self.convs.append(TransformerConv(hidden_dim, hidden_dim // n_heads, heads=n_heads,
                                                  concat=True, dropout=attn_dropout,
                                                  edge_dim=edge_dim if edge_dim else None))
            else:
                self.convs.append(GATv2Conv(hidden_dim, hidden_dim // n_heads, heads=n_heads,
                                            concat=True, dropout=attn_dropout,
                                            edge_dim=edge_dim if edge_dim else None,
                                            add_self_loops=True))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = dropout
        if readout not in ("meanmax", "flatten"):
            raise ValueError(readout)
        self.readout = readout
        z_dim = 2 * hidden_dim if readout == "meanmax" else n_nodes * hidden_dim
        self.head = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
        # leitura linear direta das medidas de conexão do grafo, somada aos logits (opcional). Inicia em zero: a rede
        # começa idêntica à sem leitura. O gerador aleatório é restaurado para o resto da rede iniciar igual.
        self.edge_lin = None
        if edge_readout_dim:
            estado = torch.get_rng_state()
            self.edge_lin = nn.Linear(edge_readout_dim, n_classes)
            torch.set_rng_state(estado)
            nn.init.zeros_(self.edge_lin.weight)
            nn.init.zeros_(self.edge_lin.bias)

    def node_positions(self, batch: torch.Tensor) -> torch.Tensor:
        """Índice do eletrodo de cada nó: 0..C-1 dentro de cada grafo."""
        counts = torch.bincount(batch)
        ptr = torch.cumsum(counts, 0) - counts
        return torch.arange(batch.numel(), device=batch.device) - ptr[batch]

    def embed(self, x, edge_index, batch, edge_attr=None, return_attention=False):
        if self.node_emb is not None:
            x = torch.cat([x, self.node_emb(self.node_positions(batch))], dim=-1)
        h = self.inp(x)
        attn = []
        for conv, norm in zip(self.convs, self.norms):
            if return_attention:
                m, (ei, a) = conv(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
                attn.append((ei, a))
            else:
                m = conv(h, edge_index, edge_attr=edge_attr)
            m = F.dropout(F.gelu(norm(m)), p=self.dropout, training=self.training)
            h = h + m
        if self.readout == "flatten":
            z = h.reshape(-1, self.n_nodes * h.shape[-1])
        else:
            z = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        return (z, attn) if return_attention else z

    def forward(self, x, edge_index, batch, edge_attr=None, edge_flat=None):
        out = self.head(self.embed(x, edge_index, batch, edge_attr))
        if self.edge_lin is not None:
            if edge_flat is None:
                raise ValueError("edge_readout_dim > 0 exige edge_flat (B, pares × medidas)")
            out = out + self.edge_lin(F.dropout(edge_flat, p=self.dropout, training=self.training))
        return out
