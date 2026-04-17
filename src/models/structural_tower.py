import torch
import torch.nn as nn
from torch_geometric.nn import TransformerConv, global_mean_pool
from typing import Optional

from src.features.structural_features import get_node_dim, get_edge_dim


class StructuralTower(nn.Module):

    def __init__(
        self,
        node_dim: Optional[int] = None,
        edge_dim: Optional[int] = None,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        if node_dim is None:
            node_dim = get_node_dim()
        if edge_dim is None:
            edge_dim = get_edge_dim()

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim


        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)


        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim
            self.convs.append(
                TransformerConv(
                    in_dim,
                    hidden_dim // num_heads,
                    heads=num_heads,
                    edge_dim=hidden_dim,
                    dropout=dropout
                )
            )


        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)


        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor
    ) -> torch.Tensor:

        x = self.node_encoder(x)
        e = self.edge_encoder(edge_attr)


        for i, (conv, norm) in enumerate(zip(self.convs, self.layer_norms)):
            x_new = conv(x, edge_index, e)
            x_new = norm(x_new)
            x_new = torch.relu(x_new)
            x_new = self.dropout(x_new)


            if i > 0:
                x = x + x_new
            else:
                x = x_new


        graph_repr = global_mean_pool(x, batch)


        graph_repr = self.output_proj(graph_repr)
        graph_repr = torch.relu(graph_repr)

        return graph_repr
