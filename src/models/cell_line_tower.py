import torch
import torch.nn as nn
from typing import Optional

from src.models.cell_line_expression_tower import CellLineExpressionTower


class CellLineTower(nn.Module):

    def __init__(
        self,
        num_cell_lines: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        use_expression: bool = False,
        num_genes: int = 19205
    ):
        super().__init__()
        self.use_expression = use_expression
        self.hidden_dim = hidden_dim


        self.id_embedding = nn.Embedding(
            num_embeddings=num_cell_lines,
            embedding_dim=embedding_dim,
            padding_idx=0
        )


        self.id_projection = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim, eps=1e-5),
            nn.ReLU(),
            nn.Dropout(dropout)
        )


        if use_expression:
            self.expression_tower = CellLineExpressionTower(
                num_genes=num_genes,
                hidden_dim=hidden_dim,
                dropout=dropout
            )

            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            )
        else:
            self.expression_tower = None
            self.fusion = None

    def forward(
        self,
        cell_line_ids: torch.Tensor,
        expression_vector: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # ID Embedding
        cell_line_emb = self.id_embedding(cell_line_ids)  # [batch_size, embedding_dim]
        id_repr = self.id_projection(cell_line_emb)  # [batch_size, hidden_dim]


        if self.use_expression and expression_vector is not None:
            expr_repr = self.expression_tower(expression_vector)  # [batch_size, hidden_dim]

            fused = torch.cat([id_repr, expr_repr], dim=1)  # [batch_size, hidden_dim * 2]
            output = self.fusion(fused)
            if torch.isnan(output).any() or torch.isinf(output).any():
                output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
            return output
        else:

            if torch.isnan(id_repr).any() or torch.isinf(id_repr).any():
                id_repr = torch.nan_to_num(id_repr, nan=0.0, posinf=0.0, neginf=0.0)
            return id_repr
