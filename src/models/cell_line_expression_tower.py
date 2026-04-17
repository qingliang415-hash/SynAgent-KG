import torch
import torch.nn as nn


class CellLineExpressionTower(nn.Module):

    def __init__(
        self,
        num_genes: int = 2000,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()


        # 2000 -> 1024 -> 512 -> 256
        self.expression_encoder = nn.Sequential(

            nn.Linear(num_genes, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(dropout),


            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),


            nn.Linear(512, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5)
        )

    def forward(self, expression_vector: torch.Tensor) -> torch.Tensor:
        return self.expression_encoder(expression_vector)
