import torch
import torch.nn as nn


class SemanticTower(nn.Module):

    def __init__(self, input_dim: int = 768, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()


        self.norm = nn.LayerNorm(input_dim, eps=1e-5)

        mid1 = 512
        mid2 = 256

        self.projection = nn.Sequential(
            nn.Linear(input_dim, mid1),
            nn.LayerNorm(mid1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid1, mid2),
            nn.LayerNorm(mid2),
            nn.GELU(),
            nn.Linear(mid2, hidden_dim),
        )

    def forward(self, semantic_emb: torch.Tensor) -> torch.Tensor:
        x = self.norm(semantic_emb)
        output = self.projection(x)
        if torch.isnan(output).any() or torch.isinf(output).any():
            output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
        return output
