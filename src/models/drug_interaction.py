import torch
import torch.nn as nn


class DrugInteractionModule(nn.Module):

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim


        self.interaction_mlp = nn.Sequential(
            nn.Linear(4 * hidden_dim, 2 * hidden_dim),
            nn.LayerNorm(2 * hidden_dim, eps=1e-5),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, drug1_repr: torch.Tensor, drug2_repr: torch.Tensor) -> torch.Tensor:

        elementwise_product = drug1_repr * drug2_repr


        absolute_diff = torch.abs(drug1_repr - drug2_repr)


        interaction_features = torch.cat([
            drug1_repr,           # H_A
            drug2_repr,           # H_B
            elementwise_product,  # H_A ⊙ H_B
            absolute_diff        # |H_A - H_B|
        ], dim=1)  # [batch_size, 4 * hidden_dim]


        return self.interaction_mlp(interaction_features)
