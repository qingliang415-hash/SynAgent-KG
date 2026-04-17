import torch
import torch.nn as nn


class ContextAwareFusion(nn.Module):

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim


        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )


        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Dropout(dropout)
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-5)

    def forward(
        self,
        interaction_stack: torch.Tensor,
        cell_line_repr: torch.Tensor
    ) -> torch.Tensor:

        query = cell_line_repr.unsqueeze(1)


        # query: [B, 1, H], key/value: [B, num_modalities, H]
        attn_output, _ = self.cross_attention(
            query=query,
            key=interaction_stack,
            value=interaction_stack
        )


        attn_output = attn_output.squeeze(1)  # [B, H]
        fused = self.norm1(attn_output + cell_line_repr)


        ffn_output = self.ffn(fused)
        output = self.norm2(ffn_output + fused)

        return output
