import torch
import torch.nn as nn


class MotifTower(nn.Module):

    def __init__(
        self,
        num_motifs: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        self.embedding = nn.Embedding(num_motifs, embedding_dim, padding_idx=0)


        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(embedding_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, motif_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            motif_ids: [batch_size, max_motifs]

        Returns:
            features: [batch_size, hidden_dim]
        """


        padding_mask = (motif_ids == 0)

        # [B, L, E]
        x = self.embedding(motif_ids)


        # src_key_padding_mask: [B, L]
        x = self.transformer(x, src_key_padding_mask=padding_mask)


        mask_expanded = padding_mask.unsqueeze(-1).float()  # [B, L, 1]
        x = x * (1.0 - mask_expanded)


        lengths = (1.0 - mask_expanded).sum(dim=1)  # [B, 1]
        lengths = torch.clamp(lengths, min=1.0)


        pooled = x.sum(dim=1) / lengths

        output = self.output_proj(pooled)
        output = self.dropout(output)

        return output
