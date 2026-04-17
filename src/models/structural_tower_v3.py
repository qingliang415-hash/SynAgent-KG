import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool
from typing import Optional
from src.features.structural_features import get_node_dim, get_edge_dim


class MotifAwareStructuralTower(nn.Module):

    def __init__(
        self,
        motif_vocab_size: int,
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


        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads, edge_dim=hidden_dim, dropout=dropout)
            )

        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])


        # 0 is padding, 1..vocab_size are motifs
        self.motif_embedding = nn.Embedding(motif_vocab_size + 1, hidden_dim, padding_idx=0)


        self.motif_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )


        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        motif_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x, edge_index, edge_attr, batch: PyG Graph inputs
            motif_ids: [Batch, Max_Motifs] LongTensor
        """

        # --- Atom Branch ---
        x = self.node_encoder(x)
        e = self.edge_encoder(edge_attr)

        for conv, norm in zip(self.convs, self.norms):
            x_res = x
            x = conv(x, edge_index, e)
            x = norm(x)
            x = torch.relu(x)
            x = self.dropout(x) + x_res

        # Global Pooling (Atom -> Molecule)

        atom_repr = global_mean_pool(x, batch)  # [Batch, H]

        # --- Motif Branch ---
        # motif_ids: [B, L]
        # key_padding_mask: [B, L] (True where is padding)
        key_padding_mask = (motif_ids == 0)


        all_padded = key_padding_mask.all(dim=1)
        if all_padded.any():

            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_padded, 0] = False

        m_emb = self.motif_embedding(motif_ids)  # [B, L, H]

        # Self-Attention
        # attn_output: [B, L, H]
        m_out, _ = self.motif_attention(m_emb, m_emb, m_emb, key_padding_mask=key_padding_mask)
        m_out = self.dropout(m_out) + m_emb  # Residual

        # Pooling (Sequence -> Molecule)

        mask = (~key_padding_mask).float().unsqueeze(-1)  # [B, L, 1]
        sum_m = (m_out * mask).sum(dim=1)
        count_m = mask.sum(dim=1).clamp(min=1e-6)
        motif_repr = sum_m / count_m  # [B, H]

        # --- Fusion ---
        combined = torch.cat([atom_repr, motif_repr], dim=-1)  # [B, 2H]
        final_repr = self.fusion(combined)  # [B, H]

        return final_repr
