import torch
import torch.nn as nn


class TargetTower(nn.Module):

    def __init__(
        self,
        num_targets: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        pathway_matrix: torch.Tensor = None
    ):
        super().__init__()
        self.use_pathway = pathway_matrix is not None

        if self.use_pathway:

            # pathway_matrix: [num_genes, num_pathways]

            self.register_buffer('pathway_matrix', pathway_matrix)


            num_pathways = pathway_matrix.shape[1]
            self.pathway_embedding = nn.Embedding(num_pathways, embedding_dim)

            self.projection = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        else:

            self.target_embedding = nn.Embedding(
                num_targets + 1,
                embedding_dim,
                padding_idx=0
            )


            self.attention_pool = nn.Sequential(
                nn.Linear(embedding_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
                nn.Softmax(dim=1)
            )

            self.projection = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )

    def forward(self, target_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            target_ids: [batch_size, max_targets]
        """
        if self.use_pathway:
            return self._forward_pathway(target_ids)
        else:
            return self._forward_classic(target_ids)

    def _forward_classic(self, target_ids: torch.Tensor) -> torch.Tensor:
        # [B, T, E]
        embedded = self.target_embedding(target_ids)

        # Mask
        mask = (target_ids != 0).float().unsqueeze(-1)

        # Attention Pooling
        weights = self.attention_pool(embedded)
        weights = weights * mask
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

        pooled = torch.sum(embedded * weights, dim=1)
        return self.projection(pooled)

    def _forward_pathway(self, target_ids: torch.Tensor) -> torch.Tensor:


        batch_size = target_ids.shape[0]
        num_genes = self.pathway_matrix.shape[0]


        gene_activation = torch.zeros((batch_size, num_genes), device=target_ids.device)


        # valid: id > 0
        valid_mask = target_ids > 0


        indices = (target_ids - 1).clamp(min=0, max=num_genes - 1)


        src = torch.ones_like(indices, dtype=torch.float)


        gene_activation.scatter_add_(1, indices, src * valid_mask.float())

        gene_activation = gene_activation.clamp(max=1.0)


        # [B, G] @ [G, P] -> [B, P]

        pathway_activation = gene_activation @ self.pathway_matrix


        # Embedding Matrix: [P, E]
        # Result = Pathway_Activation @ Embedding_Matrix
        # [B, P] @ [P, E] -> [B, E]
        pathway_repr = pathway_activation @ self.pathway_embedding.weight


        activation_sum = pathway_activation.sum(dim=1, keepdim=True) + 1e-6
        pathway_repr = pathway_repr / activation_sum

        return self.projection(pathway_repr)
