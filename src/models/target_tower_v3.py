import torch
import torch.nn as nn


class KnowledgeAwareTargetTower(nn.Module):

    def __init__(
        self,
        num_targets: int,
        gene_pathway_matrix: torch.Tensor,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        trainable_mapping: bool = False
    ):
        super().__init__()

        self.num_targets = num_targets
        num_genes, num_pathways = gene_pathway_matrix.shape


        if num_genes > num_targets:
            raise ValueError(f"Matrix rows {num_genes} > num_targets {num_targets}")


        # weight shape: [out_features, in_features] -> [num_pathways, num_genes]
        self.pathway_projection = nn.Linear(num_genes, num_pathways, bias=False)
        self.pathway_projection.weight.data = gene_pathway_matrix.t()

        if not trainable_mapping:
            self.pathway_projection.weight.requires_grad = False


        self.encoder = nn.Sequential(
            nn.Linear(num_pathways, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

    def forward(self, target_ids: torch.Tensor) -> torch.Tensor:
        batch_size = target_ids.shape[0]
        device = target_ids.device


        multi_hot = torch.zeros(batch_size, self.num_targets, device=device)


        

        src = torch.ones_like(target_ids, dtype=torch.float32)
        multi_hot.scatter_add_(1, target_ids, src)


        multi_hot[:, 0] = 0.0
        

        input_dim = self.pathway_projection.in_features
        if multi_hot.shape[1] > input_dim:
            multi_hot = multi_hot[:, :input_dim]


        # [Batch, Genes] @ [Genes, Pathways] -> [Batch, Pathways]
        pathway_profile = self.pathway_projection(multi_hot)


        output = self.encoder(pathway_profile)
        if torch.isnan(output).any() or torch.isinf(output).any():
            output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
        return output
