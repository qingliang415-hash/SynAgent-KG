import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_normalize(x: torch.Tensor, p: int = 2, dim: int = 1, eps: float = 1e-8) -> torch.Tensor:
    norm = x.norm(p=p, dim=dim, keepdim=True)


    return x / (norm + eps)


class ContrastiveAlignment(nn.Module):

    def __init__(self, hidden_dim: int, projection_dim: int = 128, temperature: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.temperature = temperature


        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, projection_dim)
        )

    def forward(
        self,
        struct_repr: torch.Tensor,
        sem_repr: torch.Tensor
    ) -> torch.Tensor:

        struct_proj = self.projection(struct_repr)  # [B, proj_dim]
        sem_proj = self.projection(sem_repr)  # [B, proj_dim]


        struct_proj = safe_normalize(struct_proj, p=2, dim=1)
        sem_proj = safe_normalize(sem_proj, p=2, dim=1)


        similarity_matrix = torch.matmul(struct_proj, sem_proj.T) / self.temperature


        similarity_matrix = torch.clamp(similarity_matrix, max=100.0)


        batch_size = struct_repr.shape[0]
        labels = torch.arange(batch_size, device=struct_repr.device)


        loss = F.cross_entropy(similarity_matrix, labels)

        return loss

    def compute_alignment_metric(
        self,
        struct_repr: torch.Tensor,
        sem_repr: torch.Tensor
    ) -> float:
        with torch.no_grad():
            struct_proj = self.projection(struct_repr)
            sem_proj = self.projection(sem_repr)

            struct_proj = safe_normalize(struct_proj, p=2, dim=1)
            sem_proj = safe_normalize(sem_proj, p=2, dim=1)


            cosine_sim = (struct_proj * sem_proj).sum(dim=1).mean().item()

        return cosine_sim