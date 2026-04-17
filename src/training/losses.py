import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SupConLoss(nn.Module):

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size = features.shape[0]
        labels = labels.contiguous().view(-1, 1)


        features = F.normalize(features, p=2, dim=1)
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )


        mask = torch.eq(labels, labels.T).float().to(device)

        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask


        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)


        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)


        loss = -mean_log_prob_pos.mean()
        return loss


class UncertaintyWeightedLoss(nn.Module):

    def __init__(self, use_contrastive: bool = True):
        super().__init__()
        self.use_contrastive = use_contrastive


        self.log_sigma_reg = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_cls = nn.Parameter(torch.tensor(0.0))
        if use_contrastive:
            self.log_sigma_con = nn.Parameter(torch.tensor(0.0))
            self.con_loss = SupConLoss()

    def forward(
        self,
        reg_pred: torch.Tensor,
        reg_target: torch.Tensor,
        cls_pred: torch.Tensor,
        cls_target: torch.Tensor,
        features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:


        reg_loss = F.mse_loss(reg_pred.squeeze(), reg_target, reduction='mean')

        cls_loss = F.binary_cross_entropy_with_logits(cls_pred.squeeze(), cls_target, reduction='mean')


        con_loss_val = torch.tensor(0.0, device=reg_pred.device)
        if self.use_contrastive and features is not None:
            con_loss_val = self.con_loss(features, cls_target)


        s_reg = torch.exp(self.log_sigma_reg)
        s_cls = torch.exp(self.log_sigma_cls)

        weighted_reg = reg_loss / (2 * s_reg**2)
        weighted_cls = cls_loss / (2 * s_cls**2)
        reg_term = self.log_sigma_reg + self.log_sigma_cls

        if self.use_contrastive:
            s_con = torch.exp(self.log_sigma_con)
            weighted_con = con_loss_val / (2 * s_con**2)
            total_loss = weighted_reg + weighted_cls + weighted_con + reg_term + self.log_sigma_con
        else:
            total_loss = weighted_reg + weighted_cls + reg_term

        return total_loss, {
            'reg_loss': reg_loss.item(),
            'cls_loss': cls_loss.item(),
            'con_loss': con_loss_val.item()
        }


class FixedWeightedLoss(nn.Module):
    def __init__(self, reg_weight: float = 10.0, cls_weight: float = 1.0):
        super().__init__()
        self.reg_weight = reg_weight
        self.cls_weight = cls_weight

    def forward(self, reg_pred, reg_target, cls_pred, cls_target, features=None):
        reg_loss = F.mse_loss(reg_pred.squeeze(), reg_target, reduction='mean')
        cls_loss = F.binary_cross_entropy_with_logits(cls_pred.squeeze(), cls_target, reduction='mean')

        total_loss = self.reg_weight * reg_loss + self.cls_weight * cls_loss

        return total_loss, {
            'reg_loss': reg_loss.item(),
            'cls_loss': cls_loss.item(),
            'con_loss': 0.0
        }
