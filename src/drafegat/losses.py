"""Loss functions for imbalanced anomaly detection."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ClassBalancedFocalLoss(nn.Module):
    """Binary focal loss with explicit positive-class weight."""

    def __init__(
        self,
        alpha_pos: float = 0.9,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not 0.0 < alpha_pos < 1.0:
            raise ValueError("alpha_pos must be in (0, 1).")
        self.alpha_pos = alpha_pos
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha_pos * targets + (1.0 - self.alpha_pos) * (1.0 - targets)
        loss = alpha_t * (1.0 - pt).pow(self.gamma) * bce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

