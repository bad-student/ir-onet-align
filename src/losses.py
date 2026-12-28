"""多任务掩码损失函数：三分类 + 仅对有效人脸计算 68 点回归误差。"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskIRLoss(nn.Module):
    """三分类交叉熵 + 掩码 SmoothL1 关键点损失。

    核心规则：
    - cls=0（非人脸/手机黑屏）、cls=1（半脸偏框）、cls=2（完整有效人脸）全部计算分类 Loss；
    - 只有 cls==2 的样本才计算 68 点坐标 Loss，避免模型在黑屏/背景上胡乱拟合五官坐标。
    """

    def __init__(
        self,
        cls_loss_weight: float = 1.0,
        lmk_loss_weight: float = 25.0,
        smooth_l1_beta: float = 0.05,
        cls_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.cls_loss_weight = cls_loss_weight
        self.lmk_loss_weight = lmk_loss_weight
        self.smooth_l1_beta = smooth_l1_beta
        if cls_weights is not None:
            self.register_buffer("cls_weights", torch.tensor(cls_weights, dtype=torch.float32))
        else:
            self.cls_weights = None

    def forward(
        self,
        cls_logits: torch.Tensor,
        pred_lmk: torch.Tensor,
        target_cls: torch.Tensor,
        target_lmk: torch.Tensor,
        has_lmk: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_cls = F.cross_entropy(cls_logits, target_cls, weight=self.cls_weights)

        # has_lmk: [B] float/bool，只有 cls==2 且标注有效时为 1
        valid_mask = has_lmk > 0.5
        if valid_mask.any():
            loss_lmk = F.smooth_l1_loss(
                pred_lmk[valid_mask],
                target_lmk[valid_mask],
                beta=self.smooth_l1_beta,
                reduction="mean",
            )
        else:
            loss_lmk = pred_lmk.sum() * 0.0

        total_loss = self.cls_loss_weight * loss_cls + self.lmk_loss_weight * loss_lmk
        metrics = {
            "loss": float(total_loss.detach().item()),
            "loss_cls": float(loss_cls.detach().item()),
            "loss_lmk": float(loss_lmk.detach().item()),
        }
        return total_loss, metrics
