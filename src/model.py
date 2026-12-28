"""双目红外定位校准器：三分类 + 68 关键点双头轻量 ResNet（RV1109 NPU 友好版）。

设计要点：
1. 全部采用标准 3x3 / 1x1 卷积 + BN + ReLU + Add（避开 RV1109 低效的 DWConv），
   方便 RKNN 编译器高效融合为 ConvolutionReluPoolingLayer2。
2. 输入为单通道 96x96 IR 灰度图，相比老版 64x64x3 带宽更低、68 点定位更准。
3. 末端采用 PFLD 风格多尺度特征拼接（融合 Stage2/Stage3/Stage4 特征），
   让 68 个密集五官点同时拥有空间细节与全局人脸拓扑约束。
4. 双头输出：
   - cls_logits: [B, 3]    -> 0=非人脸/手机黑屏, 1=半脸/偏框, 2=完整有效人脸
   - landmarks:  [B, 136]  -> 68 个 (x, y) 相对坐标（经 Sigmoid 约束在 0~1）
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class BasicBlock(nn.Module):
    """标准 ResNet BasicBlock（仅用 3x3 与 1x1 普通卷积，NPU 利用率最高）。"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class IROnetAlign(nn.Module):
    """双头红外定位校准网络（三分类 + 68 关键点）。"""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 16,
        num_classes: int = 3,
        num_landmarks: int = 68,
        dropout: float = 0.1,
    ):
        super().__init__()
        c1 = base_channels          # 16
        c2 = base_channels * 2      # 32
        c3 = base_channels * 4      # 64
        c4 = base_channels * 8      # 128

        # Input: 96x96 -> 48x48
        self.stem = ConvBNReLU(in_channels, c1, kernel_size=3, stride=2, padding=1)

        # Stage 1: 48x48 -> 24x24
        self.stage1 = nn.Sequential(
            BasicBlock(c1, c1, stride=2),
            BasicBlock(c1, c1, stride=1),
        )
        # Stage 2: 24x24 -> 12x12 (保留空间细节给 68 点)
        self.stage2 = nn.Sequential(
            BasicBlock(c1, c2, stride=2),
            BasicBlock(c2, c2, stride=1),
        )
        # Stage 3: 12x12 -> 6x6
        self.stage3 = nn.Sequential(
            BasicBlock(c2, c3, stride=2),
            BasicBlock(c3, c3, stride=1),
        )
        # Stage 4: 6x6 -> 3x3
        self.stage4 = nn.Sequential(
            BasicBlock(c3, c4, stride=2),
            BasicBlock(c4, c4, stride=1),
        )

        # 多尺度池化：Stage2(12x12->2x2), Stage3(6x6->2x2), Stage4(3x3->1x1)
        # 用固定 kernel/stride 池化代替 AdaptiveAvgPool，确保 ONNX/RKNN 100% 静态友好
        self.pool_s2 = nn.AvgPool2d(kernel_size=6, stride=6)   # 12x12 -> 2x2 (c2 * 4 = 128)
        self.pool_s3 = nn.AvgPool2d(kernel_size=3, stride=3)   # 6x6   -> 2x2 (c3 * 4 = 256)
        self.pool_s4 = nn.AvgPool2d(kernel_size=3, stride=3)   # 3x3   -> 1x1 (c4 * 1 = 128)

        ms_dim = c2 * 4 + c3 * 4 + c4  # 128 + 256 + 128 = 512

        # 输出头 1：三分类头 (0=非人脸/黑屏, 1=半脸偏框, 2=有效人脸)
        self.cls_head = nn.Sequential(
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(c4, num_classes),
        )

        # 输出头 2：68 关键点回归头 (136 维，Sigmoid 映射到 0~1 相对裁剪框坐标)
        self.lmk_head = nn.Sequential(
            nn.Linear(ms_dim, 192),
            nn.ReLU(inplace=True),
            nn.Linear(192, num_landmarks * 2),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        f2 = self.stage2(x)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)

        p4 = self.pool_s4(f4).flatten(1)
        cls_logits = self.cls_head(p4)

        p2 = self.pool_s2(f2).flatten(1)
        p3 = self.pool_s3(f3).flatten(1)
        ms_feat = torch.cat([p2, p3, p4], dim=1)
        landmarks = torch.sigmoid(self.lmk_head(ms_feat))

        return cls_logits, landmarks


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
