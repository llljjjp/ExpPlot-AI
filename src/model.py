"""CurveNet1D: Lightweight Multi-Task 1D-CNN with SE-Attention and U-Net Anomaly Decoder."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.curve_types import NUM_CLASSES


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D signal feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    """Residual 1D convolution block with BatchNorm, SiLU, Dropout, and SE-Attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 5,
        stride: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.SiLU(inplace=True)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.shortcut(x))


class MultiScaleStem1D(nn.Module):
    """Parallel kernels (k=3, 7, 15) capture both local glitches and global curve trends."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        b_ch = out_ch // 3
        rem = out_ch - 2 * b_ch
        self.b1 = nn.Conv1d(in_ch, b_ch, kernel_size=3, padding=1, bias=False)
        self.b2 = nn.Conv1d(in_ch, b_ch, kernel_size=7, padding=3, bias=False)
        self.b3 = nn.Conv1d(in_ch, rem, kernel_size=15, padding=7, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return self.act(self.bn(out))


class CurveNet1D(nn.Module):
    """Multi-task 1D network for:
      1) Curve family classification (6 classes)
      2) Point-wise anomaly/glitch segmentation (128-point logits)
    """

    def __init__(self, in_channels: int = 4, num_classes: int = NUM_CLASSES, base_ch: int = 48):
        super().__init__()
        self.stem = MultiScaleStem1D(in_channels, base_ch)

        # Encoder (128 -> 64 -> 32)
        self.enc1 = ResBlock1D(base_ch, base_ch, kernel_size=5, stride=1, dropout=0.1)
        self.enc2 = ResBlock1D(base_ch, base_ch * 2, kernel_size=5, stride=2, dropout=0.12)
        self.enc3 = ResBlock1D(base_ch * 2, base_ch * 3, kernel_size=5, stride=2, dropout=0.15)
        self.bottleneck = ResBlock1D(base_ch * 3, base_ch * 3, kernel_size=3, stride=1, dropout=0.15)

        # Classification head (Global Avg + Global Max pooling)
        feat_dim = base_ch * 3 * 2
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

        # Lightweight U-Net anomaly segmentation decoder (32 -> 64 -> 128)
        self.up2 = nn.ConvTranspose1d(base_ch * 3, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ResBlock1D(base_ch * 4, base_ch * 2, kernel_size=3, stride=1, dropout=0.1)
        self.up1 = nn.ConvTranspose1d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ResBlock1D(base_ch * 2, base_ch, kernel_size=3, stride=1, dropout=0.1)
        # Skip direct high-frequency residual input for sharp glitch localization
        self.anom_head = nn.Sequential(
            nn.Conv1d(base_ch + in_channels, 24, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(24, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s0 = self.stem(x)         # (B, 48, 128)
        e1 = self.enc1(s0)        # (B, 48, 128)
        e2 = self.enc2(e1)        # (B, 96, 64)
        e3 = self.enc3(e2)        # (B, 144, 32)
        b = self.bottleneck(e3)   # (B, 144, 32)

        # Classification logits
        gap = b.mean(dim=-1)
        gmp = b.amax(dim=-1)
        cls_logits = self.cls_head(torch.cat([gap, gmp], dim=1))

        # Anomaly logits
        d2 = self.up2(b)
        if d2.shape[-1] != e2.shape[-1]:
            d2 = F.interpolate(d2, size=e2.shape[-1], mode="linear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-1] != e1.shape[-1]:
            d1 = F.interpolate(d1, size=e1.shape[-1], mode="linear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        anom_logits = self.anom_head(torch.cat([d1, x], dim=1)).squeeze(1)  # (B, 128)
        return cls_logits, anom_logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
