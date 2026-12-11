"""Multi-slice 2D residual U-Net backbone shared by SinoNet and ImageNet.

Architecture (Section 2.3, Fig. 3):
- Encoder channel widths: (64, 128, 256, 512) with 2x2 max-pooling downsampling
- Bottleneck and symmetric transposed-convolution decoder with skip concatenations
- Double 3x3 Conv2d + BatchNorm2d + ReLU blocks, followed by 1x1 output projection
- Uses in_ch=5, out_ch=5 residual channels to preserve checkpoint compatibility
  and multi-slice training supervision, while cross-stage FBP bridging and final
  inference export only the central channel (matching the 5-in/1-out central-slice
  formulation in the manuscript).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class _Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            dy = skip.size(2) - x.size(2)
            dx = skip.size(3) - x.size(3)
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNetPrimitive(nn.Module):
    """2D U-Net backbone preserving exact parameter names for saved checkpoints.

    Predicts ``out_ch=5`` residual channels from ``in_ch=5`` consecutive slices
    for checkpoint compatibility and multi-channel training supervision; downstream
    FBP bridging and volume inference retain only the central channel (matching
    the manuscript's 5-in/1-out central-slice readout).
    """

    def __init__(self, in_ch: int = 5, out_ch: int = 5, base: int = 64):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base = base
        self.inc = _DoubleConv(in_ch, base)
        self.enc1 = _Down(base, base * 2)
        self.enc2 = _Down(base * 2, base * 4)
        self.enc3 = _Down(base * 4, base * 8)
        self.bottleneck = _Down(base * 8, base * 8)
        self.dec3 = _Up(base * 8, base * 8, base * 4)
        self.dec2 = _Up(base * 4, base * 4, base * 2)
        self.dec1 = _Up(base * 2, base * 2, base)
        self.dec0 = _Up(base, base, base)
        self.out_conv = nn.Conv2d(base, out_ch, kernel_size=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.inc(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        bn = self.bottleneck(s3)
        x = self.dec3(bn, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        x = self.dec0(x, s0)
        return self.out_conv(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


SinoNet = UNetPrimitive
ImageNet = UNetPrimitive


def build_unet_primitive(in_ch: int = 5, out_ch: int = 5, base: int = 64) -> UNetPrimitive:
    return UNetPrimitive(in_ch=in_ch, out_ch=out_ch, base=base)
