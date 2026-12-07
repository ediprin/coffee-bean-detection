"""FReCSA-style mask-specific recalibration on HAAR_MASK2, Ultralytics 8.4.210.

Adapted from Coffee17 frequency_screening.py blob 352f35d9b5d574bda96bc530fd3a49935bb7dd38.
Zhuang et al., ESWA 2025, DOI 10.1016/j.eswa.2024.125463.
Only the prototype pathway is recalibrated; the semantic auxiliary branch is native.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.nn.modules.block import Proto, Proto26
from ultralytics.nn.modules.head import Segment26
from coffee_detector.auliya_frequency_model import FrequencySegmentationModel
from coffee_detector.auliya_mask2 import SubpixelProto26

FRECSA_ARM = "HAAR_MASK2_FRECSA"
FRECSA_PROTOCOL = "auliya-official-fold-a-haar-mask2-frecsa-v1"

class FrequencyRegulatedSpatialAttention(nn.Module):
    """Spatial branch of FReCSA (Zhuang et al., ESWA 2025).

    The paper forms a predefined high-pass response as x - AvgPool7x7(x),
    performs local-local interaction with the original feature, applies BN,
    ReLU with fixed bias 0.5, sigmoid, and multiplicative recalibration.

    This is a *late-feature adaptation* for MobileNetV3, not a reproduction
    of the paper's ResNet block-wise placement.
    """

    def __init__(self, channels: int, kernel_size: int = 7, bias: float = 0.5):
        super().__init__()
        if channels <= 0:
            raise ValueError("FRSA channels harus > 0.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("FRSA kernel_size harus ganjil dan > 0.")
        # Match the released FReCSA implementation: PyTorch AvgPool2d
        # default count_include_pad=True with kernel=7, stride=1, padding=3.
        self.low_pass = nn.AvgPool2d(
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )
        self.norm = nn.BatchNorm2d(channels)
        self.register_buffer(
            "fixed_bias",
            torch.tensor(float(bias)),
            persistent=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.low_pass(x)
        high = x - low
        similarity = high * x
        activated = F.relu(self.norm(similarity) + self.fixed_bias, inplace=False)
        weights = torch.sigmoid(activated)
        return x * weights


class SimplifiedFrequencyChannelAttention(nn.Module):
    """Simplified channel branch of FReCSA.

    GAP -> BN -> independent per-channel scaling (zero-init) -> sigmoid.
    There are no learned cross-channel FC/Conv connections.
    """

    def __init__(self, channels: int):
        super().__init__()
        if channels <= 0:
            raise ValueError("FReCSA channel attention channels harus > 0.")
        self.norm = nn.BatchNorm2d(channels)
        self.scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        descriptor = F.adaptive_avg_pool2d(x, 1)
        normalized = self.norm(descriptor)
        weights = torch.sigmoid(normalized * self.scale)
        return x * weights


class FrequencyRegulatedChannelSpatialAttention(nn.Module):
    """Full FReCSA channel -> frequency-regulated spatial recalibration."""

    def __init__(self, channels: int, kernel_size: int = 7, bias: float = 0.5):
        super().__init__()
        self.channel = SimplifiedFrequencyChannelAttention(channels)
        self.spatial = FrequencyRegulatedSpatialAttention(
            channels,
            kernel_size=kernel_size,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))

class FrecsaSubpixelProto26(SubpixelProto26):
    def __init__(self, head: Segment26):
        super().__init__(head)
        channels = self.feat_fuse.conv.out_channels
        self.recalibration = FrequencyRegulatedChannelSpatialAttention(channels, kernel_size=7, bias=0.5)
        self.mix = nn.Parameter(torch.zeros(()))

    def forward(self, x, return_semantic=True):
        # Exact native Proto26 v8.4.210 fusion; attention is downstream of fusion.
        feat = x[0]
        for i, layer in enumerate(self.feat_refine):
            feat = feat + F.interpolate(layer(x[i + 1]), scale_factor=2 ** (i + 1), mode="nearest")
        fused = self.feat_fuse(feat)
        corrected = fused + self.mix.tanh() * (self.recalibration(fused) - fused)
        proto = Proto.forward(self, corrected)
        fine = F.interpolate(proto, scale_factor=2, mode="nearest") + F.pixel_shuffle(self.detail(proto), 2)
        if self.training and return_semantic:
            return fine, self.semseg(feat)
        return fine


class HaarMask2FrecsaModel(FrequencySegmentationModel):
    def __init__(self, cfg, *, ch=3, nc=None, verbose=True):
        super().__init__(cfg, arm="HAAR", ch=ch, nc=nc, verbose=verbose)
        self.frequency_arm = FRECSA_ARM
        head = self.model[-1]
        if type(head) is not Segment26 or type(head.proto) is not Proto26:
            raise TypeError("Expected native Segment26 / Proto26")
        with torch.random.fork_rng(devices=[]):
            head.proto = FrecsaSubpixelProto26(head)
