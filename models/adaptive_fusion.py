"""Adaptive Feature Fusion Module (Phase 4).

Combines three complementary feature representations:
  1. Original input features (extracted from the raw low-light image I).
  2. MIRNet restoration features (multi-scale denoised/restored representation).
  3. Illumination-enhanced features (global/local exposure & curve cues).

Uses both spatially varying pixel-wise branch weights W_s(h, w) in the 3-simplex
and channel-wise selective branch attention W_c(c) so the network dynamically
balances texture preservation, denoising, and illumination adjustment at every pixel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OriginalFeatureEncoder(nn.Module):
    """Lightweight residual feature extractor for the raw low-light input image."""

    def __init__(self, in_channels: int = 3, feature_channels: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, feature_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(feature_channels),
        )
        self.res = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(feature_channels),
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.stem(x)
        return base + self.res(base)


class AdaptiveFeatureFusion(nn.Module):
    """Spatially Varying + Channel-Selective Multi-Branch Feature Fusion.

    Supports ``num_branches=3`` (raw, MIRNet, illumination) or ``num_branches=2``
    (raw, MIRNet) for identity-Stage-1 ablation controls.

    Inputs:
        input_or_orig_feat: Either raw input image ``(B, 3, H, W)`` (projected via
            ``OriginalFeatureEncoder``) or pre-extracted original features ``(B, C, H, W)``.
        mirnet_features: MIRNet restoration feature map ``(B, C, H, W)``.
        illum_features: Illumination-enhanced feature map ``(B, C, H, W)``, required when
            ``num_branches == 3``.

    Outputs:
        fused_features: ``(B, C, H, W)``
        (optional) attention_info dict with ``spatial_weights`` ``(B, num_branches, H, W)``
        and ``channel_weights`` ``(B, num_branches, C, 1, 1)``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        feature_channels: int = 64,
        reduction: int = 4,
        num_branches: int = 3,
    ):
        super().__init__()
        if num_branches not in (2, 3):
            raise ValueError(f"num_branches must be 2 or 3, got {num_branches}")
        self.in_channels = in_channels
        self.feature_channels = feature_channels
        self.num_branches = num_branches
        hidden = max(feature_channels // reduction, 8)

        self.orig_encoder = OriginalFeatureEncoder(in_channels, feature_channels)

        # Spatially varying branch gating network: (B, K*C, H, W) -> W_s (B, K, H, W)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(feature_channels * num_branches, feature_channels, kernel_size=1, bias=True),
            nn.PReLU(feature_channels),
            nn.Conv2d(feature_channels, feature_channels // 2, kernel_size=3, padding=1, bias=True),
            nn.PReLU(feature_channels // 2),
            nn.Conv2d(feature_channels // 2, num_branches, kernel_size=3, padding=1, bias=True),
        )

        # Channel-wise selective attention across the K branches: W_c (B, K, C, 1, 1)
        self.channel_squeeze = nn.Sequential(
            nn.Conv2d(feature_channels, hidden, kernel_size=1, bias=True),
            nn.PReLU(hidden),
        )
        self.channel_heads = nn.ModuleList(
            [nn.Conv2d(hidden, feature_channels, kernel_size=1, bias=True) for _ in range(num_branches)]
        )

        # Post-fusion refinement residual block
        self.refine = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(feature_channels),
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
        )

    def _prepare_original_features(self, orig: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        if orig.size(1) == self.in_channels:
            f_orig = self.orig_encoder(orig)
        elif orig.size(1) == self.feature_channels:
            f_orig = orig
        else:
            raise ValueError(
                f"Expected input_or_orig_feat channels to be {self.in_channels} or "
                f"{self.feature_channels}, got {orig.size(1)}"
            )
        if f_orig.shape[-2:] != (target_h, target_w):
            f_orig = F.interpolate(
                f_orig, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
        return f_orig

    def forward(
        self,
        input_or_orig_feat: torch.Tensor,
        mirnet_features: torch.Tensor,
        illum_features: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.num_branches == 3:
            if illum_features is None:
                raise ValueError("illum_features is required when num_branches=3")
            if mirnet_features.shape != illum_features.shape:
                raise ValueError(
                    f"Shape mismatch: mirnet_features {tuple(mirnet_features.shape)} "
                    f"vs illum_features {tuple(illum_features.shape)}"
                )
        b, c, h, w = mirnet_features.shape
        if c != self.feature_channels:
            raise ValueError(
                f"Expected feature_channels={self.feature_channels}, got {c}"
            )

        f_orig = self._prepare_original_features(input_or_orig_feat, h, w)
        branches = [f_orig, mirnet_features] if self.num_branches == 2 else [f_orig, mirnet_features, illum_features]

        # 1. Spatially varying simplex weights W_s ∈ [0, 1]^(B×K×H×W), sum_b W_s = 1
        cat_feats = torch.cat(branches, dim=1)
        spatial_logits = self.spatial_gate(cat_feats)
        spatial_weights = torch.softmax(spatial_logits, dim=1)  # (B, K, H, W)

        # Initial spatially fused summary U for global channel weighting
        stacked = torch.stack(branches, dim=1)  # (B, K, C, H, W)
        u = (stacked * spatial_weights.unsqueeze(2)).sum(dim=1)  # (B, C, H, W)

        # 2. Channel-wise branch attention W_c ∈ [0, 1]^(B×K×C×1×1), sum_b W_c = 1
        z = self.channel_squeeze(F.adaptive_avg_pool2d(u, 1))
        ch_logits = torch.stack([head(z) for head in self.channel_heads], dim=1)  # (B, K, C, 1, 1)
        channel_weights = torch.softmax(ch_logits, dim=1)

        # 3. Joint spatio-channel adaptive weighting (K preserves scale at uniform init)
        reweighted = stacked * (float(self.num_branches) * channel_weights)
        fused_base = (reweighted * spatial_weights.unsqueeze(2)).sum(dim=1)

        fused = fused_base + self.refine(fused_base)

        if not return_weights:
            return fused
        return fused, {
            "spatial_weights": spatial_weights,
            "channel_weights": channel_weights,
        }


class _StaticThreeBranchFusion(nn.Module):
    """Shared base for non-gated three-branch fusion ablation controls."""

    def __init__(self, in_channels: int = 3, feature_channels: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.feature_channels = feature_channels
        self.orig_encoder = OriginalFeatureEncoder(in_channels, feature_channels)
        self.refine = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(feature_channels),
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
        )

    def _prepare_branches(
        self,
        input_or_orig_feat: torch.Tensor,
        mirnet_features: torch.Tensor,
        illum_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mirnet_features.shape != illum_features.shape:
            raise ValueError(
                f"Shape mismatch: mirnet_features {tuple(mirnet_features.shape)} "
                f"vs illum_features {tuple(illum_features.shape)}"
            )
        _, c, h, w = mirnet_features.shape
        if c != self.feature_channels:
            raise ValueError(f"Expected feature_channels={self.feature_channels}, got {c}")
        f_orig = (
            self.orig_encoder(input_or_orig_feat)
            if input_or_orig_feat.size(1) == self.in_channels
            else input_or_orig_feat
        )
        if f_orig.shape[-2:] != (h, w):
            f_orig = F.interpolate(f_orig, size=(h, w), mode="bilinear", align_corners=False)
        return f_orig, mirnet_features, illum_features


class UniformAverageFusion(_StaticThreeBranchFusion):
    """Ablation control replacing adaptive gates with uniform 1/3 branch averaging."""

    def forward(
        self,
        input_or_orig_feat: torch.Tensor,
        mirnet_features: torch.Tensor,
        illum_features: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        f_orig, f_mir, f_illum = self._prepare_branches(
            input_or_orig_feat, mirnet_features, illum_features
        )
        fused_base = (f_orig + f_mir + f_illum) / 3.0
        fused = fused_base + self.refine(fused_base)
        if not return_weights:
            return fused
        return fused, {}


class ConcatConvFusion(_StaticThreeBranchFusion):
    """Ablation control replacing adaptive gates with concatenation + 1x1 projection."""

    def __init__(self, in_channels: int = 3, feature_channels: int = 64):
        super().__init__(in_channels=in_channels, feature_channels=feature_channels)
        self.proj = nn.Sequential(
            nn.Conv2d(feature_channels * 3, feature_channels, kernel_size=1, bias=True),
            nn.PReLU(feature_channels),
        )

    def forward(
        self,
        input_or_orig_feat: torch.Tensor,
        mirnet_features: torch.Tensor,
        illum_features: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        f_orig, f_mir, f_illum = self._prepare_branches(
            input_or_orig_feat, mirnet_features, illum_features
        )
        fused_base = self.proj(torch.cat([f_orig, f_mir, f_illum], dim=1))
        fused = fused_base + self.refine(fused_base)
        if not return_weights:
            return fused
        return fused, {}

