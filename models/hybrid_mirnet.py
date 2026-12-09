"""Complete Hybrid MIRNet + Deep Illumination Curve Fusion Model (Phase 5)
and Ablation Model Factory (Phase 7).

Preserves the original `MIRNet` implementation from root `model.py` without
modifying its architecture, while integrating:
  Input Image
    -> Illumination Estimation (IlluminationCurveEstimator)
    -> MIRNet Restoration (original MIRNet)
    -> Adaptive Feature Fusion (AdaptiveFeatureFusion)
    -> Final Refinement
    -> Enhanced Image
"""

import contextlib
import io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from model import MIRNet
from models.adaptive_fusion import (
    AdaptiveFeatureFusion,
    ConcatConvFusion,
    UniformAverageFusion,
    compute_snr_map,
)
from models.illumination_curve import IlluminationCurveEstimator


def _rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) * 0.564 + 0.5
    cr = (r - y) * 0.713 + 0.5
    return torch.cat([y, cb, cr], dim=1)


def _ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    y, cb, cr = ycbcr[:, 0:1], ycbcr[:, 1:2] - 0.5, ycbcr[:, 2:3] - 0.5
    r = y + 1.403 * cr
    g = y - 0.344 * cb - 0.714 * cr
    b = y + 1.773 * cb
    return torch.cat([r, g, b], dim=1)


def _rgb_to_hvi(rgb: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Simplified differentiable HVI-inspired polar chrominance + intensity space."""
    max_c, _ = rgb.max(dim=1, keepdim=True)
    min_c, _ = rgb.min(dim=1, keepdim=True)
    delta = max_c - min_c
    # Opponent color coordinates (H, V) scaled by saturation/intensity
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    h_coord = r - 0.5 * (g + b)
    v_coord = 0.8660254 * (g - b)
    intensity = max_c.clamp(min=eps)
    return torch.cat([h_coord, v_coord, intensity], dim=1)


def _hvi_to_rgb(hvi: torch.Tensor) -> torch.Tensor:
    h_c, v_c, intensity = hvi[:, 0:1], hvi[:, 1:2], hvi[:, 2:3]
    # Invert opponent axes (zero-mean chroma + intensity shift)
    r_rel = (2.0 / 3.0) * h_c
    g_rel = -(1.0 / 3.0) * h_c + (1.0 / 1.7320508) * v_c
    b_rel = -(1.0 / 3.0) * h_c - (1.0 / 1.7320508) * v_c
    rgb_rel = torch.cat([r_rel, g_rel, b_rel], dim=1)
    max_rel, _ = rgb_rel.max(dim=1, keepdim=True)
    return rgb_rel + (intensity - max_rel)


def _pad_to_multiple(x: torch.Tensor, multiple: int = 4) -> tuple[torch.Tensor, tuple[int, int]]:
    """Reflect-pad (B, C, H, W) so H and W are divisible by `multiple`."""
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    # Reflect padding requires pad < dim size; fall back to replicate for tiny tensors
    mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
    padded = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return padded, (pad_h, pad_w)


def _unpad(x: torch.Tensor, pads: tuple[int, int]) -> torch.Tensor:
    pad_h, pad_w = pads
    h = x.size(2) - pad_h
    w = x.size(3) - pad_w
    return x[:, :, :h, :w]


def _run_mirnet_features(
    mirnet: MIRNet,
    x: torch.Tensor,
    silence_prints: bool = True,
    use_checkpoint: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run unmodified MIRNet, returning both final image and pre-final-conv features."""
    x_pad, pads = _pad_to_multiple(x, multiple=4)
    ctx = contextlib.redirect_stdout(io.StringIO()) if silence_prints else contextlib.nullcontext()
    with ctx:
        feat = mirnet.first_conv(x_pad)
        if use_checkpoint and mirnet.training and torch.is_grad_enabled():
            for rrg in mirnet.mir_blocks:
                feat = grad_ckpt(rrg, feat, use_reentrant=False)
        else:
            feat = mirnet.mir_blocks(feat)
        out_pad = mirnet.final_conv(feat) + x_pad
    feat_unpad = _unpad(feat, pads)
    out_unpad = _unpad(out_pad, pads)
    return out_unpad, feat_unpad


class FinalRefinementBlock(nn.Module):
    """Lightweight residual refinement head mapping fused features to RGB residual."""

    def __init__(self, feature_channels: int = 64, out_channels: int = 3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(feature_channels),
            nn.Conv2d(feature_channels, feature_channels, kernel_size=3, padding=1, bias=True),
            nn.PReLU(feature_channels),
        )
        self.to_rgb = nn.Conv2d(feature_channels, out_channels, kernel_size=3, padding=1, bias=True)

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        res = fused_features + self.body(fused_features)
        return self.to_rgb(res)


class IlluminationOnlyNet(nn.Module):
    """Ablation Config A: Illumination Curve Estimation branch only."""

    def __init__(self, base_channels: int = 32, feature_channels: int = 64, num_iters: int = 8):
        super().__init__()
        self.illumination = IlluminationCurveEstimator(
            in_channels=3,
            base_channels=base_channels,
            feature_channels=feature_channels,
            num_iters=num_iters,
        )

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        return self.illumination(x, return_dict=return_dict)


class BaselineMIRNetNet(nn.Module):
    """Ablation Config B: Original MIRNet architecture wrapped safely for any resolution."""

    def __init__(self, silence_prints: bool = True, **mirnet_kwargs):
        super().__init__()
        self.silence_prints = silence_prints
        self.mirnet = MIRNet(**mirnet_kwargs)

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        x_clamped = torch.clamp(x, 0.0, 1.0)
        mir_out, mir_feat = _run_mirnet_features(
            self.mirnet,
            x_clamped,
            silence_prints=self.silence_prints,
            use_checkpoint=getattr(self, "grad_checkpoint", False),
        )
        enhanced = torch.clamp(mir_out, 0.0, 1.0)
        if not return_dict:
            return enhanced
        return {"enhanced": enhanced, "mirnet_features": mir_feat}


class SequentialMIRNetIllumNet(nn.Module):
    """Ablation Config C: Sequential Illumination Estimation -> MIRNet (no Adaptive Fusion)."""

    def __init__(
        self,
        base_channels: int = 32,
        feature_channels: int = 64,
        num_iters: int = 8,
        silence_prints: bool = True,
        **mirnet_kwargs,
    ):
        super().__init__()
        self.silence_prints = silence_prints
        self.illumination = IlluminationCurveEstimator(
            in_channels=3,
            base_channels=base_channels,
            feature_channels=feature_channels,
            num_iters=num_iters,
        )
        self.mirnet = MIRNet(**mirnet_kwargs)

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        x_clamped = torch.clamp(x, 0.0, 1.0)
        illum_out = self.illumination(x_clamped, return_dict=True)
        mir_out, mir_feat = _run_mirnet_features(
            self.mirnet,
            illum_out["enhanced"],
            silence_prints=self.silence_prints,
            use_checkpoint=getattr(self, "grad_checkpoint", False),
        )
        enhanced = torch.clamp(mir_out, 0.0, 1.0)
        if not return_dict:
            return enhanced
        return {
            "enhanced": enhanced,
            "illum_enhanced": illum_out["enhanced"],
            "illumination_map": illum_out["illumination_map"],
            "curve_maps": illum_out["curve_maps"],
            "mirnet_features": mir_feat,
        }


class HybridMIRNet(nn.Module):
    """Ablation Config D (Proposed Full Model):
    Input -> Illumination Curve Estimator -> MIRNet -> Adaptive Feature Fusion -> Final Refinement.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 64,
        illum_base_channels: int = 32,
        num_iters: int = 8,
        num_MSRB: int = 2,
        num_RRG: int = 3,
        height: int = 3,
        width: int = 2,
        bias: bool = False,
        silence_prints: bool = True,
        use_illum_attn: bool = False,
        use_snr_prior: bool = False,
        color_space: str = "srgb",
    ):
        super().__init__()
        self.silence_prints = silence_prints
        self.use_illum_attn = use_illum_attn
        self.use_snr_prior = use_snr_prior
        self.color_space = color_space.lower()

        # Stage 1: Deep Illumination Curve Estimation
        self.illumination = IlluminationCurveEstimator(
            in_channels=in_channels,
            base_channels=illum_base_channels,
            feature_channels=num_features,
            num_iters=num_iters,
        )

        # Stage 2: Original MIRNet Restoration (unmodified class from model.py)
        self.mirnet = MIRNet(
            in_c=in_channels,
            out_c=out_channels,
            num_features=num_features,
            kernel_size=3,
            stride=2,
            num_MSRB=num_MSRB,
            num_RRG=num_RRG,
            height=height,
            width=width,
            bias=bias,
        )

        # Stage 3: Adaptive Feature Fusion (original input + MIRNet + illumination features)
        self.fusion = AdaptiveFeatureFusion(
            in_channels=in_channels,
            feature_channels=num_features,
            reduction=4,
            use_illum_attn=use_illum_attn,
            use_snr_prior=use_snr_prior,
        )

        # Stage 4: Final RGB/YCbCr/HVI Residual Refinement
        self.refinement = FinalRefinementBlock(
            feature_channels=num_features,
            out_channels=out_channels,
        )

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        x_clamped = torch.clamp(x, 0.0, 1.0)

        # 1. Illumination curve estimation
        illum_out = self.illumination(x_clamped, return_dict=True)
        illum_enhanced = illum_out["enhanced"]
        illum_features = illum_out["features"]
        illum_map = illum_out["illumination_map"]
        snr_map = compute_snr_map(x_clamped) if self.use_snr_prior else None

        # 2. MIRNet restoration on illumination-enhanced image
        mir_out, mir_features = _run_mirnet_features(
            self.mirnet,
            illum_enhanced,
            silence_prints=self.silence_prints,
            use_checkpoint=getattr(self, "grad_checkpoint", False),
        )

        # 3. Adaptive fusion of original input, MIRNet features, and illumination features
        fused_features, fusion_weights = self.fusion(
            x_clamped,
            mir_features,
            illum_features,
            return_weights=True,
            illumination_map=illum_map if self.use_illum_attn else None,
            snr_map=snr_map,
        )

        # 4. Final refinement over restored output (sRGB, YCbCr, or HVI)
        refined_residual = self.refinement(fused_features)
        if self.color_space == "ycbcr":
            base_cs = _rgb_to_ycbcr(torch.clamp(mir_out, 0.0, 1.0).float())
            enhanced = torch.clamp(_ycbcr_to_rgb(base_cs + refined_residual.float()), 0.0, 1.0).to(mir_out.dtype)
        elif self.color_space == "hvi":
            base_cs = _rgb_to_hvi(torch.clamp(mir_out, 0.0, 1.0).float())
            enhanced = torch.clamp(_hvi_to_rgb(base_cs + refined_residual.float()), 0.0, 1.0).to(mir_out.dtype)
        else:
            enhanced = torch.clamp(mir_out + refined_residual, 0.0, 1.0)

        if not return_dict:
            return enhanced

        return {
            "enhanced": enhanced,
            "illum_enhanced": illum_enhanced,
            "mirnet_output": torch.clamp(mir_out, 0.0, 1.0),
            "illumination_map": illum_map,
            "curve_maps": illum_out["curve_maps"],
            "fusion_weights": fusion_weights,
            "fused_features": fused_features,
            "snr_map": snr_map,
        }


class NoCurveHybridNet(nn.Module):
    """Ablation Config E: Identity Stage-1 (no curve) + MIRNet + 2-branch AFF + Stage-4 Head."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 64,
        num_MSRB: int = 2,
        num_RRG: int = 3,
        height: int = 3,
        width: int = 2,
        bias: bool = False,
        silence_prints: bool = True,
    ):
        super().__init__()
        self.silence_prints = silence_prints
        self.mirnet = MIRNet(
            in_c=in_channels,
            out_c=out_channels,
            num_features=num_features,
            kernel_size=3,
            stride=2,
            num_MSRB=num_MSRB,
            num_RRG=num_RRG,
            height=height,
            width=width,
            bias=bias,
        )
        self.fusion = AdaptiveFeatureFusion(
            in_channels=in_channels,
            feature_channels=num_features,
            reduction=4,
            num_branches=2,
        )
        self.refinement = FinalRefinementBlock(
            feature_channels=num_features,
            out_channels=out_channels,
        )

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        x_clamped = torch.clamp(x, 0.0, 1.0)
        mir_out, mir_features = _run_mirnet_features(
            self.mirnet,
            x_clamped,
            silence_prints=self.silence_prints,
            use_checkpoint=getattr(self, "grad_checkpoint", False),
        )
        fused_features, fusion_weights = self.fusion(
            x_clamped, mir_features, return_weights=True
        )
        refined_residual = self.refinement(fused_features)
        enhanced = torch.clamp(mir_out + refined_residual, 0.0, 1.0)
        if not return_dict:
            return enhanced
        return {
            "enhanced": enhanced,
            "mirnet_output": torch.clamp(mir_out, 0.0, 1.0),
            "fusion_weights": fusion_weights,
            "fused_features": fused_features,
        }


class UniformFusionHybridNet(HybridMIRNet):
    """Ablation Config F: Stage-1 + MIRNet + Uniform 1/3 Avg Fusion + Stage-4 Head."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fusion = UniformAverageFusion(
            in_channels=kwargs.get("in_channels", 3),
            feature_channels=kwargs.get("num_features", 64),
        )


class ConcatFusionHybridNet(HybridMIRNet):
    """Ablation Config G: Stage-1 + MIRNet + Concat+1x1 Conv Fusion + Stage-4 Head."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fusion = ConcatConvFusion(
            in_channels=kwargs.get("in_channels", 3),
            feature_channels=kwargs.get("num_features", 64),
        )


CONFIG_DESCRIPTIONS = {
    "A": "Illumination branch only (IlluminationCurveEstimator)",
    "B": "Original MIRNet only (Baseline)",
    "C": "MIRNet + Illumination estimation (Sequential, no Adaptive Fusion)",
    "D": "MIRNet + Illumination estimation + Adaptive Feature Fusion (Proposed Hybrid)",
    "E": "Identity Stage-1 (No Curve) + MIRNet + 2-Branch AFF + Stage-4 Head",
    "F": "Curve + MIRNet + Uniform 1/3 Averaging Fusion + Stage-4 Head",
    "G": "Curve + MIRNet + Concat+1x1 Conv Fusion + Stage-4 Head",
    "L_MIR": "Lightweight HybridMIRNet (~5.48M params) with Phase 2 Illumination + SNR + AFF",
    "L_RST": "Lightweight HybridRestormer (~2.89M params, MDTA+GDFN) with Phase 2 Illumination + SNR + AFF",
}


def build_ablation_model(config: str = "D", **kwargs) -> nn.Module:
    """Instantiate one of the ablation/lightweight configurations A-G, L_MIR, L_RST."""
    cfg = config.strip().upper()
    from models.light_hybrid import HybridRestormer, LightHybridMIRNet

    builders = {
        "A": IlluminationOnlyNet,
        "B": BaselineMIRNetNet,
        "C": SequentialMIRNetIllumNet,
        "D": HybridMIRNet,
        "E": NoCurveHybridNet,
        "F": UniformFusionHybridNet,
        "G": ConcatFusionHybridNet,
        "L_MIR": LightHybridMIRNet,
        "L_RST": HybridRestormer,
    }
    if cfg not in builders:
        raise ValueError(
            f"Unknown ablation config '{config}'. Expected one of: {', '.join(builders)}."
        )
    return builders[cfg](**kwargs)

