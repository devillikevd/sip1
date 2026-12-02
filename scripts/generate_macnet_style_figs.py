"""Generate MacNet-inspired full-width zoomed visual comparisons and
multi-heatmap interpretability figures using the final 130-epoch HybridMIRNet.
"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from models.hybrid_mirnet import HybridMIRNet
from models.illumination_curve import IlluminationCurveEstimator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def run_single_pass(model: torch.nn.Module, img_np: np.ndarray, device: torch.device):
    t = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        out_dict = model(t, return_dict=True)
        imap = out_dict["illumination_map"].squeeze().cpu().numpy()
        ws = out_dict["fusion_weights"]["spatial_weights"].squeeze(0).cpu().numpy()  # (3, H, W)
        illum_only = out_dict["illum_enhanced"].squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0, 1)
        merged = model(t).squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0)
    return merged, illum_only, imap, ws


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating MacNet-style figures on {device}...")

    model_d = HybridMIRNet().to(device).eval()
    ck_d = torch.load(os.path.join(ROOT, "experiments/config_D/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_d.load_state_dict(ck_d["model_state_dict"] if "model_state_dict" in ck_d else ck_d)

    model_a = IlluminationCurveEstimator().to(device).eval()
    ck_a = torch.load(os.path.join(ROOT, "experiments/config_A/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_a.load_state_dict(ck_a["model_state_dict"] if "model_state_dict" in ck_a else ck_a, strict=False)

    # ── 1. Full-Width Zoomed LOL Comparison (3 scenes x 5 columns) ──
    # Columns: Input | Config A (Curve) | Stage-1 Illum (I_illum) | HybridMIRNet (Ours) | Ground Truth
    scenes = [
        ("22.png", (120, 220, 120, 120)),
        ("23.png", (100, 180, 120, 120)),
        ("146.png", (140, 240, 120, 120)),
    ]
    fig, axes = plt.subplots(len(scenes) * 2, 5, figsize=(12.0, 8.2), gridspec_kw={"height_ratios": [1.6, 1.0] * len(scenes)})
    col_titles = [
        "(a) Low-Light Input",
        "(b) Curve-Only (Config A)",
        "(c) Illum. Branch (I_illum)",
        "(d) HybridMIRNet (Ours)",
        "(e) Normal-Light GT",
    ]

    heat_cache = []
    for idx, (fname, (y0, x0, ch, cw)) in enumerate(scenes):
        low = load_rgb(os.path.join(ROOT, "data/LOL/eval15/low", fname))
        gt = load_rgb(os.path.join(ROOT, "data/LOL/eval15/high", fname))
        with torch.no_grad():
            t_in = torch.from_numpy(low.transpose(2, 0, 1)).unsqueeze(0).to(device)
            out_a = model_a(t_in).squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0)
        out_d, illum_only, imap, ws = run_single_pass(model_d, low, device)
        heat_cache.append((fname, low, out_d, gt, imap, ws))

        p_d = psnr_fn(gt, out_d, data_range=1.0)
        s_d = ssim_fn(gt, out_d, data_range=1.0, channel_axis=2)
        p_a = psnr_fn(gt, out_a, data_range=1.0)
        s_a = ssim_fn(gt, out_a, data_range=1.0, channel_axis=2)

        imgs = [
            (low, f"Scene {fname[:-4]}"),
            (out_a, f"{p_a:.2f} dB / {s_a:.3f}"),
            (illum_only, "Stage-1 Pre-Cond."),
            (out_d, f"{p_d:.2f} dB / {s_d:.3f}"),
            (gt, "Reference"),
        ]
        r_full = idx * 2
        r_zoom = idx * 2 + 1
        for c, (im, lbl) in enumerate(imgs):
            ax = axes[r_full, c]
            ax.imshow(im)
            rect = patches.Rectangle((x0, y0), cw, ch, linewidth=1.3, edgecolor="#FF3D00", facecolor="none")
            ax.add_patch(rect)
            ax.set_xticks([]); ax.set_yticks([])
            if idx == 0:
                ax.set_title(col_titles[c], fontsize=8.5, fontfamily="serif", fontweight="bold")
            ax.set_xlabel(lbl, fontsize=7, fontfamily="serif", labelpad=1.5)

            az = axes[r_zoom, c]
            az.imshow(im[y0:y0+ch, x0:x0+cw])
            az.set_xticks([]); az.set_yticks([])
            for sp in az.spines.values():
                sp.set_edgecolor("#FF3D00")
                sp.set_linewidth(1.1)

    plt.tight_layout(pad=0.45)
    fig.savefig(os.path.join(OUT_DIR, "fig_mac_lol_zoom.png"), dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig_mac_lol_zoom.png saved")

    # ── 2. Full-Width Multi-Heatmap & Histogram Interpretability Figure ──
    # Columns: Input | Illum L(x) | Fusion W_s(MIRNet) | Abs Error |Î - Y| | Luminance Histogram
    fig, axes = plt.subplots(len(heat_cache), 5, figsize=(12.0, 5.8))
    h_titles = [
        "(a) Low-Light Input",
        "(b) Illum. Map L(x)",
        "(c) MIRNet Gate W_s",
        "(d) Error Map |Î - Y|",
        "(e) Luminance Histogram",
    ]
    for r, (fname, low, out_d, gt, imap, ws) in enumerate(heat_cache):
        err = np.mean(np.abs(out_d - gt), axis=2)
        panels = [
            (low, None, None),
            (imap, "inferno", (0.0, 1.0)),
            (ws[1], "viridis", (0.0, 1.0)),
            (err, "jet", (0.0, 0.35)),
        ]
        for c, (arr, cmap, clim) in enumerate(panels):
            ax = axes[r, c]
            if cmap is None:
                ax.imshow(arr)
            else:
                im = ax.imshow(arr, cmap=cmap, vmin=clim[0], vmax=clim[1])
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(h_titles[c], fontsize=8.5, fontfamily="serif", fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"Scene {fname[:-4]}", fontsize=8, fontfamily="serif", fontweight="bold")

        axh = axes[r, 4]
        lin = (0.299 * low[:,:,0] + 0.587 * low[:,:,1] + 0.114 * low[:,:,2]).ravel() * 255.0
        lout = (0.299 * out_d[:,:,0] + 0.587 * out_d[:,:,1] + 0.114 * out_d[:,:,2]).ravel() * 255.0
        lgt = (0.299 * gt[:,:,0] + 0.587 * gt[:,:,1] + 0.114 * gt[:,:,2]).ravel() * 255.0
        axh.hist(lin, bins=40, range=(0, 255), alpha=0.4, color="#5C6BC0", label="Input", density=True)
        axh.hist(lout, bins=40, range=(0, 255), alpha=0.6, color="#E53935", label="Ours", density=True)
        axh.hist(lgt, bins=40, range=(0, 255), histtype="step", lw=1.2, color="#2E7D32", label="GT", density=True)
        if r == 0:
            axh.set_title(h_titles[4], fontsize=8.5, fontfamily="serif", fontweight="bold")
            axh.legend(fontsize=6.5, loc="upper right")
        axh.tick_params(labelsize=6.5)
        axh.grid(alpha=0.25)

    plt.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT_DIR, "fig_mac_heatmaps.png"), dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig_mac_heatmaps.png saved")


if __name__ == "__main__":
    main()

