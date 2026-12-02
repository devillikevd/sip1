"""Generate MacNet-inspired publication-grade figures using real HybridMIRNet outputs."""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from models.hybrid_mirnet import build_ablation_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(cfg, ckpt_rel):
    m = build_ablation_model(cfg).to(device).eval()
    ckpt = torch.load(os.path.join(ROOT, ckpt_rel), map_location=device, weights_only=False)
    m.load_state_dict(ckpt["model_state_dict"])
    return m


def run_all_models_on_image(img_name="22.png"):
    lp = os.path.join(ROOT, "data/LOL/eval15/low", img_name)
    gp = os.path.join(ROOT, "data/LOL/eval15/high", img_name)
    x = to_tensor(Image.open(lp).convert("RGB")).unsqueeze(0).to(device)
    gt = to_tensor(Image.open(gp).convert("RGB")).unsqueeze(0).to(device)

    m_a = load_model("A", "experiments/config_A/checkpoints/best_model.pth")
    m_b = load_model("B", "experiments/ablation_B_15ep/checkpoints/best_model.pth")
    m_c = load_model("C", "experiments/ablation_C_15ep/checkpoints/best_model.pth")
    m_d = load_model("D", "experiments/config_D/checkpoints/best_model.pth")

    with torch.no_grad():
        out_a = m_a(x).clamp(0, 1)
        out_b = m_b(x).clamp(0, 1)
        out_c = m_c(x).clamp(0, 1)
        d_dict = m_d(x, return_dict=True)
        out_d = d_dict["enhanced"].clamp(0, 1)
        l_map = d_dict["illumination_map"].clamp(0, 1)
        i_illum = d_dict["illum_enhanced"].clamp(0, 1)
        w_s = d_dict["fusion_weights"]["spatial_weights"]  # (1, 3, H, W)

    def to_np(t):
        return t.squeeze(0).permute(1, 2, 0).cpu().numpy()

    return {
        "input": to_np(x),
        "gt": to_np(gt),
        "A": to_np(out_a),
        "B": to_np(out_b),
        "C": to_np(out_c),
        "D": to_np(out_d),
        "L": l_map.squeeze().cpu().numpy(),
        "I_illum": to_np(i_illum),
        "W_s": w_s.squeeze(0).cpu().numpy(),
    }


def make_architecture_fig(data):
    """MacNet Fig. 2 + Fig. 3 style detailed architecture with real thumbnails & inset blocks."""
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def box(x, y, w, h, title, fc="#F7F9FC", ec="#3A5A8C", lw=1.3, ls="-", title_color="#1D3557", fs=8.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(p)
        if title:
            ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top",
                    fontsize=fs, fontweight="bold", color=title_color)

    def subbox(x, y, w, h, text, fc="#FFFFFF", ec="#5C6B73", fs=7.0, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.5",
                           facecolor=fc, edgecolor=ec, linewidth=0.95)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color="#1A1A1A")

    def arrow(x1, y1, x2, y2, col="#2B2D42", lw=1.3, style="->"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=col, lw=lw, shrinkA=0, shrinkB=0))

    # ── Top Main Pipeline ──
    # Input thumbnail
    ax_in = ax.inset_axes([0.015, 0.57, 0.085, 0.24])
    ax_in.imshow(data["input"])
    ax_in.set_xticks([]); ax_in.set_yticks([])
    ax_in.set_title("Input I\n(B×3×H×W)", fontsize=7.5, fontweight="bold", pad=3)

    # Stage 1
    box(11.5, 22.5, 24.5, 23.5, "(a) Stage 1: Illumination Curve Estimator (74K)", fc="#FFF8EE", ec="#D97706", ls="--")
    subbox(12.8, 36.5, 10.2, 5.8, "3×3 Stem + 4×\nDW-ResBlock+SE\n(d=1,2,4,1)", fc="#FFEDD5", ec="#C2410C")
    subbox(24.5, 36.5, 10.2, 5.8, "Illum Head L\nCurve Head A_k\n(k=1..8)", fc="#FEF3C7", ec="#B45309")
    subbox(12.8, 28.5, 10.2, 5.8, "8-Step Quadratic\nX_k = X_{k-1} +\nA_k·X(1-X)", fc="#FFFFFF", ec="#D97706")
    subbox(24.5, 28.5, 10.2, 5.8, "BT.601 Chrom.\nProjection I_cp\n& Blend I_illum", fc="#FEF3C7", ec="#B45309")
    arrow(10.2, 34.0, 12.6, 39.2, col="#B45309")
    arrow(23.1, 39.2, 24.4, 39.2, col="#B45309")
    arrow(29.6, 36.3, 17.9, 34.5, col="#B45309")
    arrow(23.1, 31.4, 24.4, 31.4, col="#B45309")

    # Small L(x) heatmap inset inside Stage 1
    ax_l = ax.inset_axes([0.145, 0.480, 0.075, 0.095])
    ax_l.imshow(data["L"], cmap="jet", vmin=0, vmax=1)
    ax_l.set_xticks([]); ax_l.set_yticks([])
    ax_l.set_xlabel("Illum. L(x)", fontsize=6.3, labelpad=1.5)

    # Stage 2
    box(38.0, 22.5, 22.5, 23.5, "(b) Stage 2: MIRNet Backbone (32.21M)", fc="#EFF6FF", ec="#2563EB", ls="--")
    subbox(39.3, 36.5, 20.0, 5.6, "Reflect-Pad (4k) + Conv 3×3\n3× RRG (each: 2× MSRB)", fc="#DBEAFE", ec="#1D4ED8")
    subbox(39.3, 29.0, 20.0, 5.8, "Parallel Scales: H×W, H/2, H/4\nDAU (SA+CA) + SKFF Fusion", fc="#FFFFFF", ec="#2563EB")
    subbox(39.3, 23.8, 20.0, 3.8, "Unpad → I_mir (3ch) + F_mir (64ch)", fc="#DBEAFE", ec="#1D4ED8")
    arrow(34.8, 31.4, 39.1, 39.2, col="#1D4ED8")
    arrow(49.3, 36.3, 49.3, 35.0, col="#1D4ED8")
    arrow(49.3, 28.8, 49.3, 27.8, col="#1D4ED8")

    # Stage 3
    box(62.5, 22.5, 20.0, 23.5, "(c) Stage 3: Spatio-Channel AFF (186K)", fc="#F5F3FF", ec="#7C3AED", ls="--")
    subbox(63.7, 37.0, 17.6, 5.0, "OrigFeatEncoder(I) → F_orig\nInputs: [F_orig, F_mir, F_illum]", fc="#EDE9FE", ec="#6D28D9")
    subbox(63.7, 30.2, 17.6, 5.2, "SpatialGate (192→64→32→3)\nChannelAttn (GAP 64→16→3×64)", fc="#FFFFFF", ec="#7C3AED")
    subbox(63.7, 23.8, 17.6, 4.6, "Simplex W_s, W_c + Refine\n→ F_fused (64ch)", fc="#EDE9FE", ec="#6D28D9")
    arrow(59.5, 25.7, 63.5, 39.2, col="#6D28D9")
    arrow(72.5, 36.8, 72.5, 35.6, col="#6D28D9")
    arrow(72.5, 30.0, 72.5, 28.6, col="#6D28D9")

    # Stage 4
    box(84.5, 22.5, 13.5, 23.5, "(d) Stage 4 (76K)", fc="#ECFDF5", ec="#059669", ls="--")
    subbox(85.7, 36.5, 11.1, 5.5, "Residual Head\n2×3×3 Res +\n3×3 RGB", fc="#D1FAE5", ec="#047857")
    subbox(85.7, 30.2, 11.1, 4.6, "Î = clamp(\nI_mir + ΔI, 0, 1)", fc="#FFFFFF", ec="#059669", bold=True, fs=6.7)
    arrow(81.5, 26.1, 85.5, 39.2, col="#047857")
    arrow(91.2, 36.3, 91.2, 35.0, col="#047857")

    # Output thumbnail neatly inside bottom of Stage 4
    ax_out = ax.inset_axes([0.858, 0.482, 0.108, 0.125])
    ax_out.imshow(data["D"])
    ax_out.set_xticks([]); ax_out.set_yticks([])
    ax_out.set_title("Restored Î", fontsize=6.6, fontweight="bold", pad=1.5)

    # Skip connections at middle
    ax.plot([5.8, 5.8, 72.5], [27.0, 20.8, 20.8], color="#64748B", lw=1.1, ls=":")
    arrow(72.5, 20.8, 72.5, 22.3, col="#64748B", lw=1.1)
    ax.text(39.0, 19.6, "Direct Residual Pathway: Raw Input I → OrigFeatEncoder → F_orig (preserves crisp edges)",
            ha="center", va="center", fontsize=7.0, style="italic", color="#475569")

    # ── Bottom Detailed Sub-Module Insets (MacNet Fig. 3 style) ──
    box(2.0, 1.5, 30.0, 16.2, "(e) Dilated DW-ResBlock & SE (Stage 1)", fc="#FFFDF9", ec="#D97706", lw=1.0)
    subbox(3.5, 7.5, 5.0, 5.0, "DW 3×3\n(d∈1,2,4)", fc="#FFEDD5", ec="#C2410C", fs=6.5)
    subbox(10.0, 7.5, 5.0, 5.0, "PW 1×1\n+ PReLU", fc="#FEF3C7", ec="#B45309", fs=6.5)
    subbox(16.5, 7.5, 5.0, 5.0, "PW 1×1\n+ SE(r=4)", fc="#FEF3C7", ec="#B45309", fs=6.5)
    subbox(23.5, 7.5, 6.0, 5.0, "Residual\n+ Skip z", fc="#FFFFFF", ec="#D97706", fs=6.5)
    arrow(8.6, 10.0, 9.9, 10.0, col="#B45309", lw=1.0)
    arrow(15.1, 10.0, 16.4, 10.0, col="#B45309", lw=1.0)
    arrow(21.6, 10.0, 23.4, 10.0, col="#B45309", lw=1.0)
    ax.text(17.0, 3.6, "Bounded Jacobian: ∂X_k/∂X_{k-1} = 1 + A_k(1 - 2X_{k-1}) ∈ [0, 2]",
            ha="center", fontsize=6.7, color="#78350F")

    box(34.5, 1.5, 31.0, 16.2, "(f) Spatio-Channel AFF Arbitration (Stage 3)", fc="#FAF8FF", ec="#7C3AED", lw=1.0)
    subbox(36.0, 9.5, 13.0, 4.5, "SpatialGate: 1×1→3×3→3×3\n→ W_s (B,3,H,W)", fc="#EDE9FE", ec="#6D28D9", fs=6.4)
    subbox(36.0, 3.5, 13.0, 4.5, "ChannelAttn: GAP + 64→16→64\n→ W_c (B,3,64,1,1)", fc="#EDE9FE", ec="#6D28D9", fs=6.4)
    subbox(51.5, 6.2, 12.2, 5.5, "F_base = ∑ W_s · (3 W_c · F_b)\n+ 2×3×3 Refine", fc="#FFFFFF", ec="#7C3AED", fs=6.4)
    arrow(49.2, 11.7, 51.3, 9.5, col="#6D28D9", lw=1.0)
    arrow(49.2, 5.7, 51.3, 8.0, col="#6D28D9", lw=1.0)

    box(68.0, 1.5, 30.0, 16.2, "(g) Five-Term Progressive Loss (Stages 1–3)", fc="#F7FDF9", ec="#059669", lw=1.0)
    subbox(69.5, 9.2, 12.8, 5.0, "L_L1 + (1 - SSIM)\n+ L_VGG (Stage 2)", fc="#D1FAE5", ec="#047857", fs=6.5)
    subbox(83.8, 9.2, 12.8, 5.0, "L_smooth (Edge-TV)\n+ L_color (Stg 1–2)", fc="#D1FAE5", ec="#047857", fs=6.5)
    ax.text(83.0, 4.5, "Stage 1 (128×128) → Stage 2 (192×192, VGG)\n→ Stage 3 (L1=1.5, SSIM=0.5, w_color=0)",
            ha="center", va="center", fontsize=6.6, color="#065F46")

    plt.tight_layout(pad=0.2)
    out_p = os.path.join(ROOT, "paper_figures/fig1_architecture.png")
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


def make_macnet_heatmaps(data):
    """MacNet Fig. 7 + Fig. 8 style: RGB+Zoom, Luminance Heatmap, Error Map, Histogram."""
    cols = [
        ("Low-Light", data["input"]),
        ("Config A (Curve)", data["A"]),
        ("Config B (MIRNet)", data["B"]),
        ("Config C (No AFF)", data["C"]),
        ("HybridMIRNet (Ours)", data["D"]),
        ("Normal-Light GT", data["gt"]),
    ]
    gt = data["gt"]
    h, w, _ = gt.shape
    # Zoom box (center-left region with rich detail on scene 22)
    y0, y1, x0, x1 = int(h * 0.25), int(h * 0.60), int(w * 0.35), int(w * 0.62)

    fig, axes = plt.subplots(4, len(cols), figsize=(13.5, 7.6), dpi=200,
                             gridspec_kw={"height_ratios": [1.0, 0.95, 0.95, 0.72], "hspace": 0.24, "wspace": 0.08})

    for j, (title, img) in enumerate(cols):
        # Row 0: RGB + red box + zoomed inset
        ax = axes[0, j]
        ax.imshow(img)
        rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.4, edgecolor="#EF4444", facecolor="none")
        ax.add_patch(rect)
        # Zoomed crop in bottom-right corner
        ax_z = ax.inset_axes([0.54, 0.03, 0.44, 0.44])
        ax_z.imshow(img[y0:y1, x0:x1])
        ax_z.set_xticks([]); ax_z.set_yticks([])
        for sp in ax_z.spines.values():
            sp.set_edgecolor("#EF4444"); sp.set_linewidth(1.2)
        ax.set_title(title, fontsize=9.0, fontweight="bold", pad=4)
        ax.set_xticks([]); ax.set_yticks([])

        # Row 1: Luminance heatmap (jet)
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        ax1 = axes[1, j]
        im1 = ax1.imshow(lum, cmap="jet", vmin=0, vmax=1)
        ax1.set_xticks([]); ax1.set_yticks([])

        # Row 2: Absolute error map vs GT (jet)
        err = np.mean(np.abs(img - gt), axis=-1)
        ax2 = axes[2, j]
        im2 = ax2.imshow(err, cmap="jet", vmin=0, vmax=0.40)
        ax2.set_xticks([]); ax2.set_yticks([])

        # Row 3: Luminance Histogram (0-255, crisp blue like MacNet Fig. 7)
        ax3 = axes[3, j]
        ax3.hist((lum * 255.0).ravel(), bins=48, range=(0, 255), color="#2563EB", alpha=0.88)
        ax3.set_xlim(0, 255)
        ax3.set_yticks([])
        ax3.tick_params(axis="x", labelsize=6.5)
        ax3.grid(axis="x", alpha=0.25)

    # Row labels on left
    axes[0, 0].set_ylabel("RGB + Crop", fontsize=8.5, fontweight="bold")
    axes[1, 0].set_ylabel("Luminance\nHeatmap", fontsize=8.5, fontweight="bold")
    axes[2, 0].set_ylabel("Error Map\n|Î - Y|", fontsize=8.5, fontweight="bold")
    axes[3, 0].set_ylabel("Lum. Hist.", fontsize=8.5, fontweight="bold")

    # Colorbars on right
    fig.colorbar(im1, ax=axes[1, :], fraction=0.014, pad=0.01, aspect=14)
    fig.colorbar(im2, ax=axes[2, :], fraction=0.014, pad=0.01, aspect=14)

    out_p = os.path.join(ROOT, "paper_figures/fig_mac_heatmaps.png")
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


if __name__ == "__main__":
    d = run_all_models_on_image("22.png")
    make_architecture_fig(d)
    make_macnet_heatmaps(d)
