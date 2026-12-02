"""Generate all figures for the SecureVision research paper."""
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "..", "paper_figures")
os.makedirs(OUT, exist_ok=True)

# ── Figure 1: Detailed Internal Architecture Diagram ──
def fig_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(12.0, 4.6))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, txt, col, ec="#222", fs=6.5, fw="bold", ls="-"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06",
            facecolor=col, edgecolor=ec, linewidth=1.1, linestyle=ls
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, fontfamily="serif", weight=fw)

    def arr(x1, y1, x2, y2, col="#333", lw=1.2, ls="-", rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=lw, color=col, linestyle=ls,
                                    connectionstyle=f"arc3,rad={rad}"))

    # Outer Stage Containers
    box(1.15, 0.75, 3.05, 3.35, "", "#FFF8E1", ec="#E65100", ls="--")
    ax.text(2.67, 3.92, "Stage 1: Illumination Curve Estimator (74,317 params)", ha="center", fontsize=7.2, fontfamily="serif", weight="bold", color="#BF360C")

    box(4.45, 0.75, 2.75, 3.35, "", "#E3F2FD", ec="#1565C0", ls="--")
    ax.text(5.82, 3.92, "Stage 2: MIRNet Backbone (32.21M)", ha="center", fontsize=7.2, fontfamily="serif", weight="bold", color="#0D47A1")

    box(7.45, 0.75, 2.65, 3.35, "", "#F3E5F5", ec="#6A1B9A", ls="--")
    ax.text(8.77, 3.92, "Stage 3: Adaptive Feature Fusion (186K)", ha="center", fontsize=7.2, fontfamily="serif", weight="bold", color="#4A148C")

    box(10.32, 0.75, 1.50, 3.35, "", "#FFEBEE", ec="#C62828", ls="--")
    ax.text(11.07, 3.92, "Stage 4 (76K)", ha="center", fontsize=7.2, fontfamily="serif", weight="bold", color="#B71C1C")

    # Input
    box(0.10, 2.10, 0.85, 0.85, "Input I\n(B×3×H×W)", "#E8F5E9", ec="#2E7D32")

    # Stage 1 internals
    box(1.30, 2.95, 1.25, 0.72, "Stem + Dilated\nDW-ResBlocks\n(d = 1, 2, 4, 1) + SE", "#FFE0B2", fs=6.0)
    box(2.75, 3.02, 1.30, 0.62, "Illum. Head → L(x)\nCurve Head → A_k\n(K = 8 maps)", "#FFCC80", fs=6.0)
    box(1.30, 1.80, 1.25, 0.72, "8-Step Quadratic\nCurve Iteration\nX_k = X_{k-1}+A_k·...", "#FFE0B2", fs=6.0)
    box(2.75, 1.80, 1.30, 0.72, "Gain + BT.601\nChromaticity Proj.\n→ I_illum", "#FFCC80", fs=6.0)
    box(2.00, 0.92, 1.45, 0.55, "Feature Proj.\n→ F_illum (64-ch)", "#FFE0B2", fs=6.0)

    # Stage 2 internals
    box(4.62, 2.85, 2.40, 0.80, "Reflect Pad (÷4) + Conv 3×3\n3× RRG (each: 2× MSRB)\nParallel Streams: H, H/2, H/4", "#BBDEFB", fs=6.0)
    box(4.62, 1.85, 2.40, 0.72, "DAU (SA + CA) & SKFF\nAnti-Aliased DownSample\n→ F_mir (64-ch)", "#90CAF9", fs=6.0)
    box(4.62, 0.92, 2.40, 0.58, "Final Conv + Residual\n→ I_mir (B×3×H×W)", "#BBDEFB", fs=6.0)

    # Stage 3 internals
    box(7.62, 2.90, 2.30, 0.72, "OrigFeatureEncoder\nI → F_orig (64-ch)", "#E1BEE7", fs=6.0)
    box(7.62, 1.92, 2.30, 0.72, "SpatialGate (Softmax) → W_s\nChannel MLP (GAP) → W_c", "#CE93D8", fs=6.0)
    box(7.62, 0.92, 2.30, 0.62, "Joint Fusion + Refine\n→ F_fused (64-ch)", "#E1BEE7", fs=6.0)

    # Stage 4 internals
    box(10.45, 2.30, 1.24, 0.95, "Conv 3×3 + PReLU\nResidual Head\n→ ΔI_refine", "#FFCDD2", fs=6.0)
    box(10.45, 1.05, 1.24, 0.85, "(+) + Clamp [0,1]\nOutput Î\n(B×3×H×W)", "#C8E6C9", ec="#2E7D32", fs=6.2)

    # Arrows
    arr(0.95, 2.52, 1.30, 3.30)  # I -> Stem
    arr(2.55, 3.31, 2.75, 3.31)  # Stem -> Heads
    arr(2.75, 3.10, 2.55, 2.35)  # Heads -> Curve iter
    arr(2.55, 2.16, 2.75, 2.16)  # Curve iter -> BT.601
    arr(3.40, 1.80, 3.10, 1.47)  # I_illum -> F_illum
    arr(4.05, 2.16, 4.62, 3.15)  # I_illum -> MIRNet
    arr(5.82, 2.85, 5.82, 2.57)  # RRG -> DAU
    arr(5.82, 1.85, 5.82, 1.50)  # DAU -> I_mir
    arr(7.02, 2.21, 7.62, 2.28)  # F_mir -> SpatialGate
    arr(3.45, 1.19, 7.62, 2.05, col="#6A1B9A", ls="--")  # F_illum -> SpatialGate
    arr(0.52, 2.95, 7.62, 3.30, col="#2E7D32", ls="--", rad=-0.22)  # I -> OrigEncoder
    arr(8.77, 2.90, 8.77, 2.64)  # F_orig -> SpatialGate
    arr(8.77, 1.92, 8.77, 1.54)  # Gate -> F_fused
    arr(9.92, 1.23, 10.45, 2.77)  # F_fused -> Stage 4
    arr(11.07, 2.30, 11.07, 1.90)  # ΔI -> Output
    arr(7.02, 1.15, 10.45, 1.35, col="#1565C0", ls="--")  # I_mir -> (+)

    ax.text(6.0, 0.22, "Skip Connections: Raw Input (F_orig), Illumination Features (F_illum), and Restored MIRNet Image (I_mir)",
            ha="center", fontsize=7.0, fontfamily="serif", style="italic", color="#444")

    plt.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig1_architecture.png"), dpi=250, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  ✓ Figure 1 (detailed architecture) saved")


# ── Figure 2: Training Curves (Config A and Config D) ──
def fig_training_curves():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))

    # Config A
    df_a = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "experiments", "config_A", "training_history.csv"))
    # Config D
    df_d = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "experiments", "config_D", "training_history.csv"))

    # Loss
    axes[0].plot(df_a["epoch"], df_a["train_total"], label="Config A Train", color="#FF9800", linewidth=1.2)
    axes[0].plot(df_a["epoch"], df_a["val_total"], label="Config A Val", color="#FF9800", linestyle="--", linewidth=1.2)
    axes[0].plot(df_d["epoch"], df_d["train_total"], label="Config D Train", color="#E53935", linewidth=1.2)
    axes[0].plot(df_d["epoch"], df_d["val_total"], label="Config D Val", color="#E53935", linestyle="--", linewidth=1.2)
    axes[0].set_title("Total Loss", fontsize=9, fontfamily="serif")
    axes[0].set_xlabel("Epoch", fontsize=8)
    axes[0].set_ylabel("Loss", fontsize=8)
    axes[0].legend(fontsize=6, loc="upper right")
    axes[0].grid(True, alpha=0.3)
    axes[0].tick_params(labelsize=7)

    # PSNR
    axes[1].plot(df_a["epoch"], df_a["train_psnr"], label="Config A Train", color="#FF9800", linewidth=1.2)
    axes[1].plot(df_a["epoch"], df_a["val_psnr"], label="Config A Val", color="#FF9800", linestyle="--", linewidth=1.2)
    axes[1].plot(df_d["epoch"], df_d["train_psnr"], label="Config D Train", color="#E53935", linewidth=1.2)
    axes[1].plot(df_d["epoch"], df_d["val_psnr"], label="Config D Val", color="#E53935", linestyle="--", linewidth=1.2)
    axes[1].set_title("PSNR (dB)", fontsize=9, fontfamily="serif")
    axes[1].set_xlabel("Epoch", fontsize=8)
    axes[1].set_ylabel("PSNR (dB)", fontsize=8)
    axes[1].legend(fontsize=6, loc="lower right")
    axes[1].grid(True, alpha=0.3)
    axes[1].tick_params(labelsize=7)

    # SSIM
    axes[2].plot(df_a["epoch"], df_a["train_ssim"], label="Config A Train", color="#FF9800", linewidth=1.2)
    axes[2].plot(df_a["epoch"], df_a["val_ssim"], label="Config A Val", color="#FF9800", linestyle="--", linewidth=1.2)
    axes[2].plot(df_d["epoch"], df_d["train_ssim"], label="Config D Train", color="#E53935", linewidth=1.2)
    axes[2].plot(df_d["epoch"], df_d["val_ssim"], label="Config D Val", color="#E53935", linestyle="--", linewidth=1.2)
    axes[2].set_title("SSIM", fontsize=9, fontfamily="serif")
    axes[2].set_xlabel("Epoch", fontsize=8)
    axes[2].set_ylabel("SSIM", fontsize=8)
    axes[2].legend(fontsize=6, loc="lower right")
    axes[2].grid(True, alpha=0.3)
    axes[2].tick_params(labelsize=7)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_training_curves.png"), dpi=250, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig2_training_curves.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  ✓ Figure 2 saved")


# ── Figure 3: Ablation Comparison Bar Chart ──
def fig_ablation():
    configs = ["A", "B", "C", "D"]
    params_m = [0.074, 32.213, 32.287, 32.549]
    
    # Config A: best val from 20 epochs = 19.04 PSNR, 0.640 SSIM
    # Config D: 100 epochs eval15 = 21.34 PSNR, 0.834 SSIM
    # Config B, C: not separately trained, only untrained verification available
    psnr_trained = [19.04, None, None, 22.02]
    ssim_trained = [0.640, None, None, 0.841]
    
    infer_ms = [62.06, 4041.09, 4007.76, 4310.55]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    colors = ["#FF9800", "#2196F3", "#4CAF50", "#E53935"]

    # PSNR
    bars_psnr = []
    labels_psnr = []
    for i, (c, p) in enumerate(zip(configs, psnr_trained)):
        if p is not None:
            bars_psnr.append(axes[0].bar(c, p, color=colors[i], width=0.6, edgecolor="#333", linewidth=0.8))
            axes[0].text(i * 0.0 + (0 if c == "A" else 3), p + 0.2, f"{p:.2f}", ha="center", fontsize=7, fontfamily="serif")
        else:
            bars_psnr.append(axes[0].bar(c, 0, color=colors[i], width=0.6, alpha=0.3, edgecolor="#333", linewidth=0.8))
            axes[0].text(i * 0.0 + (1 if c == "B" else 2), 1.0, "N/T", ha="center", fontsize=6, color="#888")

    axes[0].set_title("Val PSNR (dB)", fontsize=9, fontfamily="serif")
    axes[0].set_ylabel("PSNR (dB)", fontsize=8)
    axes[0].tick_params(labelsize=7)
    axes[0].grid(axis="y", alpha=0.3)

    # SSIM
    for i, (c, s) in enumerate(zip(configs, ssim_trained)):
        if s is not None:
            axes[1].bar(c, s, color=colors[i], width=0.6, edgecolor="#333", linewidth=0.8)
            axes[1].text(i * 0.0 + (0 if c == "A" else 3), s + 0.01, f"{s:.3f}", ha="center", fontsize=7, fontfamily="serif")
        else:
            axes[1].bar(c, 0, color=colors[i], width=0.6, alpha=0.3, edgecolor="#333", linewidth=0.8)
            axes[1].text(i * 0.0 + (1 if c == "B" else 2), 0.03, "N/T", ha="center", fontsize=6, color="#888")

    axes[1].set_title("Val SSIM", fontsize=9, fontfamily="serif")
    axes[1].set_ylabel("SSIM", fontsize=8)
    axes[1].tick_params(labelsize=7)
    axes[1].grid(axis="y", alpha=0.3)

    # Parameters (log scale)
    for i, (c, p) in enumerate(zip(configs, params_m)):
        axes[2].bar(c, p, color=colors[i], width=0.6, edgecolor="#333", linewidth=0.8)
        axes[2].text(i, p * 1.15, f"{p:.2f}M", ha="center", fontsize=6.5, fontfamily="serif")
    axes[2].set_yscale("log")
    axes[2].set_title("Parameters (M)", fontsize=9, fontfamily="serif")
    axes[2].set_ylabel("Parameters (M)", fontsize=8)
    axes[2].tick_params(labelsize=7)
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_ablation.png"), dpi=250, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig3_ablation.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  ✓ Figure 3 saved")


if __name__ == "__main__":
    print("Generating paper figures...")
    fig_architecture()
    fig_training_curves()
    fig_ablation()
    print(f"All figures saved to {OUT}")

