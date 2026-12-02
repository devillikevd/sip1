"""Generate 4 more MacNet-inspired real-data diagrams & visual comparisons."""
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

from scripts.generate_extra_diagrams import run_models_on, rgb_to_lum, load_model, device


def make_related_taxonomy_fig(data_22):
    """Compact visual taxonomy + failure-mode comparison for Section II (fills Page 2 right col)."""
    fig = plt.figure(figsize=(6.8, 4.4), dpi=220)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.10)

    # Top row: 4 real failure/success visual modes on LOL 22.png (zoomed crop)
    ry, rx, rh, rw = 120, 180, 140, 180
    panels = [
        ("input", "Raw Input\n(6.80 dB)", "#64748B"),
        ("A", "Config A: Curve\n(Noise Grain)", "#D97706"),
        ("C", "Config C: No AFF\n(Edge Washout)", "#0284C7"),
        ("D", "HybridMIRNet\n(22.02 dB / 0.841)", "#16A34A"),
    ]
    for j, (k, title, col) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        crop = data_22[k][ry:ry+rh, rx:rx+rw]
        ax.imshow(np.clip(crop, 0, 1))
        ax.set_title(title, fontsize=7.6, fontweight="bold", color=col, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(1.6)

    # Bottom row: Paradigm Trade-off Map (Params vs SSIM across LLIE families)
    ax_b = fig.add_subplot(gs[1, :])
    pts = [
        ("Zero-DCE [2]\n(Curve)", 0.079, 0.559, "#8B5CF6", (8, -4)),
        ("RetinexNet [3]\n(Retinex)", 0.84, 0.560, "#64748B", (8, 4)),
        ("EnlightenGAN [8]\n(GAN)", 8.64, 0.651, "#78716C", (8, -4)),
        ("KinD [7]\n(Retinex+CNN)", 8.02, 0.775, "#10B981", (-62, -16)),
        ("URetinex [14]\n(Unfolding)", 0.40, 0.835, "#0EA5E9", (8, -6)),
        ("Restormer [9]", 26.13, 0.816, "#F59E0B", (-58, -14)),
        ("MIRNet [1]", 31.79, 0.830, "#2563EB", (8, -10)),
        ("HybridMIRNet (Ours)", 32.55, 0.8414, "#E11D48", (-95, 7)),
    ]
    for name, pm, ss, c, ofs in pts:
        sz = 110 if "Ours" in name else 55
        mk = "*" if "Ours" in name else "o"
        ax_b.scatter(pm, ss * 100, s=sz, c=c, marker=mk, edgecolors="#0F172A", linewidths=0.7, zorder=4)
        ax_b.annotate(name, (pm, ss * 100), xytext=ofs, textcoords="offset points",
                      fontsize=6.5, fontweight="bold" if "Ours" in name else "normal",
                      color="#9F1239" if "Ours" in name else "#1E293B")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.04, 65)
    ax_b.set_ylim(50, 89)
    ax_b.set_xlabel("Model Parameters (M, log scale)", fontsize=7.8, fontweight="bold")
    ax_b.set_ylabel("LOL eval15 SSIM (%)", fontsize=7.8, fontweight="bold")
    ax_b.set_title("LLIE Paradigm Landscape: Curve vs. GAN vs. Retinex vs. Hybrid", fontsize=8.2, fontweight="bold", pad=4)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.tick_params(labelsize=7.0)

    out_p = os.path.join(ROOT, "paper_figures/fig_related_taxonomy.png")
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


def make_dual_box_lol_more(results):
    """MacNet Fig. 5 style: Dual-ROI (red + yellow box) zoomed comparison on LOL 111.png & 79.png."""
    cols = [("input", "(a) Low-Light"), ("A", "(b) Config A"), ("B", "(c) Config B"),
            ("C", "(d) Config C"), ("D", "(e) HybridMIRNet"), ("gt", "(f) Normal-Light GT")]
    scenes = [
        ("111.png", (90, 120, 110, 85), (340, 210, 110, 85)),
        ("79.png", (110, 130, 110, 85), (350, 200, 110, 85)),
    ]

    fig, axes = plt.subplots(4, 6, figsize=(13.2, 6.8), dpi=200,
                             gridspec_kw={"height_ratios": [1.35, 0.72, 1.35, 0.72], "hspace": 0.12, "wspace": 0.06})

    for s_idx, (sname, (rx, ry, rw, rh), (yx, yy, yw, yh)) in enumerate(scenes):
        r_main = s_idx * 2
        r_zoom = r_main + 1
        d = results[sname]
        for j, (k, title) in enumerate(cols):
            img = d[k]
            ax = axes[r_main, j]
            ax.imshow(img)
            ax.add_patch(patches.Rectangle((rx, ry), rw, rh, lw=1.4, ec="#EF4444", fc="none"))
            ax.add_patch(patches.Rectangle((yx, yy), yw, yh, lw=1.4, ec="#FACC15", fc="none"))
            ax.set_xticks([]); ax.set_yticks([])
            if s_idx == 0:
                ax.set_title(title, fontsize=8.5, fontweight="bold",
                             color="#1E3A8A" if k == "D" else "#111827", pad=4)

            # Side-by-side red & yellow crops below
            ax_z = axes[r_zoom, j]
            c1 = img[ry:ry+rh, rx:rx+rw]
            c2 = img[yy:yy+yh, yx:yx+yw]
            sep = np.ones((rh, 6, 3), dtype=c1.dtype)
            combined = np.concatenate([c1, sep, c2], axis=1)
            ax_z.imshow(combined)
            ax_z.add_patch(patches.Rectangle((0, 0), rw-1, rh-1, lw=1.6, ec="#EF4444", fc="none"))
            ax_z.add_patch(patches.Rectangle((rw+6, 0), yw-1, yh-1, lw=1.6, ec="#FACC15", fc="none"))
            ax_z.set_xticks([]); ax_z.set_yticks([])

        axes[r_main, 0].set_ylabel(f"Scene {sname[:-4]}", fontsize=8.2, fontweight="bold")
        axes[r_zoom, 0].set_ylabel("Red / Yellow\nZoom", fontsize=7.8, fontweight="bold")

    out_p = os.path.join(ROOT, "paper_figures/fig_dual_box_lol_more.png")
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


def make_illum_decomp_grid(results):
    """MacNet Fig. 7 style: Illumination heatmap + error map + histogram on LOL 23.png."""
    cols = [("input", "(a) Low-Light"), ("A", "(b) Config A"), ("B", "(c) Config B"),
            ("C", "(d) Config C"), ("D", "(e) HybridMIRNet"), ("gt", "(f) Normal-Light GT")]
    d = results["23.png"]
    gt_lum = rgb_to_lum(d["gt"])

    fig, axes = plt.subplots(3, 6, figsize=(13.2, 5.2), dpi=200,
                             gridspec_kw={"height_ratios": [1.1, 1.1, 0.85], "hspace": 0.16, "wspace": 0.08})
    for j, (k, title) in enumerate(cols):
        lum = rgb_to_lum(d[k])
        ax0 = axes[0, j]
        im0 = ax0.imshow(lum, cmap="jet", vmin=0, vmax=1)
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(title, fontsize=8.5, fontweight="bold",
                      color="#1E3A8A" if k == "D" else "#111827", pad=4)

        err = np.abs(lum - gt_lum)
        ax1 = axes[1, j]
        im1 = ax1.imshow(err, cmap="jet", vmin=0, vmax=0.40)
        ax1.set_xticks([]); ax1.set_yticks([])

        ax2 = axes[2, j]
        ax2.hist((lum * 255.0).ravel(), bins=48, range=(0, 255), color="#2563EB", alpha=0.88)
        ax2.set_xlim(0, 255); ax2.set_yticks([])
        ax2.tick_params(axis="x", labelsize=6.5)
        ax2.grid(axis="x", alpha=0.25)

    axes[0, 0].set_ylabel("Illum. Map\n(Jet)", fontsize=8.2, fontweight="bold")
    axes[1, 0].set_ylabel("Illum. Diff\n|L - L_GT|", fontsize=8.2, fontweight="bold")
    axes[2, 0].set_ylabel("Lum. Hist.", fontsize=8.2, fontweight="bold")
    fig.colorbar(im0, ax=axes[0, :], fraction=0.014, pad=0.01, aspect=14)
    fig.colorbar(im1, ax=axes[1, :], fraction=0.014, pad=0.01, aspect=14)

    out_p = os.path.join(ROOT, "paper_figures/fig_illum_decomp_grid.png")
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


def make_realworld_zoomed():
    """Real-world LIME & DICM comparison: Raw vs Config A vs HybridMIRNet + Luminance Heatmap."""
    m_a = load_model("A", "experiments/config_A/checkpoints/best_model.pth")
    m_d = load_model("D", "experiments/config_D/checkpoints/best_model.pth")

    samples = [
        ("LIME 1.bmp", "data/benchmarks/LIME/1.bmp"),
        ("LIME 10.bmp", "data/benchmarks/LIME/10.bmp"),
        ("DICM 01.jpg", "data/benchmarks/DICM/01.jpg"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(13.2, 6.2), dpi=200,
                             gridspec_kw={"hspace": 0.14, "wspace": 0.06})
    headers = ["Raw Input", "Config A (Curve)", "HybridMIRNet (Ours)", "Ours Luminance (Jet)"]

    with torch.no_grad():
        for r, (label, relp) in enumerate(samples):
            fp = os.path.join(ROOT, relp)
            im = Image.open(fp).convert("RGB")
            # Resize slightly if huge for clean fast inference
            w, h = im.size
            if max(w, h) > 768:
                scale = 768.0 / max(w, h)
                im = im.resize((int(w * scale) // 4 * 4, int(h * scale) // 4 * 4), Image.BICUBIC)
            x = to_tensor(im).unsqueeze(0).to(device)
            oa = m_a(x).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
            od = m_d(x).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
            raw = x.squeeze(0).permute(1, 2, 0).cpu().numpy()
            lum = rgb_to_lum(od)

            for c, arr in enumerate([raw, oa, od, lum]):
                ax = axes[r, c]
                if c == 3:
                    ax.imshow(arr, cmap="jet", vmin=0, vmax=1)
                else:
                    ax.imshow(np.clip(arr, 0, 1))
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(headers[c], fontsize=8.8, fontweight="bold",
                                 color="#1E3A8A" if c == 2 else "#111827", pad=4)
            axes[r, 0].set_ylabel(label, fontsize=8.5, fontweight="bold")

    out_p = os.path.join(ROOT, "paper_figures/fig_realworld_zoomed.png")
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


if __name__ == "__main__":
    res = run_models_on(["22.png", "111.png", "79.png", "23.png"])
    make_related_taxonomy_fig(res["22.png"])
    make_dual_box_lol_more(res)
    make_illum_decomp_grid(res)
    make_realworld_zoomed()

