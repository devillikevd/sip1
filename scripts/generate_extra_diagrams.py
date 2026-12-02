"""Generate 4 additional MacNet-inspired publication-grade figures for HybridMIRNet."""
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


def run_models_on(img_names):
    m_a = load_model("A", "experiments/config_A/checkpoints/best_model.pth")
    m_b = load_model("B", "experiments/ablation_B_15ep/checkpoints/best_model.pth")
    m_c = load_model("C", "experiments/ablation_C_15ep/checkpoints/best_model.pth")
    m_d = load_model("D", "experiments/config_D/checkpoints/best_model.pth")

    def to_np(t):
        return t.squeeze(0).permute(1, 2, 0).cpu().numpy()

    results = {}
    with torch.no_grad():
        for name in img_names:
            lp = os.path.join(ROOT, "data/LOL/eval15/low", name)
            gp = os.path.join(ROOT, "data/LOL/eval15/high", name)
            x = to_tensor(Image.open(lp).convert("RGB")).unsqueeze(0).to(device)
            gt = to_tensor(Image.open(gp).convert("RGB")).unsqueeze(0).to(device)
            out_a = m_a(x).clamp(0, 1)
            out_b = m_b(x).clamp(0, 1)
            out_c = m_c(x).clamp(0, 1)
            d_dict = m_d(x, return_dict=True)
            results[name] = {
                "input": to_np(x),
                "gt": to_np(gt),
                "A": to_np(out_a),
                "B": to_np(out_b),
                "C": to_np(out_c),
                "D": to_np(d_dict["enhanced"].clamp(0, 1)),
                "L": d_dict["illumination_map"].clamp(0, 1).squeeze().cpu().numpy(),
            }
    return results


def rgb_to_lum(img):
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def highpass_detail(img):
    lum = rgb_to_lum(img)
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    return np.clip((gx + gy) * 3.5, 0.0, 1.0)


def make_dual_perspective_fig(data):
    """MacNet Fig. 1 style: Dual-perspective Illumination vs. Detail motivation."""
    fig, ax = plt.subplots(figsize=(13.2, 5.4), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def panel(x, y, w, h, title, fc="#F5F7FA", ec="#4A5568", ls="-"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                           facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle=ls)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h + 0.8, title, ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color="#1A202C")

    def place_img(x, y, w, h, arr, cmap=None, vmin=0, vmax=1, border="#CBD5E0", lw=1.0):
        iax = ax.inset_axes([x / 100.0, y / 44.0, w / 100.0, h / 44.0])
        if cmap:
            iax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        else:
            iax.imshow(np.clip(arr, 0, 1), aspect="auto")
        iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_edgecolor(border)
            sp.set_linewidth(lw)

    gt = data["gt"]
    out_a = data["A"]
    out_b = data["B"]
    out_d = data["D"]

    l_gt = rgb_to_lum(gt)
    l_smooth = rgb_to_lum(out_d)
    l_rough = rgb_to_lum(out_a)

    r_gt = highpass_detail(gt)
    r_fine = highpass_detail(out_d)
    r_coarse = highpass_detail(out_b)

    # Left: Ground Truth Decomposition
    panel(1.5, 2.0, 22.0, 38.0, "Ground Truth Reference", fc="#EFF6EE", ec="#2F855A")
    place_img(3.5, 16.5, 18.0, 10.5, gt, border="#2F855A", lw=1.2)
    ax.text(12.5, 28.0, "Normal-Light GT (Y)", ha="center", fontsize=8.0, fontweight="bold", color="#22543D")

    place_img(3.5, 29.5, 18.0, 9.0, l_gt, cmap="jet", border="#2B6CB0")
    ax.text(12.5, 39.2, "Target Illum. L", ha="center", fontsize=7.8, fontweight="bold", color="#1E40AF")

    place_img(3.5, 3.5, 18.0, 9.0, r_gt, cmap="inferno", border="#9B2C2C")
    ax.text(12.5, 13.3, "Target Detail R", ha="center", fontsize=7.8, fontweight="bold", color="#742A2A")

    # Middle Top: Illumination Smoothness Comparison
    panel(27.5, 22.8, 44.0, 18.2, "Illumination Consistency Analysis", fc="#F7FAFC", ec="#2B6CB0")
    place_img(29.5, 32.3, 16.0, 6.5, l_smooth, cmap="jet", border="#2B6CB0")
    ax.text(37.5, 39.2, "Smooth Illum. L_smooth (Ours)", ha="center", fontsize=7.3, fontweight="bold", color="#1E40AF")
    place_img(47.5, 32.3, 16.0, 6.5, np.abs(l_gt - l_smooth), cmap="jet", vmin=0, vmax=0.45, border="#2B6CB0")
    ax.text(55.5, 39.2, "|L_GT - L_smooth| (Low Err.)", ha="center", fontsize=7.3, fontweight="bold", color="#1E40AF")

    place_img(29.5, 23.4, 16.0, 6.5, l_rough, cmap="jet", border="#C53030")
    ax.text(37.5, 30.3, "Under-Lit Illum. L_rough (Cfg A)", ha="center", fontsize=7.3, fontweight="bold", color="#9B2C2C")
    place_img(47.5, 23.4, 16.0, 6.5, np.abs(l_gt - l_rough), cmap="jet", vmin=0, vmax=0.45, border="#C53030")
    ax.text(55.5, 30.3, "|L_GT - L_rough| (High Err.)", ha="center", fontsize=7.3, fontweight="bold", color="#9B2C2C")

    # Colorbar for middle panel
    cax = ax.inset_axes([0.655, 23.6 / 44.0, 0.015, 14.8 / 44.0])
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 0.45))
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=6.5)

    # Middle Bottom: Detail Recovery Comparison
    panel(27.5, 1.2, 44.0, 18.2, "Texture & Detail Recovery Analysis", fc="#FFFDF7", ec="#B7791F")
    place_img(29.5, 10.7, 16.0, 6.5, r_fine, cmap="inferno", border="#2F855A")
    ax.text(37.5, 17.6, "Fine Detail R_fine (Ours)", ha="center", fontsize=7.3, fontweight="bold", color="#22543D")
    place_img(47.5, 10.7, 16.0, 6.5, np.abs(r_gt - r_fine), cmap="jet", vmin=0, vmax=0.45, border="#2F855A")
    ax.text(55.5, 17.6, "|R_GT - R_fine| (Clean)", ha="center", fontsize=7.3, fontweight="bold", color="#22543D")

    place_img(29.5, 1.8, 16.0, 6.5, r_coarse, cmap="inferno", border="#C53030")
    ax.text(37.5, 8.7, "Noisy Detail R_coarse (Cfg B)", ha="center", fontsize=7.3, fontweight="bold", color="#9B2C2C")
    place_img(47.5, 1.8, 16.0, 6.5, np.abs(r_gt - r_coarse), cmap="jet", vmin=0, vmax=0.45, border="#C53030")
    ax.text(55.5, 8.7, "|R_GT - R_coarse| (Artifacts)", ha="center", fontsize=7.3, fontweight="bold", color="#9B2C2C")

    cax2 = ax.inset_axes([0.655, 2.0 / 44.0, 0.015, 14.8 / 44.0])
    cb2 = fig.colorbar(sm, cax=cax2)
    cb2.ax.tick_params(labelsize=6.5)

    # Right: Resulting Perceptions
    panel(75.5, 2.0, 23.0, 38.0, "Perceptual Outcome", fc="#F7FAFC", ec="#4A5568")
    place_img(77.5, 28.0, 19.0, 9.5, out_a, border="#C53030", lw=1.2)
    ax.text(87.0, 38.2, "L_rough + R_coarse: Under-Lit", ha="center", fontsize=7.5, fontweight="bold", color="#9B2C2C")

    place_img(77.5, 15.2, 19.0, 9.8, out_d, border="#D69E2E", lw=2.3)
    ax.text(87.0, 25.7, "L_smooth + R_fine: HybridMIRNet", ha="center", fontsize=7.8, fontweight="bold", color="#1E40AF")

    place_img(77.5, 3.0, 19.0, 9.5, out_b, border="#C53030", lw=1.2)
    ax.text(87.0, 13.2, "No Curve + No AFF: Color Drift", ha="center", fontsize=7.5, fontweight="bold", color="#9B2C2C")

    # Connecting arrows
    for y_arr in [33.0, 26.0, 14.5, 6.5]:
        ax.annotate("", xy=(27.2, y_arr), xytext=(23.8, y_arr),
                    arrowprops=dict(arrowstyle="<->", color="#4A5568", lw=1.3))
    for y_arr, col in [(33.0, "#C53030"), (20.0, "#D69E2E"), (7.8, "#C53030")]:
        ax.annotate("", xy=(75.2, y_arr), xytext=(71.8, y_arr),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.0))

    out_p = os.path.join(ROOT, "paper_figures/fig_dual_perspective.png")
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


def make_submodules_detail_fig():
    """MacNet Fig. 3 & Fig. 4 style: Detailed internal tensor-flow of HybridMIRNet modules."""
    fig, ax = plt.subplots(figsize=(13.2, 6.2), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def group(x, y, w, h, title, fc="#F8FAFC", ec="#475569"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                           facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle="--")
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top",
                fontsize=8.6, fontweight="bold", color="#0F172A")

    def node(x, y, w, h, label, fc="#FFFFFF", ec="#334155", fs=7.0, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.45",
                           facecolor=fc, edgecolor=ec, linewidth=1.0)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color="#0F172A")

    def arr(x1, y1, x2, y2, col="#334155"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.15, shrinkA=0, shrinkB=0))

    # (a) Illumination Curve Estimator (DCE)
    group(1.5, 25.0, 47.0, 21.5, "(a) Deep Illumination Curve Estimator (DCE, 8 Iterations)", fc="#EEF6FF", ec="#2563EB")
    node(3.0, 33.5, 6.0, 4.5, "Input I\n3xHxW", fc="#DBEAFE", ec="#1D4ED8", bold=True)
    node(11.0, 33.5, 7.5, 4.5, "Conv 3x3\nReLU (32)", fc="#FFFFFF", ec="#2563EB")
    node(20.5, 33.5, 8.0, 4.5, "Sym. U-Conv\n+ Skip (x6)", fc="#E0E7FF", ec="#4338CA")
    node(30.5, 33.5, 7.5, 4.5, "Tanh Head\nA_1..8(x)", fc="#FEF3C7", ec="#D97706", bold=True)
    node(40.0, 33.5, 7.0, 4.5, "8-Iter Curve\nI + A*I(1-I)", fc="#DCFCE7", ec="#15803D", bold=True)
    arr(9.0, 35.75, 11.0, 35.75); arr(18.5, 35.75, 20.5, 35.75)
    arr(28.5, 35.75, 30.5, 35.75); arr(38.0, 35.75, 40.0, 35.75)
    node(15.0, 26.8, 17.5, 4.0, "Mean Curve Map L(x) -> 1xHxW", fc="#FEF9C3", ec="#CA8A04", fs=7.0)
    arr(34.2, 33.5, 26.0, 30.8)
    node(34.5, 26.8, 12.5, 4.0, "Illum. Out I_illum\n+ Feat F_illum (64)", fc="#DCFCE7", ec="#15803D", fs=6.8, bold=True)
    arr(43.5, 33.5, 40.7, 30.8)

    # (b) MIRNet Dual-Attention & Multi-Scale Residual Block
    group(51.0, 25.0, 47.5, 21.5, "(b) MIRNet Multi-Scale Residual Block (MSRB + SKFF)", fc="#F5F3FF", ec="#7C3AED")
    node(52.5, 33.5, 6.8, 4.5, "I_illum\n3xHxW", fc="#DCFCE7", ec="#15803D", bold=True)
    node(61.2, 37.5, 9.0, 3.8, "Scale 1: HxW\n(DAU + Conv)", fc="#EDE9FE", ec="#6D28D9", fs=6.8)
    node(61.2, 32.5, 9.0, 3.8, "Scale 2: H/2\n(DAU + Conv)", fc="#EDE9FE", ec="#6D28D9", fs=6.8)
    node(61.2, 27.5, 9.0, 3.8, "Scale 3: H/4\n(DAU + Conv)", fc="#EDE9FE", ec="#6D28D9", fs=6.8)
    arr(59.3, 36.2, 61.2, 39.4); arr(59.3, 35.7, 61.2, 34.4); arr(59.3, 35.2, 61.2, 29.4)
    node(72.5, 32.2, 9.5, 5.2, "SKFF\n(GAP -> Softmax\nScale Select)", fc="#FCE7F3", ec="#BE185D", fs=6.8, bold=True)
    arr(70.2, 39.4, 72.5, 35.8); arr(70.2, 34.4, 72.5, 34.8); arr(70.2, 29.4, 72.5, 33.5)
    node(84.0, 32.5, 13.0, 4.8, "MRB x2 Stack\n-> F_mirnet (64ch)", fc="#DDD6FE", ec="#5B21B6", fs=7.0, bold=True)
    arr(82.0, 34.8, 84.0, 34.8)

    # (c) Adaptive Feature Fusion (AFF)
    group(1.5, 1.5, 53.0, 21.5, "(c) Spatio-Channel Adaptive Feature Fusion (AFF)", fc="#FFF7ED", ec="#EA580C")
    node(3.0, 14.8, 9.0, 3.8, "F_illum (64)", fc="#DCFCE7", ec="#15803D", bold=True)
    node(3.0, 9.5, 9.0, 3.8, "F_mirnet (64)", fc="#DDD6FE", ec="#5B21B6", bold=True)
    node(3.0, 4.2, 9.0, 3.8, "L(x) (1ch)", fc="#FEF9C3", ec="#CA8A04", bold=True)

    node(15.0, 13.0, 11.5, 5.2, "Channel Gate\nGAP(F) -> MLP\n-> Softmax w_c", fc="#FFEDD5", ec="#C2410C", fs=6.8, bold=True)
    node(15.0, 4.5, 11.5, 5.2, "Spatial Gate\n[F_i, F_m, L] -> 3x3\n-> Softmax w_s", fc="#FFEDD5", ec="#C2410C", fs=6.8, bold=True)
    arr(12.0, 16.5, 15.0, 16.0); arr(12.0, 11.5, 15.0, 15.0)
    arr(12.0, 11.0, 15.0, 7.8); arr(12.0, 6.0, 15.0, 6.5)

    node(29.5, 8.8, 10.5, 5.8, "Weighted Sum\nw1*F_i + w2*F_m\n+ w3*F_res", fc="#FEF3C7", ec="#B45309", fs=6.8, bold=True)
    arr(26.5, 15.5, 29.5, 12.6); arr(26.5, 7.2, 29.5, 10.8)
    node(42.5, 8.8, 10.5, 5.8, "Refinement Head\nConv3x3 + PReLU\n-> Restored I_hat", fc="#DCFCE7", ec="#15803D", fs=6.8, bold=True)
    arr(40.0, 11.7, 42.5, 11.7)

    # (d) 3-Stage Progressive Training Schedule
    group(56.5, 1.5, 42.0, 21.5, "(d) 3-Stage Progressive Training & Loss Schedule", fc="#F0FDF4", ec="#16A34A")
    node(58.5, 14.5, 38.0, 4.2, "Stage 1 (Ep 1-100): 128x128, L_rec + L_ssim + L_exp + L_gw", fc="#FFFFFF", ec="#16A34A", fs=7.0)
    node(58.5, 8.8, 38.0, 4.2, "Stage 2 (Ep 101-115): 192x192, + VGG16 L_percep + Smooth 0.50", fc="#DCFCE7", ec="#15803D", fs=7.0)
    node(58.5, 3.1, 38.0, 4.2, "Stage 3 (Ep 116-130): 192x192, w_gw = 0.0 (Remove Gray Bias)", fc="#BBF7D0", ec="#166534", fs=7.0, bold=True)
    arr(77.5, 14.5, 77.5, 13.0, "#15803D"); arr(77.5, 8.8, 77.5, 7.3, "#15803D")

    out_p = os.path.join(ROOT, "paper_figures/fig_submodules_detail.png")
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


def make_ablation_histograms_fig(results):
    """MacNet Fig. 8 style: 2 LOL scenes + red zoom box + 0-255 luminance histograms with peak bins."""
    cols = [("input", "(a) Low-Light"), ("A", "(b) Config A"), ("B", "(c) Config B"),
            ("C", "(d) Config C"), ("D", "(e) HybridMIRNet"), ("gt", "(f) Normal-Light GT")]
    scenes = [("55.png", (120, 180, 220, 130)), ("748.png", (140, 200, 220, 130))]

    fig, axes = plt.subplots(4, 6, figsize=(13.2, 7.0), dpi=200,
                             gridspec_kw={"height_ratios": [1.25, 0.85, 1.25, 0.85], "hspace": 0.24, "wspace": 0.08})

    for s_idx, (sname, (rx, ry, rw, rh)) in enumerate(scenes):
        r_img = s_idx * 2
        r_hist = r_img + 1
        d = results[sname]
        for j, (key, title) in enumerate(cols):
            img = d[key]
            ax_i = axes[r_img, j]
            ax_i.imshow(img)
            ax_i.add_patch(patches.Rectangle((rx, ry), rw, rh, linewidth=1.4, edgecolor="#EF4444", facecolor="none"))
            # Inset zoom in bottom-right
            ins = ax_i.inset_axes([0.55, 0.03, 0.43, 0.43])
            ins.imshow(img[ry:ry+rh, rx:rx+rw])
            ins.set_xticks([]); ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_edgecolor("#EF4444"); sp.set_linewidth(1.2)
            ax_i.set_xticks([]); ax_i.set_yticks([])
            if s_idx == 0:
                ax_i.set_title(title, fontsize=8.5, fontweight="bold",
                               color="#1E3A8A" if key == "D" else "#111827", pad=4)

            lum = rgb_to_lum(img) * 255.0
            ax_h = axes[r_hist, j]
            counts, edges, _ = ax_h.hist(lum.ravel(), bins=48, range=(0, 255), color="#2563EB", alpha=0.88)
            pk_idx = int(np.argmax(counts))
            pk_x = 0.5 * (edges[pk_idx] + edges[pk_idx + 1])
            pk_y = counts[pk_idx]
            ax_h.annotate(f"{int(pk_x)}", xy=(pk_x, pk_y),
                          xytext=(min(210, pk_x + 28) if pk_x < 170 else pk_x - 45, pk_y * 0.82),
                          fontsize=6.8, fontweight="bold", color="#1E3A8A",
                          arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=0.9))
            ax_h.set_xlim(0, 255)
            ax_h.set_yticks([])
            ax_h.tick_params(axis="x", labelsize=6.5)
            ax_h.grid(axis="x", alpha=0.25)

        axes[r_img, 0].set_ylabel(f"Scene {sname[:-4]}\n+ Zoom", fontsize=8.2, fontweight="bold")
        axes[r_hist, 0].set_ylabel("Lum. Hist.", fontsize=8.2, fontweight="bold")

    out_p = os.path.join(ROOT, "paper_figures/fig_ablation_histograms.png")
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


def make_polar_metrics_fig():
    """MacNet Fig. 9 style: (a) Ablation PSNR bar chart + (b) Concentric Polar Ring Chart of SSIM (%)."""
    fig = plt.figure(figsize=(12.6, 4.6), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22)

    # (a) Controlled 15-ep Ablation + Full Stage-3 PSNR Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    names = ["Raw\nInput", "Config A\n(Curve)", "Config B\n(MIRNet)", "Config C\n(Seq.)", "Config D\n(15-ep)", "HybridMIRNet\n(130-ep)"]
    psnrs = [6.80, 14.95, 19.24, 18.62, 19.23, 22.02]
    colors = ["#94A3B8", "#B45309", "#64748B", "#0284C7", "#2563EB", "#E11D48"]
    bars = ax1.bar(names, psnrs, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    for b, v in zip(bars, psnrs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#0F172A")
    ax1.set_ylim(0, 25.5)
    ax1.set_ylabel("PSNR (dB) ↑", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Progressive Ablation & Full PSNR (dB)", fontsize=9.5, fontweight="bold", pad=8)
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # (b) Concentric Polar Ring Chart of LOL eval15 SSIM (%)
    ax2 = fig.add_subplot(gs[0, 1], projection="polar")
    methods = [
        ("Zero-DCE [2]", 0.5590, "#A78BFA"),
        ("RetinexNet [3]", 0.5600, "#9CA3AF"),
        ("EnlightenGAN [8]", 0.6510, "#78716C"),
        ("KinD [7]", 0.7750, "#4ADE80"),
        ("Restormer [9]", 0.8160, "#FBBF24"),
        ("MIRNet [1]", 0.8300, "#3B82F6"),
        ("URetinex-Net [14]", 0.8350, "#0EA5E9"),
        ("HybridMIRNet (Ours)", 0.8414, "#EF4444"),
    ]
    n_m = len(methods)
    radii = np.linspace(1.3, 4.6, n_m)
    width_r = (4.6 - 1.3) / n_m * 0.78
    for (label, ssim, col), r in zip(methods, radii):
        theta = ssim * 2.0 * np.pi
        ax2.barh(r, theta, height=width_r, left=0.0, color=col, edgecolor="white", linewidth=0.8, alpha=0.92)
        ax2.text(theta + 0.08, r, f"{ssim*100:.1f}%", va="center", ha="left", fontsize=6.6, fontweight="bold", color="#0F172A")

    ax2.set_theta_zero_location("E")
    ax2.set_theta_direction(1)
    ax2.set_xticks(np.linspace(0, 2 * np.pi, 8, endpoint=False))
    ax2.set_xticklabels([f"{int(v)}%" for v in np.linspace(0, 100, 8, endpoint=False)], fontsize=7.2)
    ax2.set_yticks([])
    ax2.set_ylim(0, 5.2)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.set_title("(b) LOL eval15 SSIM (%) Concentric Comparison", fontsize=9.5, fontweight="bold", pad=12)

    handles = [patches.Patch(color=c, label=m) for m, _, c in reversed(methods)]
    ax2.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.04, 1.03), fontsize=6.8, frameon=True)

    out_p = os.path.join(ROOT, "paper_figures/fig_polar_metrics.png")
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_p)


if __name__ == "__main__":
    res = run_models_on(["146.png", "55.png", "748.png"])
    make_dual_perspective_fig(res["146.png"])
    make_submodules_detail_fig()
    make_ablation_histograms_fig(res)
    make_polar_metrics_fig()

