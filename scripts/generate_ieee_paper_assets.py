"""Generate all publication-grade equations, diagrams, and charts for HybridMIRNet IEEE Paper (v2).

All numbers are pulled directly from verified logs/CSVs/JSONs in experiments/ and
experiments/eval_results/verified_paper_stats.json.
Outputs saved to paper_figures/ieee_v2/ and paper_figures/equations/.
"""
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from models.hybrid_mirnet import build_ablation_model

OUT_DIR = os.path.join(ROOT, "paper_figures", "ieee_v2")
EQ_DIR = os.path.join(ROOT, "paper_figures", "equations")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(EQ_DIR, exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "cm"

STATS_PATH = os.path.join(ROOT, "experiments", "eval_results", "verified_paper_stats.json")


def render_equations():
    """Render crisp Computer-Modern math expressions (numbers placed flush-right in PDF table)."""
    equations = [
        ("eq_01", r"$h = \mathrm{PReLU}(\mathrm{PW}_1(\mathrm{DW}_{3\times 3, d}(z))), \quad z_{\mathrm{out}} = z + \mathrm{SE}(\mathrm{PW}_2(h))$"),
        ("eq_02", r"$L = \mathrm{clamp}(\sigma(\mathrm{Conv}_{\mathrm{illum}}(F_{\mathrm{shared}})),\, 10^{-4},\, 1), \quad A_k = \tanh(\mathrm{Conv}_{\mathrm{curve}}([F_{\mathrm{shared}}, I, L])_k)$"),
        ("eq_03", r"$X_k = X_{k-1} + A_k \odot X_{k-1} \odot (1 - X_{k-1}), \quad k = 1, \dots, 8, \quad X_0 = I$"),
        ("eq_04", r"$\frac{\partial X_k}{\partial X_{k-1}} = 1 + A_k(1 - 2X_{k-1}) \in [0, 2], \quad \frac{\partial X_k}{\partial A_k} = X_{k-1}(1 - X_{k-1}) \in [0, \frac{1}{4}]$"),
        ("eq_05", r"$B_{\mathrm{corr}} = \mathrm{clamp}(1 + \gamma(1 - L)\tanh(bc_0),\, 0.5,\, 2.0), \quad \delta_{\mathrm{lift}} = 0.10\,\sigma(bc_1)(1 - L)$" + "\n" + r"$X_{\mathrm{bright}} = \mathrm{clamp}(X_8 \odot B_{\mathrm{corr}} + \delta_{\mathrm{lift}},\, 0,\, 1)$"),
        ("eq_06", r"$I_{\mathrm{cp}} = \mathrm{clamp}\!\left(I \odot \frac{Y(X_{\mathrm{bright}}) + \epsilon}{Y(I) + \epsilon},\, 0,\, 1\right), \quad w_{\mathrm{cp}} = 0.5\,\sigma(bc_2)$" + "\n" + r"$I_{\mathrm{illum}} = \mathrm{clamp}((1 - w_{\mathrm{cp}})X_{\mathrm{bright}} + w_{\mathrm{cp}}I_{\mathrm{cp}},\, 0,\, 1)$"),
        ("eq_07", r"$\mathrm{DAU}(x) = x + \mathrm{Conv}_{1\times 1}([\mathrm{SA}(\mathcal{B}(x)),\, \mathrm{CA}(\mathcal{B}(x))]), \quad I_{\mathrm{mir}} = I_{\mathrm{illum}} + \mathrm{Conv}_{\mathrm{out}}(F_{\mathrm{mir}})$"),
        ("eq_08", r"$W_s = \mathrm{Softmax}_b(\mathcal{G}_s([F_{\mathrm{orig}}, F_{\mathrm{mir}}, F_{\mathrm{illum}}])), \quad W_c = \mathrm{Softmax}_b(\mathcal{M}_c(\mathrm{GAP}(U)))$"),
        ("eq_09", r"$F_{\mathrm{base}} = \sum_{b=0}^{2} W_{s,b} \odot (3\,W_{c,b} \odot F_b), \quad \hat{I} = \mathrm{clamp}(I_{\mathrm{mir}} + \mathcal{R}_4(F_{\mathrm{base}} + \mathcal{R}_3(F_{\mathrm{base}})),\, 0,\, 1)$"),
        ("eq_10", r"$\mathcal{L}_{\mathrm{total}} = w_{\mathrm{L1}}\mathcal{L}_{\mathrm{L1}} + w_{\mathrm{SSIM}}(1 - \mathrm{SSIM}) + w_{\mathrm{color}}\mathcal{L}_{\mathrm{color}} + w_{\mathrm{smooth}}\mathcal{L}_{\mathrm{smooth}} + w_{\mathrm{perc}}\mathcal{L}_{\mathrm{VGG}}$"),
        ("eq_11", r"$\mathcal{L}_{\mathrm{color}} = \mathbb{E}\!\left[\sqrt{(\mu_R-\mu_G)^2 + (\mu_R-\mu_B)^2 + (\mu_G-\mu_B)^2 + 10^{-8}}\right] + \mathbb{E}[1 - \cos(\hat{I}+\epsilon, Y+\epsilon)]$"),
        ("eq_12", r"$\mathcal{L}_{\mathrm{smooth}} = \mathbb{E}\!\left[|\nabla_x L|e^{-10|\nabla_x Y(I)|} + |\nabla_y L|e^{-10|\nabla_y Y(I)|}\right] + \frac{1}{2}(\mathbb{E}[(\nabla_x A)^2] + \mathbb{E}[(\nabla_y A)^2])$"),
        ("eq_13", r"$\mathcal{L}_{\mathrm{VGG}} = \frac{1}{3} \sum_{\ell \in \{3, 8, 15\}} \|\phi_{\ell}(\hat{I}) - \phi_{\ell}(Y)\|_1, \quad \hat{I}_{\mathrm{TTA}} = \frac{1}{4}\sum_{T \in \{\mathrm{id}, H, V, HV\}} T^{-1}(f_{\mathrm{Hybrid}}(T(I)))$"),
    ]
    for name, tex in equations:
        fig = plt.figure(figsize=(3.2, 0.36), dpi=360, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], facecolor="white")
        ax.axis("off")
        ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=8.8, color="#0B0F19")
        out_p = os.path.join(EQ_DIR, f"{name}.png")
        fig.savefig(out_p, dpi=360, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    print(f"  ✓ Rendered {len(equations)} crisp opaque LaTeX-style equations to {EQ_DIR}")


def load_rgb_np(path: str) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype=np.float32) / 255.0


def run_models(force_cpu: bool = False, scenes: list[str] | None = None):
    """Run inference sequentially (1 model at a time on GPU) using CLEAN val35-selected 130ep B & D."""
    device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    if scenes is None:
        scenes = ["22.png", "23.png", "146.png", "55.png", "748.png", "111.png", "79.png"]

    cache = {}
    for fn in scenes:
        lp = os.path.join(ROOT, "data/LOL/eval15/low", fn)
        gp = os.path.join(ROOT, "data/LOL/eval15/high", fn)
        cache[fn] = {
            "input": load_rgb_np(lp),
            "gt": load_rgb_np(gp),
        }

    specs = [
        ("A", "A", "experiments/config_A/checkpoints/best_model.pth"),
        ("B", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth"),
        ("C", "C", "experiments/ablation_C_15ep/checkpoints/best_model.pth"),
        ("D", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth"),
    ]
    m_d_keep = None
    m_a_keep = None
    for key, cfg, ck_rel in specs:
        m = build_ablation_model(cfg).to(device).eval()
        ck = torch.load(os.path.join(ROOT, ck_rel), map_location=device, weights_only=False)
        m.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
        with torch.no_grad():
            for fn in scenes:
                x = torch.from_numpy(cache[fn]["input"].transpose(2, 0, 1)).unsqueeze(0).to(device)
                if key == "D":
                    dd = m(x, return_dict=True)
                    cache[fn]["D"] = dd["enhanced"].clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
                    cache[fn]["I_illum"] = dd["illum_enhanced"].clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
                    cache[fn]["I_mir"] = dd["mirnet_output"].clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
                    cache[fn]["L"] = dd["illumination_map"].clamp(0, 1).squeeze().cpu().numpy()
                    cache[fn]["Ws"] = dd["fusion_weights"]["spatial_weights"].squeeze(0).cpu().numpy()
                else:
                    cache[fn][key] = m(x).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
        if key == "D":
            m_d_keep = m
        elif key == "A":
            m_a_keep = m
        else:
            del m
            if torch.cuda.is_available() and not force_cpu:
                torch.cuda.empty_cache()

    return cache, m_a_keep, m_d_keep, device


def fig01_motivation_fixed(cache):
    """Fix overlapping labels & single-pass SSIM (84.0%) in motivation/taxonomy figure."""
    fig = plt.figure(figsize=(6.9, 4.7), dpi=260)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.08, 1.15], hspace=0.42, wspace=0.09)

    d22 = cache["22.png"]
    ry, rx, rh, rw = 120, 180, 140, 180
    from skimage.metrics import peak_signal_noise_ratio as _psnr, structural_similarity as _ssim
    p_raw = _psnr(d22["gt"], d22["input"], data_range=1.0)
    s_raw = _ssim(d22["gt"], d22["input"], data_range=1.0, channel_axis=2)
    p_d = _psnr(d22["gt"], d22["D"], data_range=1.0)
    s_d = _ssim(d22["gt"], d22["D"], data_range=1.0, channel_axis=2)
    panels = [
        ("input", f"Raw Input\n({p_raw:.2f} dB / {s_raw:.3f})", "#475569"),
        ("A", "Config A: Curve\n(Shadow Grain)", "#D97706"),
        ("C", "Config C: No AFF\n(Edge Washout)", "#0284C7"),
        ("D", f"HybridMIRNet\n({p_d:.2f} dB / {s_d:.3f})", "#15803D"),
    ]
    for j, (k, title, col) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(np.clip(d22[k][ry:ry+rh, rx:rx+rw], 0, 1))
        ax.set_title(title, fontsize=7.6, fontweight="bold", color=col, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(1.6)

    ax_b = fig.add_subplot(gs[1, :])
    pts = [
        ("Zero-DCE (Curve)", 0.079, 0.559, "#8B5CF6", (8, -2)),
        ("RetinexNet", 0.84, 0.560, "#64748B", (8, 3)),
        ("EnlightenGAN", 8.64, 0.651, "#78716C", (-10, -14)),
        ("KinD", 8.02, 0.775, "#10B981", (-36, -6)),
        ("URetinex-Net", 0.40, 0.835, "#0EA5E9", (9, -4)),
        ("Restormer", 26.13, 0.816, "#F59E0B", (-28, -24)),
        ("MIRNet (Paper)", 31.79, 0.830, "#2563EB", (10, -6)),
        ("Clean HybridMIRNet", 32.55, 0.8341, "#E11D48", (-45, 13)),
    ]
    for name, pm, ss, c, ofs in pts:
        sz = 125 if "Hybrid" in name else 58
        mk = "*" if "Hybrid" in name else "o"
        ax_b.scatter(pm, ss * 100, s=sz, c=c, marker=mk, edgecolors="#0F172A", linewidths=0.75, zorder=4)
        ax_b.annotate(
            name, (pm, ss * 100), xytext=ofs, textcoords="offset points",
            fontsize=6.8, fontweight="bold" if "Hybrid" in name else "normal",
            color="#9F1239" if "Hybrid" in name else "#1E293B",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75) if "Hybrid" in name else None,
        )
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.04, 160)
    ax_b.set_ylim(50, 91)
    ax_b.set_xlabel("Model Parameters (Millions, Log Scale)", fontsize=8.0, fontweight="bold")
    ax_b.set_ylabel("LOL eval15 SSIM (%)", fontsize=8.0, fontweight="bold")
    ax_b.set_title("LLIE Paradigm Landscape: Curve vs. GAN vs. Retinex vs. Hybrid", fontsize=8.4, fontweight="bold", pad=6)
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.tick_params(labelsize=7.2)

    out_p = os.path.join(OUT_DIR, "fig01_motivation_fixed.png")
    fig.savefig(out_p, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig01_motivation_fixed.png")


def _draw_3d_block(ax, x, y, w, h, d=0.48, fc="#DBEAFE", top="#EFF6FF", side="#93C5FD",
                   ec="#1E293B", label="", fs=6.4, bold=False, lw=0.85, tc="#0F172A"):
    """Draw a MacNet-style 2.5D extruded cuboid tensor/module block."""
    front = patches.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=3)
    top_poly = patches.Polygon(
        [[x, y + h], [x + d, y + h + d * 0.75], [x + w + d, y + h + d * 0.75], [x + w, y + h]],
        closed=True, fc=top, ec=ec, lw=lw * 0.9, zorder=3,
    )
    side_poly = patches.Polygon(
        [[x + w, y], [x + w + d, y + d * 0.75], [x + w + d, y + h + d * 0.75], [x + w, y + h]],
        closed=True, fc=side, ec=ec, lw=lw * 0.9, zorder=3,
    )
    for p in (front, top_poly, side_poly):
        ax.add_patch(p)
    if label:
        ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc, family="serif", zorder=4)


def _draw_op(ax, cx, cy, sym, r=0.82, fc="#FFFFFF", ec="#0F172A", fs=7.5, lw=0.95):
    """Draw circular IEEE tensor operator glyph (C, +, mul)."""
    ax.add_patch(patches.Circle((cx, cy), radius=r, fc=fc, ec=ec, lw=lw, zorder=5))
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, fontweight="bold",
            color=ec, family="serif", zorder=6)


def _draw_pill(ax, x, y, w, h, txt, fc="#FFFFFF", ec="#334155", fs=6.2, bold=False, lw=0.85):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.35",
                                fc=fc, ec=ec, lw=lw, zorder=4))
    ax.text(x + w / 2.0, y + h / 2.0, txt, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#0F172A", family="serif", zorder=5)


def _draw_feature_grid(ax, x, y, w=2.2, h=2.2, nx=4, ny=4, stack=1, dx=0.32, dy=0.26,
                       palette=("#BBF7D0", "#FEF08A", "#BFDBFE", "#FDE68A"), ec="#1E293B"):
    """Draw MacNet-style multi-slice colored spatial channel grids."""
    cw, ch = w / nx, h / ny
    for s in range(stack - 1, -1, -1):
        ox, oy = x + s * dx, y + s * dy
        col_base = palette[s % len(palette)]
        for ix in range(nx):
            for iy in range(ny):
                shade = col_base if (ix + iy + s) % 2 == 0 else "#FFFFFF"
                if (ix * 3 + iy + s) % 5 == 0:
                    shade = palette[(s + 1) % len(palette)]
                ax.add_patch(patches.Rectangle((ox + ix * cw, oy + iy * ch), cw, ch,
                                               fc=shade, ec=ec, lw=0.45, zorder=3 + (stack - s) * 0.1))


def _draw_vert_pill(ax, x, y, w, h, txt, fc="#F1F5F9", ec="#1E293B", fs=6.2, bold=True, rot=90, tc="#0F172A"):
    """MacNet-style slim vertical rotated op pill (1x1, 3x3, Softmax, Down, Skip)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.30",
                                fc=fc, ec=ec, lw=0.95, zorder=4))
    ax.text(x + w / 2.0, y + h / 2.0, txt, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, family="serif", rotation=rot, zorder=5)


def _draw_stacked_cards(ax, x, y, w, h, n=3, dx=0.34, dy=0.28, fc="#E0E7FF", side="#A5B4FC", ec="#312E81",
                        label="", fs=6.2, tc="#0F172A"):
    """MacNet-style multi-layered 3D stacked card deck (e.g., G-Fusion / AFF)."""
    for i in range(n - 1, -1, -1):
        ox, oy = x + i * dx, y + i * dy
        _draw_3d_block(ax, ox, oy, w, h, d=0.22, fc=fc, top="#F8FAFC", side=side, ec=ec,
                       label=label if i == 0 else "", fs=fs, bold=(i == 0), lw=0.80, tc=tc)


def _draw_slanted_plane(ax, x, y, w, h, skew_x=0.7, skew_y=0.55, nx=3, ny=3, fc="#F8FAFC",
                        dot_col="#0F172A", highlight_all=True, ec="#334155"):
    """MacNet-style 3D foreshortened parallelogram grid with dilated spherical kernel taps."""
    p0 = np.array([x, y])
    v = np.array([0.0, h])
    dv = (1.0 / ny) * v
    dx_v = np.array([w / nx, skew_y / nx])
    for i in range(nx):
        for j in range(ny):
            cell_base = p0 + (i / nx) * np.array([w, skew_y]) + (j / ny) * v
            poly = np.array([cell_base, cell_base + dx_v, cell_base + dx_v + dv, cell_base + dv])
            c_shade = fc if (i + j) % 2 == 0 else "#E2E8F0"
            ax.add_patch(patches.Polygon(poly, closed=True, fc=c_shade, ec=ec, lw=0.55, zorder=3))
            if highlight_all or (i == 1 and j == 1) or (i % 2 == 0 and j % 2 == 0):
                center = cell_base + 0.5 * dx_v + 0.5 * dv
                ax.add_patch(patches.Circle(center, radius=min(w, h) * 0.065, fc=dot_col, ec="#FFFFFF", lw=0.3, zorder=5))


def _render_surface_patch(Z_2d: np.ndarray) -> np.ndarray:
    """Render genuine live 2D residual/illumination tensor as a crisp 3D MacNet-style rainbow surface PNG array."""
    fig = plt.figure(figsize=(2.4, 1.9), dpi=180, facecolor="white")
    ax3 = fig.add_subplot(111, projection="3d", facecolor="white")
    # Downsample smoothly to 28x28 grid
    step_y = max(1, Z_2d.shape[0] // 28)
    step_x = max(1, Z_2d.shape[1] // 28)
    Zs = Z_2d[::step_y, ::step_x]
    Y_g, X_g = np.meshgrid(np.arange(Zs.shape[0]), np.arange(Zs.shape[1]), indexing="ij")
    ax3.plot_surface(X_g, Y_g, Zs, cmap="turbo", edgecolor="#1E293B", linewidth=0.12, antialiased=True)
    ax3.view_init(elev=30, azim=-50)
    ax3.tick_params(labelsize=5, pad=0)
    ax3.set_xticks([]); ax3.set_yticks([])
    for pane in (ax3.xaxis.pane, ax3.yaxis.pane, ax3.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#CBD5E1")
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def _render_curve_mini_rgba() -> np.ndarray:
    """Render genuine compact multi-curve tone response icon matching MacNet Distribution Curves inset."""
    fig = plt.figure(figsize=(1.8, 1.35), dpi=180, facecolor="#F8FAFC")
    axm = fig.add_axes([0.14, 0.16, 0.80, 0.72], facecolor="#FFFFFF")
    x = np.linspace(0, 1, 80)
    for a, c in [(0.4, "#3B82F6"), (0.7, "#10B981"), (0.95, "#EF4444"), (-0.3, "#F59E0B")]:
        y = x.copy()
        for _ in range(8):
            y = y + a * y * (1.0 - y)
        axm.plot(x, y, lw=1.35, color=c)
    axm.plot(x, x, lw=0.8, ls="--", color="#64748B")
    axm.set_title("Curve Family", fontsize=6.5, fontweight="bold", pad=2, color="#0F172A")
    axm.set_xticks([]); axm.set_yticks([])
    for sp in axm.spines.values(): sp.set_linewidth(0.6)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def fig02_arch_master(cache):
    """True MacNet-TMM visual-first master diagram of HybridMIRNet: strictly 100% faithful to PyTorch modules with embedded live insets, 3D surface loss, trapezoid funnel, and slanted dilated 3x3 planes."""
    d = cache["22.png"]
    fig, ax = plt.subplots(figsize=(14.4, 6.6), dpi=280)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def zone(x, y, w, h, title, fc="#F8FAFC", ec="#475569", tc="#0F172A", title_y_off=0.45, title_x=None, title_va="top"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.20,rounding_size=0.65",
                                    fc=fc, ec=ec, lw=1.10, ls="--", zorder=1))
        if title:
            tx = title_x if title_x is not None else (x + w * 0.5)
            ty = y + h - title_y_off if title_va == "top" else y + title_y_off
            ax.text(tx, ty, title, ha="center", va=title_va, fontsize=7.5,
                    fontweight="bold", color=tc, family="serif", zorder=6)

    def arr(x1, y1, x2, y2, col="#1E293B", lw=1.0, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=5,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22",
                                    color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

    # ── Left Entry: Dark Low-Light Input I ──────────────────────────────────────
    ax.text(3.6, 28.8, r"$I\ (H{\times}W{\times}3)$", ha="center", va="bottom", fontsize=6.4, fontweight="bold", family="serif")
    ax_in = ax.inset_axes([0.004, 0.44, 0.062, 0.135])
    ax_in.imshow(np.clip(d["input"], 0, 1)); ax_in.set_xticks([]); ax_in.set_yticks([])
    for sp in ax_in.spines.values(): sp.set_edgecolor("#1E293B"); sp.set_linewidth(1.1)

    # ── TOP ZONE: Stage 1 Illumination & Curve Estimator (74.3K params) ─────────
    zone(8.4, 34.0, 82.6, 15.2,
         r"(a) Stage 1: Dilated Illumination & Curve Estimator (74,317 params, 17.06 GMACs)",
         fc="#F4FAEE", ec="#65A30D", tc="#365314", title_y_off=0.38, title_x=42.0)

    _draw_3d_block(ax, 9.5, 41.2, 4.4, 3.2, d=0.35, fc="#DCFCE7", top="#F0FDF4", side="#86EFAC", ec="#15803D",
                   label="S-Stem\n3×3", fs=5.8, bold=True)
    # Mini live plots inside white sub-box (Curve Family + Stretched L heatmap!)
    ax.add_patch(FancyBboxPatch((15.0, 39.8), 11.4, 6.2, boxstyle="round,pad=0.1,rounding_size=0.4",
                                fc="#FFFFFF", ec="#86EFAC", lw=0.8, zorder=2))
    curve_rgba = _render_curve_mini_rgba()
    ax_cm = ax.inset_axes([0.141, 0.805, 0.050, 0.112])
    ax_cm.imshow(curve_rgba); ax_cm.set_xticks([]); ax_cm.set_yticks([])
    for sp in ax_cm.spines.values(): sp.set_edgecolor("#CBD5E1"); sp.set_linewidth(0.7)
    L_st = (d["L"] - d["L"].min()) / max(d["L"].max() - d["L"].min(), 1e-6)
    ax_rf = ax.inset_axes([0.194, 0.805, 0.048, 0.112])
    ax_rf.imshow(L_st, cmap="turbo"); ax_rf.set_xticks([]); ax_rf.set_yticks([])
    for sp in ax_rf.spines.values(): sp.set_edgecolor("#CBD5E1"); sp.set_linewidth(0.7)
    ax.text(23.5, 45.4, "L (Stretched, Illus.)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", family="serif")

    _draw_3d_block(ax, 27.4, 41.4, 4.6, 3.0, d=0.35, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#A16207",
                   label="I-Head", fs=6.8, bold=True)
    ax.text(35.6, 46.2, r"$L$ (Stretched)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", family="serif")
    ax_l = ax.inset_axes([0.304, 0.805, 0.056, 0.112])
    ax_l.imshow(L_st, cmap="jet"); ax_l.set_xticks([]); ax_l.set_yticks([])
    for sp in ax_l.spines.values(): sp.set_edgecolor("#D97706"); sp.set_linewidth(0.9)

    # Center 3D Surface Residual / Loss badge comparing pred L/I_illum smoothness vs Target Y_GT (train only)
    surf_rgba = _render_surface_patch(np.abs(d["I_illum"] - d["gt"]).mean(axis=2))
    _draw_pill(ax, 45.2, 44.2, 7.6, 2.2, r"$\mathcal{L}_{\mathrm{sm}} + \mathcal{L}_{\mathrm{col}}$", fc="#FFFFFF", ec="#475569", fs=6.1, bold=True)
    ax_3d = ax.inset_axes([0.415, 0.720, 0.078, 0.155])
    ax_3d.imshow(surf_rgba); ax_3d.set_xticks([]); ax_3d.set_yticks([])
    for sp in ax_3d.spines.values(): sp.set_visible(False)
    ax.plot([39.2, 45.0], [45.3, 45.3], color="#64748B", lw=0.9, ls="--", zorder=3)
    ax.plot([53.0, 58.6], [45.3, 45.3], color="#64748B", lw=0.9, ls="--", zorder=3)

    # Train-only Ground Truth side: Y_GT (BT.601 map) & I_GT (top right) — ZERO leakage into forward path!
    L_gt = 0.299 * d["gt"][:, :, 0] + 0.587 * d["gt"][:, :, 1] + 0.114 * d["gt"][:, :, 2]
    ax.text(62.2, 46.2, r"$Y_{\mathrm{GT}}\ (H{\times}W{\times}1)$", ha="center", va="bottom", fontsize=5.7, fontweight="bold", family="serif")
    ax_lgt = ax.inset_axes([0.548, 0.805, 0.056, 0.112])
    ax_lgt.imshow(L_gt, cmap="jet"); ax_lgt.set_xticks([]); ax_lgt.set_yticks([])
    for sp in ax_lgt.spines.values(): sp.set_edgecolor("#D97706"); sp.set_linewidth(0.9)
    ax.text(85.2, 45.4, r"$I_{\mathrm{GT}}$ (Train Target)", ha="center", va="bottom", fontsize=5.6, fontweight="bold", family="serif")
    ax_gt = ax.inset_axes([0.758, 0.770, 0.062, 0.128])
    ax_gt.imshow(np.clip(d["gt"], 0, 1)); ax_gt.set_xticks([]); ax_gt.set_yticks([])
    for sp in ax_gt.spines.values(): sp.set_edgecolor("#1E293B"); sp.set_linewidth(1.0)
    arr(81.6, 42.8, 65.5, 42.8, "#64748B", lw=0.85, ls="--")  # I_GT -> Y_GT BT.601 label target

    # Genuine forward path of bc_head + feature_proj (C-Proj) along Stage 1 bottom!
    _draw_3d_block(ax, 15.6, 35.0, 5.0, 3.1, d=0.35, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#B45309",
                   label="Curve\nHead", fs=5.7, bold=True)
    _draw_feature_grid(ax, 21.6, 35.1, w=2.0, h=2.0, nx=3, ny=3, stack=3, dx=0.25, dy=0.20,
                       palette=("#FED7AA", "#FDE68A", "#FECACA"), ec="#9A3412")
    ax.text(26.1, 36.2, r"$A_{1..8}$", ha="center", va="center", fontsize=5.7, fontweight="bold", family="serif")
    _draw_3d_block(ax, 27.8, 35.0, 5.2, 3.1, d=0.35, fc="#FFEDD5", top="#FFFFFF", side="#FDBA74", ec="#C2410C",
                   label="8×Quad\nCurves", fs=5.6, bold=True)
    _draw_3d_block(ax, 34.4, 38.8, 4.2, 2.2, d=0.28, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#A16207",
                   label="bc_head", fs=5.2, bold=True)
    _draw_op(ax, 35.2, 36.2, "⊙", r=0.62, fc="#FFFFFF", ec="#92400E", fs=6.2)
    _draw_op(ax, 37.0, 36.2, "+", r=0.62, fc="#FFFFFF", ec="#92400E", fs=6.4)
    _draw_pill(ax, 38.6, 34.9, 5.4, 2.7, "BT.601\nRatio Lock", fc="#FEF3C7", ec="#B45309", fs=5.1, bold=True)

    ax_ii = ax.inset_axes([0.525, 0.692, 0.056, 0.110])
    ax_ii.imshow(np.clip(d["I_illum"], 0, 1)); ax_ii.set_xticks([]); ax_ii.set_yticks([])
    for sp in ax_ii.spines.values(): sp.set_edgecolor("#15803D"); sp.set_linewidth(1.0)
    ax.text(59.6, 34.2, r"$I_{\mathrm{illum}}\ (3\mathrm{ch})$", ha="center", va="bottom", fontsize=5.7, fontweight="bold", family="serif")

    _draw_3d_block(ax, 66.2, 35.2, 6.4, 3.2, d=0.35, fc="#DCFCE7", top="#F0FDF4", side="#86EFAC", ec="#15803D",
                   label="feature_proj\n→ F_illum", fs=5.4, bold=True)

    arr(3.6, 28.6, 3.6, 42.8, "#15803D")
    arr(3.6, 42.8, 9.4, 42.8, "#15803D")
    arr(14.3, 42.8, 15.0, 42.8, "#15803D")
    arr(26.4, 42.8, 27.3, 42.8, "#A16207")
    arr(32.4, 42.8, 32.8, 42.8, "#A16207")
    arr(11.6, 41.1, 11.6, 36.6, "#B45309")
    arr(11.6, 36.6, 15.5, 36.6, "#B45309")
    arr(21.0, 36.6, 21.5, 36.6, "#B45309")
    arr(27.0, 36.6, 27.7, 36.6, "#C2410C")
    arr(33.4, 36.2, 34.5, 36.2, "#C2410C")
    arr(35.2, 38.7, 35.2, 36.9, "#A16207", lw=0.8)  # bc_head Gain/Offset -> (o)/(+)
    arr(35.9, 36.2, 36.3, 36.2, "#C2410C")
    arr(37.7, 36.2, 38.5, 36.2, "#B45309")
    arr(44.1, 36.5, 56.5, 36.5, "#15803D")
    arr(62.8, 36.8, 66.1, 36.8, "#15803D")

    # ── CENTER ZONE: Stage 2 MIRNet Restoration & Hybrid Feature Funnel (CACM style) ──
    zone(8.4, 15.6, 82.6, 17.6, "", fc="#F1F5F9", ec="#64748B", tc="#1E293B")
    ax.add_patch(patches.Polygon([[11.0, 31.6], [89.0, 31.6], [53.0, 26.2], [47.0, 26.2]],
                                 closed=True, fc="#DCFCE7", ec="none", alpha=0.55, zorder=2))
    ax.add_patch(patches.Polygon([[11.0, 17.2], [89.0, 17.2], [53.0, 22.6], [47.0, 22.6]],
                                 closed=True, fc="#FEF3C7", ec="none", alpha=0.55, zorder=2))
    ax.text(74.8, 15.8, r"(b) MIRNet (3×RRG, 64/128/256) & Stage 3/4",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E293B", family="serif", zorder=6)

    # Top Green 3D Feature Stack F_illum^m & Bottom Gold 3D Stack F_orig^m
    _draw_3d_block(ax, 46.8, 30.8, 6.4, 1.3, d=0.4, fc="#BBF7D0", top="#DCFCE7", side="#86EFAC", ec="#15803D")
    _draw_3d_block(ax, 47.6, 29.6, 4.8, 1.1, d=0.35, fc="#86EFAC", top="#BBF7D0", side="#4ADE80", ec="#15803D")
    _draw_3d_block(ax, 48.4, 28.6, 3.2, 0.9, d=0.3, fc="#4ADE80", top="#86EFAC", side="#22C55E", ec="#15803D")
    ax.text(44.8, 30.8, r"$F_{\mathrm{illum}}^m$", ha="right", va="center", fontsize=6.4, fontweight="bold", color="#14532D", family="serif",
            bbox=dict(boxstyle="round,pad=0.10", fc="#DCFCE7", ec="none", alpha=0.85), zorder=6)

    _draw_3d_block(ax, 46.8, 15.8, 6.4, 1.3, d=0.4, fc="#FDE68A", top="#FEF3C7", side="#FACC15", ec="#A16207")
    _draw_3d_block(ax, 47.6, 17.2, 4.8, 1.1, d=0.35, fc="#FCD34D", top="#FDE68A", side="#EAB308", ec="#A16207")
    _draw_3d_block(ax, 48.4, 18.4, 3.2, 0.9, d=0.3, fc="#FBBF24", top="#FCD34D", side="#D97706", ec="#A16207")
    ax.text(44.8, 17.4, r"$F_{\mathrm{orig}}^m$", ha="right", va="center", fontsize=6.4, fontweight="bold", color="#78350F", family="serif",
            bbox=dict(boxstyle="round,pad=0.10", fc="#FEF3C7", ec="none", alpha=0.85), zorder=6)

    for tx_f in (13.4, 24.4, 65.2, 74.6):
        arr(46.6 if tx_f < 50 else 53.4, 30.2, tx_f, 27.6, "#15803D", lw=1.0)
        arr(46.6 if tx_f < 50 else 53.4, 17.8, tx_f, 20.8, "#B45309", lw=1.0)

    # Connect Stage-1 I_illum -> MIRNet entry; Stage-1 feature_proj -> Green Stack F_illum^m!
    ax.plot([59.6, 59.6, 10.6, 10.6], [34.0, 32.8, 32.8, 25.0], color="#1D4ED8", lw=1.05, zorder=4)
    arr(10.6, 25.5, 10.6, 24.9, "#1D4ED8")
    ax.plot([69.5, 69.5, 50.0, 50.0], [35.1, 33.0, 33.0, 32.3], color="#15803D", lw=0.95, ls="--", zorder=4)
    arr(50.0, 32.5, 50.0, 32.15, "#15803D")

    _draw_3d_block(ax, 12.0, 22.2, 4.0, 4.2, d=0.35, fc="#BFDBFE", top="#EFF6FF", side="#60A5FA", ec="#1D4ED8",
                   label="Conv 3×3\nStem 64", fs=5.2, bold=True)
    _draw_3d_block(ax, 17.6, 22.0, 8.6, 4.6, d=0.36, fc="#93C5FD", top="#DBEAFE", side="#3B82F6", ec="#1D4ED8",
                   label="RRG 1 (2×MSRB)\n64 / 128 / 256", fs=5.2, bold=True)
    _draw_3d_block(ax, 27.8, 22.0, 8.6, 4.6, d=0.36, fc="#60A5FA", top="#BFDBFE", side="#2563EB", ec="#1E3A8A",
                   label="RRG 2 (2×MSRB)\n64 / 128 / 256", fs=5.2, bold=True, tc="#FFFFFF")
    _draw_3d_block(ax, 38.0, 22.0, 8.6, 4.6, d=0.36, fc="#3B82F6", top="#93C5FD", side="#1D4ED8", ec="#1E3A8A",
                   label="RRG 3 (2×MSRB)\n64 / 128 / 256", fs=5.2, bold=True, tc="#FFFFFF")
    _draw_3d_block(ax, 54.0, 22.6, 4.6, 3.4, d=0.32, fc="#BFDBFE", top="#EFF6FF", side="#60A5FA", ec="#1D4ED8",
                   label="Conv 3×3\nOut", fs=5.3, bold=True)
    _draw_op(ax, 60.4, 24.3, "+", r=0.58, fc="#FFFFFF", ec="#1E293B", fs=6.4)
    _draw_3d_block(ax, 62.2, 22.4, 4.0, 3.8, d=0.34, fc="#DCFCE7", top="#F0FDF4", side="#86EFAC", ec="#15803D",
                   label="F_mir,\nI_mir", fs=5.3, bold=True)
    _draw_vert_pill(ax, 68.4, 22.5, 1.8, 3.6, "Skip", fc="#CBD5E1", ec="#334155", fs=5.4)
    _draw_stacked_cards(ax, 72.2, 21.8, 3.6, 4.4, n=3, dx=0.24, dy=0.22, fc="#EDE9FE", side="#C4B5FD", ec="#5B21B6",
                        label="AFF\n186K", fs=5.5)
    _draw_3d_block(ax, 77.6, 21.8, 3.0, 4.6, d=0.36, fc="#D1FAE5", top="#ECFDF5", side="#6EE7B7", ec="#059669",
                   label="Stg 4\n75.7K", fs=5.5, bold=True)
    _draw_op(ax, 82.0, 24.3, "+", r=0.58, fc="#ECFDF5", ec="#059669", fs=6.4)

    ax.plot([61.0, 61.0, 82.0, 82.0], [25.2, 28.1, 28.1, 25.0], color="#1D4ED8", lw=0.85, ls="-.", zorder=4)
    arr(82.0, 25.3, 82.0, 24.95, "#1D4ED8")
    ax.plot([10.6, 10.6, 60.4, 60.4], [24.3, 27.4, 27.4, 25.0], color="#475569", lw=0.8, ls="--", zorder=3)

    for x_a, x_b in [(16.3, 17.5), (26.6, 27.7), (36.8, 37.9), (47.0, 53.9),
                     (58.9, 59.7), (61.1, 62.1), (66.5, 68.3), (70.3, 72.1), (76.4, 77.5), (80.9, 81.3)]:
        arr(x_a, 24.3, x_b, 24.3, "#1E293B", lw=0.95)

    ax.text(87.4, 28.6, r"$\hat{I}\ (H{\times}W{\times}3)$", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#065F46", family="serif")
    ax_out = ax.inset_axes([0.774, 0.435, 0.062, 0.135])
    ax_out.imshow(np.clip(d["D"], 0, 1)); ax_out.set_xticks([]); ax_out.set_yticks([])
    for sp in ax_out.spines.values(): sp.set_edgecolor("#059669"); sp.set_linewidth(1.2)
    arr(82.7, 24.3, 83.4, 24.3, "#059669")

    _draw_pill(ax, 84.0, 34.4, 6.2, 2.3, r"$\mathcal{L}_1{+}\mathcal{L}_{\mathrm{SSIM}}{+}\mathcal{L}_{\mathrm{VGG}}$",
               fc="#E2E8F0", ec="#334155", fs=5.4, bold=True)
    ax.plot([87.1, 87.1], [29.8, 34.3], color="#334155", lw=0.95, ls="--", zorder=4)
    ax.plot([85.2, 85.2], [38.3, 36.8], color="#334155", lw=0.95, ls="--", zorder=4)

    # ── BOTTOM ROW (3 Dashed Zones strictly faithful to HybridMIRNet code) ───────
    # Bottom-Left: (c) OrigFeatureEncoder (takes raw 3ch I ONLY -> Stem 3x3 -> ResBlock -> F_orig)
    zone(8.4, 1.0, 30.8, 13.4,
         r"(c) OrigFeatureEncoder ($I \rightarrow F_{\mathrm{orig}}$, 64ch)",
         fc="#FFFDF2", ec="#CA8A04", tc="#854D0E", title_y_off=0.35, title_x=23.8)
    _draw_vert_pill(ax, 10.6, 6.2, 1.8, 4.2, "3×3", fc="#EDE9FE", ec="#5B21B6", fs=5.8)
    _draw_3d_block(ax, 13.8, 6.0, 5.0, 4.4, d=0.32, fc="#EDE9FE", top="#F5F3FF", side="#C4B5FD", ec="#6D28D9",
                   label="ResBlock\n2×3×3", fs=5.6, bold=True)
    ax_fo = ax.inset_axes([0.194, 0.105, 0.052, 0.112])
    ax_fo.imshow(np.abs(d["D"] - d["I_mir"]).mean(axis=2), cmap="inferno"); ax_fo.set_xticks([]); ax_fo.set_yticks([])
    for sp in ax_fo.spines.values(): sp.set_edgecolor("#6D28D9"); sp.set_linewidth(0.8)
    ax.text(23.8, 4.8, r"$|\Delta I_{\mathrm{refine}}|$", ha="center", va="top", fontsize=5.2, family="serif")
    _draw_3d_block(ax, 27.8, 6.4, 2.2, 3.8, d=0.30, fc="#FDE68A", top="#FEF3C7", side="#EAB308", ec="#854D0E")
    _draw_vert_pill(ax, 31.4, 6.5, 1.7, 3.6, "1×1", fc="#E2E8F0", ec="#475569", fs=5.8)
    _draw_op(ax, 35.4, 8.3, "+", r=0.58, fc="#FFFFFF", ec="#854D0E", fs=6.4)

    ax.plot([3.6, 3.6, 10.5], [21.6, 8.3, 8.3], color="#6D28D9", lw=1.05, ls="--", zorder=4)
    arr(9.6, 8.3, 10.5, 8.3, "#6D28D9")
    arr(12.5, 8.3, 13.7, 8.3, "#6D28D9")
    arr(26.8, 8.3, 27.7, 8.3, "#854D0E")
    arr(30.3, 8.3, 31.3, 8.3, "#475569")
    arr(33.2, 8.3, 34.7, 8.3, "#854D0E")
    # Stem outer residual around ResBlock inside OrigFeatureEncoder!
    ax.plot([13.0, 13.0, 35.4, 35.4], [8.3, 11.4, 11.4, 9.0], color="#6D28D9", lw=0.8, ls=":", zorder=4)
    arr(35.4, 9.4, 35.4, 8.95, "#6D28D9")
    ax.plot([36.1, 38.4, 38.4, 50.0, 50.0], [8.3, 8.3, 15.0, 15.0, 15.7], color="#B45309", lw=1.0, zorder=4)
    arr(50.0, 15.3, 50.0, 15.65, "#B45309")

    # Bottom-Middle: (d) Sequential 4× DW-ResBlock (3×3 kernels d={1,2,4,1} -> [f1..f4] -> 1×1 Agg)
    zone(40.4, 1.0, 26.8, 13.4,
         r"(d) DW-ResBlocks ($3{\times}3$, $d{=}\{1,2,4,1\}$)",
         fc="#FFFDF2", ec="#CA8A04", tc="#854D0E", title_y_off=0.35, title_x=53.8)
    _draw_3d_block(ax, 41.2, 6.2, 1.2, 4.0, d=0.25, fc="#FDE68A", top="#FEF3C7", side="#EAB308", ec="#854D0E")
    _draw_vert_pill(ax, 43.2, 6.4, 1.7, 3.6, "3×3", fc="#F1F5F9", ec="#334155", fs=5.4)
    _draw_slanted_plane(ax, 46.2, 9.8, 3.2, 2.7, fc="#DCFCE7", dot_col="#15803D")
    _draw_slanted_plane(ax, 46.2, 5.8, 3.2, 2.7, fc="#FEF3C7", dot_col="#B45309")
    _draw_slanted_plane(ax, 46.2, 1.8, 3.2, 2.7, fc="#DBEAFE", dot_col="#1D4ED8")
    ax.text(47.8, 9.2, "3×3 d=1", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#15803D", family="serif")
    ax.text(47.8, 5.2, "3×3 d=2", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#B45309", family="serif")
    _draw_pill(ax, 50.4, 2.2, 4.4, 2.2, "3×3 d=4\n+ SE(r=4)", fc="#FFFFFF", ec="#475569", fs=5.5)
    _draw_op(ax, 52.8, 7.6, "C", r=0.58, fc="#FEF9C3", ec="#92400E", fs=5.8)
    _draw_vert_pill(ax, 58.0, 6.2, 2.0, 4.0, "1×1 Agg", fc="#F1F5F9", ec="#334155", fs=5.0)
    _draw_3d_block(ax, 61.2, 6.2, 1.4, 4.0, d=0.25, fc="#DCFCE7", top="#F0FDF4", side="#86EFAC", ec="#15803D")
    ax.text(64.8, 8.2, r"$F_{\mathrm{sh}}$", ha="center", va="center", fontsize=6.4, fontweight="bold", family="serif")
    arr(42.6, 8.2, 43.1, 8.2, "#1E293B")
    arr(45.0, 8.6, 46.1, 10.6, "#1E293B", lw=0.8)
    arr(45.0, 8.2, 46.1, 7.2, "#1E293B", lw=0.8)
    arr(45.0, 7.8, 46.1, 3.2, "#1E293B", lw=0.8)
    arr(49.5, 11.2, 52.7, 8.3, "#15803D", lw=0.8)
    arr(49.5, 7.5, 52.1, 7.6, "#B45309", lw=0.8)
    arr(54.9, 3.4, 53.1, 6.9, "#1D4ED8", lw=0.85)
    arr(53.5, 7.6, 57.9, 7.6, "#1E293B")
    arr(60.1, 8.2, 61.1, 8.2, "#15803D")
    arr(62.8, 8.2, 63.9, 8.2, "#15803D")

    # Bottom-Right: (e) Stage-3 AFF & Spatial Map Inset
    zone(68.4, 1.0, 22.6, 13.4,
         r"(e) Stage-3 AFF & Refinement",
         fc="#FFFDF2", ec="#CA8A04", tc="#854D0E", title_y_off=0.35, title_x=79.7)
    ax_mir_e = ax.inset_axes([0.640, 0.140, 0.044, 0.092])
    ax_mir_e.imshow(np.clip(d["I_mir"], 0, 1)); ax_mir_e.set_xticks([]); ax_mir_e.set_yticks([])
    for sp in ax_mir_e.spines.values(): sp.set_edgecolor("#1D4ED8"); sp.set_linewidth(0.8)
    ax_ws_e = ax.inset_axes([0.640, 0.042, 0.044, 0.088])
    ax_ws_e.imshow(d["Ws"][1], cmap="turbo"); ax_ws_e.set_xticks([]); ax_ws_e.set_yticks([])
    for sp in ax_ws_e.spines.values(): sp.set_edgecolor("#7C3AED"); sp.set_linewidth(0.8)
    ax.text(71.5, 11.7, r"$I_{\mathrm{mir}}$", ha="center", va="bottom", fontsize=5.2, family="serif")
    ax.text(71.5, 1.35, r"$W_s$", ha="center", va="bottom", fontsize=5.2, family="serif")

    _draw_stacked_cards(ax, 74.8, 5.4, 3.0, 4.4, n=3, dx=0.28, dy=0.24, fc="#EDE9FE", side="#C4B5FD", ec="#5B21B6",
                        label="AFF", fs=5.8)
    _draw_vert_pill(ax, 79.4, 6.0, 1.7, 3.4, "3×Heads", fc="#FCE7F3", ec="#BE185D", fs=4.9)
    _draw_op(ax, 82.4, 7.7, "+", r=0.55, fc="#FFFFFF", ec="#0F172A", fs=6.4)
    _draw_3d_block(ax, 84.0, 6.0, 4.4, 3.4, d=0.32, fc="#FEF08A", top="#FEF9C3", side="#EAB308", ec="#854D0E",
                   label="Res\nHead", fs=5.6, bold=True)
    arr(74.0, 9.6, 74.7, 8.2, "#1D4ED8", lw=0.85)
    arr(74.0, 4.4, 74.7, 6.8, "#7C3AED", lw=0.85)
    arr(78.7, 7.7, 79.3, 7.7, "#6D28D9")
    arr(81.2, 7.7, 81.8, 7.7, "#BE185D")
    arr(83.0, 7.7, 83.9, 7.7, "#854D0E")
    ax.text(89.6, 7.7, r"$\Delta I$", ha="center", va="center", fontsize=5.8, fontweight="bold", family="serif")

    # ── Right Legend Column (Clean centered spacing inside sidebar) ─────────────
    ax.add_patch(FancyBboxPatch((92.4, 1.0), 14.8, 48.2, boxstyle="round,pad=0.20,rounding_size=0.6",
                                fc="#F8FAFC", ec="#334155", lw=1.0, zorder=1))
    _draw_3d_block(ax, 98.0, 44.2, 3.4, 2.2, d=0.35, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#A16207",
                   label="Curve", fs=5.2, bold=True)
    ax.text(99.8, 43.3, "Curve / Illum Unit", ha="center", va="top", fontsize=5.5, family="serif")

    _draw_3d_block(ax, 98.0, 37.8, 3.4, 2.2, d=0.35, fc="#93C5FD", top="#DBEAFE", side="#3B82F6", ec="#1D4ED8",
                   label="MSRB", fs=5.2, bold=True)
    ax.text(99.8, 36.9, "MIRNet Multi-Scale", ha="center", va="top", fontsize=5.5, family="serif")

    _draw_stacked_cards(ax, 97.9, 31.2, 3.2, 2.1, n=3, dx=0.18, dy=0.16, fc="#EDE9FE", side="#C4B5FD", ec="#5B21B6",
                        label="AFF", fs=5.0)
    ax.text(99.8, 30.3, "Spatio-Channel AFF", ha="center", va="top", fontsize=5.5, family="serif")

    _draw_pill(ax, 97.8, 25.4, 4.0, 1.8, "Down", fc="#E2E8F0", ec="#334155", fs=5.4, bold=True)
    ax.text(99.8, 24.6, "Binom ↓2 / Bilin ↑2", ha="center", va="top", fontsize=5.4, family="serif")

    _draw_pill(ax, 97.8, 19.8, 4.0, 1.8, "Skip", fc="#CBD5E1", ec="#334155", fs=5.4, bold=True)
    ax.text(99.8, 19.0, "Skip Connection", ha="center", va="top", fontsize=5.5, family="serif")

    _draw_3d_block(ax, 98.0, 14.0, 3.4, 2.0, d=0.30, fc="#D1FAE5", top="#ECFDF5", side="#6EE7B7", ec="#059669",
                   label="Stg 4", fs=5.2, bold=True)
    ax.text(99.8, 13.1, "Residual Head", ha="center", va="top", fontsize=5.5, family="serif")

    _draw_op(ax, 95.0, 9.4, "C", r=0.70, fc="#FEF9C3", ec="#92400E", fs=6.0)
    ax.text(96.8, 9.4, "Concatenate", ha="left", va="center", fontsize=5.5, family="serif")

    _draw_op(ax, 95.0, 6.0, "+", r=0.70, fc="#EFF6FF", ec="#1D4ED8", fs=6.6)
    ax.text(96.8, 6.0, "Element Add", ha="left", va="center", fontsize=5.5, family="serif")

    _draw_op(ax, 95.0, 2.6, "⊙", r=0.70, fc="#FFFFFF", ec="#0F172A", fs=6.4)
    ax.text(96.8, 2.6, "Hadamard Mul", ha="left", va="center", fontsize=5.5, family="serif")

    out_p = os.path.join(OUT_DIR, "fig02_arch_master.png")
    fig.savefig(out_p, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig02_arch_master.png (MacNet Fig.2 visual-first style)")


def fig03_submodules_verified():
    """True MacNet Fig. 3 visual style AND 100% mathematically faithful to HybridMIRNet PyTorch code."""
    fig, ax = plt.subplots(figsize=(14.2, 6.4), dpi=280)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def grp(x, y, w, h, title, fc="#FFFFFF", ec="#334155", tc="#0F172A", title_x=None, ha="right"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.65",
                                    fc=fc, ec=ec, lw=1.05, ls="--", zorder=1))
        tx = title_x if title_x is not None else (x + w - 1.2 if ha == "right" else x + w * 0.5)
        ax.text(tx, y + h - 0.65, title, ha=ha, va="top", fontsize=7.8,
                fontweight="bold", color=tc, family="serif", zorder=6)

    def arr(x1, y1, x2, y2, col="#1E293B", lw=0.95, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=5,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.20",
                                    color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

    # ── Panel (a): Spatio-Channel AFF Attention (100% literal to models/adaptive_fusion.py!) ──
    grp(1.0, 25.0, 68.5, 22.0,
        r"(a) Spatio-Channel AFF (Stage 3: 185.8K)",
        fc="#FFFFFF", ec="#334155", tc="#0F172A", ha="right")

    # Left: F_orig, F_mir, F_illum 4x4 grids -> (C) concat -> [1x1][3x3][3x3] -> [Softmax_b] -> W_s (3xHxW)
    _draw_feature_grid(ax, 2.4, 39.2, w=3.0, h=3.0, nx=4, ny=4, stack=1, palette=("#E9D5FF", "#BBF7D0"), ec="#1E293B")
    _draw_feature_grid(ax, 2.4, 30.8, w=3.0, h=3.0, nx=4, ny=4, stack=1, palette=("#BFDBFE", "#FDE68A"), ec="#1E293B")
    ax.text(3.9, 38.4, r"$F_{\mathrm{orig}}$", ha="center", va="top", fontsize=5.3, family="serif")
    ax.text(3.9, 30.0, r"$F_{\mathrm{mir}}, F_{\mathrm{ill}}$", ha="center", va="top", fontsize=5.3, family="serif")

    _draw_op(ax, 7.6, 36.2, "C", r=0.72, fc="#FEF9C3", ec="#92400E", fs=6.2)
    arr(5.6, 40.4, 7.0, 36.8)
    arr(5.6, 32.4, 7.0, 35.6)

    # Stacked SpatialGate vertical rotated pills (1x1 -> 3x3 -> 3x3 -> Softmax)
    _draw_vert_pill(ax, 9.8, 34.0, 1.8, 4.4, "1×1", fc="#F1F5F9", ec="#1E293B", fs=6.2)
    _draw_vert_pill(ax, 12.0, 34.0, 1.8, 4.4, "3×3", fc="#F1F5F9", ec="#1E293B", fs=6.2)
    _draw_vert_pill(ax, 14.2, 33.8, 1.8, 4.8, "Softmax", fc="#DBEAFE", ec="#1D4ED8", fs=5.5)
    arr(8.4, 36.2, 9.7, 36.2)
    arr(11.6, 36.2, 11.9, 36.2)
    arr(13.8, 36.2, 14.1, 36.2)

    # Spatial weights W_s cube + U = sum W_s * F_b
    _draw_3d_block(ax, 17.8, 39.2, 2.5, 2.2, d=0.28, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#1E293B", label="W_s", fs=6.5, bold=True)
    _draw_3d_block(ax, 17.8, 28.0, 2.5, 2.2, d=0.28, fc="#FDE68A", top="#FFFFFF", side="#EAB308", ec="#1E293B", label="F_b", fs=6.5, bold=True)
    _draw_op(ax, 22.8, 36.8, "⊙", r=0.75, fc="#FFFFFF", ec="#0F172A", fs=6.8)
    _draw_3d_block(ax, 24.8, 35.6, 2.2, 2.2, d=0.28, fc="#BBF7D0", top="#F0FDF4", side="#4ADE80", ec="#15803D", label="U", fs=6.6, bold=True)
    arr(16.0, 37.6, 17.7, 40.2)
    arr(20.6, 40.0, 22.2, 37.4)
    arr(5.6, 29.1, 17.7, 29.1)  # direct skip F_b=[F_orig,F_mir,F_illum]
    arr(20.6, 29.2, 22.6, 36.0)
    arr(23.6, 36.8, 24.7, 36.8)

    # ChannelAttn branch: U -> GAP -> [1x1 (64->16)] -> [3xHeads (16->64)] -> [Softmax x 3] -> W_c (3xC)
    _draw_pill(ax, 28.4, 39.0, 3.6, 2.0, "GAP", fc="#F1F5F9", ec="#334155", fs=5.4, bold=True)
    _draw_vert_pill(ax, 29.2, 33.0, 2.0, 4.8, "3×Heads", fc="#EDE9FE", ec="#5B21B6", fs=5.3)
    _draw_vert_pill(ax, 32.6, 33.8, 2.0, 6.8, "Softmax", fc="#EDE9FE", ec="#5B21B6", fs=5.8)
    _draw_op(ax, 36.2, 37.2, "×3", r=0.72, fc="#DBEAFE", ec="#1D4ED8", fs=5.8)
    arr(27.2, 37.4, 28.3, 39.8)
    arr(30.2, 38.9, 30.2, 37.9)
    arr(31.3, 35.8, 32.5, 35.8)
    arr(34.7, 37.2, 35.4, 37.2)

    # 3xC grid * Stacked F_b grid * W_s -> (R)/(Sum) -> ResBlock -> F_fused!
    ax.text(40.2, 42.2, r"$3{\times}C$", ha="center", va="bottom", fontsize=6.2, fontweight="bold", family="serif")
    _draw_feature_grid(ax, 38.6, 37.6, w=3.2, h=3.2, nx=4, ny=4, stack=1, palette=("#BBF7D0", "#FEF08A"), ec="#1E293B")
    _draw_op(ax, 40.2, 33.4, "⊙", r=0.78, fc="#FFFFFF", ec="#0F172A", fs=7.0)
    _draw_feature_grid(ax, 38.2, 27.6, w=2.0, h=2.8, nx=2, ny=4, stack=1, palette=("#FEF08A", "#FED7AA"), ec="#1E293B")
    ax.text(41.2, 28.8, "...", ha="center", va="center", fontsize=7.6, fontweight="bold")
    _draw_feature_grid(ax, 42.6, 27.6, w=2.2, h=2.8, nx=3, ny=4, stack=1, palette=("#FED7AA", "#FDE68A"), ec="#1E293B")
    ax.text(41.2, 27.1, r"$3{\times}C{\times}HW$", ha="center", va="top", fontsize=5.6, fontweight="bold", family="serif")
    arr(37.0, 38.6, 38.5, 39.2)
    arr(20.6, 28.8, 38.1, 28.8)
    arr(40.2, 37.5, 40.2, 34.3)
    arr(40.2, 30.5, 40.2, 32.5)
    ax.plot([19.0, 40.2, 40.2], [41.7, 41.7, 40.9], color="#D97706", lw=0.75, ls=":", zorder=4)  # W_s also weights output

    _draw_op(ax, 45.6, 33.4, "∑", r=0.76, fc="#FFFFFF", ec="#0F172A", fs=6.8)
    _draw_vert_pill(ax, 48.2, 31.2, 2.0, 4.4, "Res(3×3)", fc="#F1F5F9", ec="#0F172A", fs=5.4)
    _draw_feature_grid(ax, 52.8, 31.6, w=3.4, h=3.4, nx=4, ny=4, stack=1, palette=("#BBF7D0", "#FDE68A"), ec="#1E293B")
    ax.text(54.5, 30.8, r"$F_{\mathrm{fused}}$", ha="center", va="top", fontsize=6.2, fontweight="bold", family="serif")
    arr(41.1, 33.4, 44.7, 33.4)
    arr(46.5, 33.4, 48.1, 33.4)
    arr(50.3, 33.4, 52.6, 33.4)

    # Compact Stage-1 8xQuad Curve & BT.601 summary card on far right of (a)
    ax.add_patch(FancyBboxPatch((58.0, 26.8), 10.4, 16.5, boxstyle="round,pad=0.15,rounding_size=0.45",
                                fc="#F8FAFC", ec="#CBD5E1", lw=0.8, ls=":", zorder=2))
    ax.text(63.2, 42.3, "Stage-1\n8×Quad Curve", ha="center", va="top", fontsize=5.8, fontweight="bold", color="#9A3412", family="serif")
    _draw_pill(ax, 59.3, 35.8, 7.8, 2.6, r"$X_k{+}A_k X(1{-}X)$", fc="#FFEDD5", ec="#C2410C", fs=5.2)
    _draw_pill(ax, 59.3, 31.6, 7.8, 2.6, r"Jac $\in [0, 2]$", fc="#FEF3C7", ec="#B45309", fs=5.3)
    _draw_pill(ax, 59.3, 27.6, 7.8, 2.6, r"BT.601 $Y/Y_I$", fc="#DCFCE7", ec="#15803D", fs=5.3, bold=True)
    arr(63.2, 35.7, 63.2, 34.3, "#B45309", lw=0.8)
    arr(63.2, 31.5, 63.2, 30.3, "#15803D", lw=0.8)

    # ── Panel (b): MIRNet Dual Attention Unit (DAU) — Exact Local/Global style, 100% true to model.py! ──
    grp(1.0, 1.0, 68.5, 22.8,
        r"(b) MIRNet Dual Attention Unit (DAU, w=2 shared per MSRB)",
        fc="#FFFFFF", ec="#334155", tc="#0F172A", ha="right")

    _draw_feature_grid(ax, 2.2, 7.6, w=3.2, h=3.2, nx=4, ny=4, stack=3, dx=0.28, dy=0.24,
                       palette=("#FDE68A", "#BBF7D0", "#BFDBFE"), ec="#1E293B")
    _draw_vert_pill(ax, 7.8, 7.2, 2.0, 4.6, "3×3", fc="#F1F5F9", ec="#1E293B", fs=6.2)
    _draw_vert_pill(ax, 10.6, 7.2, 2.1, 4.6, "Body", fc="#F1F5F9", ec="#1E293B", fs=6.0)
    arr(6.2, 9.5, 7.7, 9.5)
    arr(9.9, 9.5, 10.5, 9.5)

    # Dual shared Body(x) feature grids feeding Spatial Attention & Channel Attention (r=8)
    _draw_feature_grid(ax, 14.4, 14.2, w=2.8, h=2.8, nx=4, ny=4, stack=2, dx=0.25, dy=0.20,
                       palette=("#FDE68A", "#FED7AA"), ec="#1E293B")
    _draw_feature_grid(ax, 14.4, 4.2, w=2.8, h=2.8, nx=4, ny=4, stack=2, dx=0.25, dy=0.20,
                       palette=("#BBF7D0", "#BFDBFE"), ec="#1E293B")
    arr(12.8, 10.5, 14.3, 15.6)
    arr(12.8, 8.5, 14.3, 5.6)

    # Top Sub-zone: Spatial Attention ([GMP, GAP] -> Conv 5x5 -> sigma -> (*) Body)
    ax.add_patch(FancyBboxPatch((20.0, 12.6), 27.6, 7.6, boxstyle="round,pad=0.15,rounding_size=0.45",
                                fc="#F7FCEF", ec="#64748B", lw=0.85, ls=":", zorder=2))
    ax.text(33.8, 19.8, "Spatial Attention (SA)", ha="center", va="top", fontsize=6.5, fontweight="bold", family="serif")
    _draw_pill(ax, 22.8, 13.5, 7.8, 2.2, "[GMP, GAP] → 5×5", fc="#DBEAFE", ec="#1D4ED8", fs=5.7, bold=True)
    _draw_op(ax, 34.4, 14.6, "σ", r=0.80, fc="#FFFFFF", ec="#0F172A", fs=7.2)
    _draw_op(ax, 40.6, 15.8, "⊙", r=0.80, fc="#FFFFFF", ec="#0F172A", fs=7.2)
    arr(17.8, 16.5, 40.2, 16.5)  # Body tensor straight to Hadamard (⊙)
    arr(17.8, 15.2, 22.7, 14.6)
    arr(30.7, 14.6, 33.5, 14.6)
    arr(35.3, 14.6, 39.7, 15.6)

    # Bottom Sub-zone: Channel Attention (GAP -> 1x1(C->C/8) -> PReLU -> 1x1 -> sigma -> (*) Body)
    ax.add_patch(FancyBboxPatch((20.0, 2.6), 27.6, 8.2, boxstyle="round,pad=0.15,rounding_size=0.45",
                                fc="#F7FCEF", ec="#64748B", lw=0.85, ls=":", zorder=2))
    ax.text(33.8, 10.4, "Channel Attention (CA, r=8)", ha="center", va="top", fontsize=6.5, fontweight="bold", family="serif")
    _draw_pill(ax, 22.0, 3.6, 8.8, 2.4, "GAP → 1×1(r=8) → 1×1", fc="#FCE7F3", ec="#BE185D", fs=5.3, bold=True)
    _draw_op(ax, 34.4, 4.8, "σ", r=0.80, fc="#FFFFFF", ec="#0F172A", fs=7.2)
    _draw_op(ax, 40.6, 6.2, "⊙", r=0.80, fc="#FFFFFF", ec="#0F172A", fs=7.2)
    arr(17.8, 6.6, 40.2, 6.6)   # Body tensor straight to Hadamard (⊙)
    arr(17.8, 5.2, 21.9, 4.8)
    arr(30.9, 4.8, 33.5, 4.8)
    arr(35.3, 4.8, 39.7, 5.9)

    # Rejoin right side of (b): (C) Concat -> Conv 1x1 -> (+) Outer Residual -> Multi-slice output + standalone SKFF note!
    _draw_op(ax, 51.8, 10.6, "C", r=0.80, fc="#FFFFFF", ec="#0F172A", fs=7.0)
    _draw_vert_pill(ax, 54.6, 8.4, 2.0, 4.6, "1×1", fc="#F1F5F9", ec="#0F172A", fs=6.2)
    _draw_op(ax, 58.6, 10.6, "+", r=0.78, fc="#EFF6FF", ec="#1D4ED8", fs=7.2)
    _draw_feature_grid(ax, 61.6, 8.8, w=3.2, h=3.2, nx=4, ny=4, stack=3, dx=0.28, dy=0.24,
                       palette=("#FDE68A", "#BBF7D0", "#BFDBFE"), ec="#1E293B")
    ax.plot([4.0, 4.0, 58.6, 58.6], [11.6, 21.3, 21.3, 11.5], color="#1D4ED8", lw=0.9, ls="--", zorder=4)
    arr(58.6, 11.9, 58.6, 11.45, "#1D4ED8")
    arr(41.5, 15.8, 51.2, 11.2)
    arr(41.5, 6.2, 51.2, 10.0)
    arr(52.7, 10.6, 54.5, 10.6)
    arr(56.7, 10.6, 57.7, 10.6)
    arr(59.5, 10.6, 61.4, 10.6)
    _draw_pill(ax, 50.6, 2.2, 17.6, 2.8, "Separate MSRB SKFF (3-Scale)\nGAP → 1×1 (C→max(C/3,4)) → Softmax", fc="#FCE7F3", ec="#BE185D", fs=5.0)

    # ── Panel (c): Cross-Stream AFF & Residual Synthesis (literal to 3-branch PyTorch AFF + Stage 4) ──
    grp(71.2, 1.0, 29.8, 46.0,
        r"(c) Three-Stream AFF & Stage-4",
        fc="#FFFFFF", ec="#334155", tc="#0F172A", ha="center")

    _draw_feature_grid(ax, 74.0, 38.6, w=3.2, h=3.2, nx=4, ny=4, stack=3, dx=0.26, dy=0.22,
                       palette=("#BBF7D0", "#E9D5FF", "#FDE68A"), ec="#1E293B")
    _draw_feature_grid(ax, 89.2, 38.6, w=3.2, h=3.2, nx=4, ny=4, stack=3, dx=0.26, dy=0.22,
                       palette=("#FDE68A", "#BFDBFE", "#BBF7D0"), ec="#1E293B")
    ax.text(75.8, 42.9, r"$F_{\mathrm{orig}}, F_{\mathrm{illum}}$", ha="center", va="bottom", fontsize=5.9, fontweight="bold", family="serif")
    ax.text(91.0, 42.9, r"$F_{\mathrm{mir}}$", ha="center", va="bottom", fontsize=5.9, fontweight="bold", family="serif")

    # Stacked 3D SpatialGate (B,3,H,W) & ChannelAttn (3xHeads 16->64) Card Decks
    _draw_stacked_cards(ax, 73.2, 30.8, 6.2, 2.4, n=4, dx=0.24, dy=0.20, fc="#E0E7FF", side="#A5B4FC", ec="#312E81",
                        label="SpatialGate", fs=6.1)
    _draw_stacked_cards(ax, 88.2, 30.8, 6.2, 2.4, n=4, dx=0.24, dy=0.20, fc="#E0E7FF", side="#A5B4FC", ec="#312E81",
                        label="ChannelAttn", fs=6.1)
    arr(76.2, 38.5, 76.2, 34.1)
    arr(77.8, 38.5, 90.0, 34.1)
    arr(90.8, 38.5, 77.8, 34.1)
    arr(91.6, 38.5, 91.6, 34.1)

    # Spatial weights W_s & Channel weights 3*W_c 4x4 grids -> join via (⊙/∑) into ResRefine -> F_fused!
    _draw_feature_grid(ax, 74.0, 24.4, w=3.0, h=3.0, nx=4, ny=4, stack=3, dx=0.26, dy=0.22,
                       palette=("#BBF7D0", "#E9D5FF", "#FEF08A"), ec="#1E293B")
    _draw_feature_grid(ax, 89.2, 24.4, w=3.0, h=3.0, nx=4, ny=4, stack=3, dx=0.26, dy=0.22,
                       palette=("#FEF08A", "#BFDBFE", "#FED7AA"), ec="#1E293B")
    ax.text(72.6, 25.8, r"$W_s$", ha="right", va="center", fontsize=5.6, fontweight="bold", family="serif")
    ax.text(94.6, 25.8, r"$3W_c$", ha="left", va="center", fontsize=5.6, fontweight="bold", family="serif")
    arr(76.2, 30.7, 76.2, 28.2)
    arr(91.6, 30.7, 91.6, 28.2)

    # Left-side ResRefine produces F_fused; F_fused passes cleanly horizontally into Stage-4 Head!
    _draw_op(ax, 76.2, 20.6, "⊙", r=0.72, fc="#FFFFFF", ec="#5B21B6", fs=6.8)
    arr(76.2, 24.3, 76.2, 21.4)
    arr(89.2, 25.0, 77.0, 20.8)   # 3*W_c merges into AFF fusion (⊙/∑) -> NOT bypassing into Stg-4!

    _draw_3d_block(ax, 73.2, 15.0, 6.4, 2.6, d=0.40, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#854D0E",
                   label="ResRefine", fs=6.2, bold=True)
    arr(76.2, 19.8, 76.2, 18.1)

    _draw_feature_grid(ax, 74.0, 4.4, w=3.2, h=3.2, nx=4, ny=4, stack=3, dx=0.26, dy=0.22,
                       palette=("#BBF7D0", "#FEF08A", "#BFDBFE"), ec="#1E293B")
    ax.text(75.8, 3.6, r"$F_{\mathrm{fused}}$", ha="center", va="top", fontsize=6.4, fontweight="bold", family="serif")
    arr(76.2, 14.9, 76.2, 8.5)

    # F_fused -> Stage-4 FinalRefinementBlock -> (+) I_mir -> clamp -> Output Î!
    _draw_3d_block(ax, 88.2, 15.0, 6.6, 2.6, d=0.40, fc="#D1FAE5", top="#ECFDF5", side="#6EE7B7", ec="#059669",
                   label="Stg-4 Head", fs=6.2, bold=True)
    ax.plot([78.0, 84.5, 84.5], [6.0, 6.0, 16.3], color="#059669", lw=1.05, zorder=4)
    arr(84.5, 16.3, 88.0, 16.3, "#059669", lw=1.1)  # F_fused -> Stage-4 Head directly!

    _draw_op(ax, 91.6, 11.4, "+", r=0.78, fc="#ECFDF5", ec="#059669", fs=7.4)
    arr(91.6, 14.9, 91.6, 12.25, "#059669")
    ax.plot([92.4, 98.4, 98.4, 92.6], [20.2, 20.2, 11.4, 11.4], color="#1D4ED8", lw=0.95, ls="-.", zorder=4)
    arr(93.1, 11.4, 92.5, 11.4, "#1D4ED8")
    ax.text(98.2, 15.8, r"$+I_{\mathrm{mir}}$", ha="right", va="center", fontsize=6.0, fontweight="bold", color="#1D4ED8", family="serif")

    _draw_feature_grid(ax, 89.2, 4.4, w=3.2, h=3.2, nx=4, ny=4, stack=3, dx=0.26, dy=0.22,
                       palette=("#A7F3D0", "#FEF08A", "#93C5FD"), ec="#065F46")
    ax.text(91.0, 3.6, r"$\hat{I}=\mathrm{clamp}(0,1)$", ha="center", va="top", fontsize=6.0, fontweight="bold", color="#065F46", family="serif")
    arr(91.6, 10.55, 91.6, 8.5, "#059669")

    out_p = os.path.join(OUT_DIR, "fig03_submodules_verified.png")
    fig.savefig(out_p, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig03_submodules_verified.png (MacNet Fig.3 visual-first style)")


def fig03b_stage1_loss_macnet(cache):
    """MacNet-style detailed breakdown of Stage-1 IlluminationCurveEstimator & 5-Term HybridEnhancementLoss."""
    d = cache["22.png"]
    fig, ax = plt.subplots(figsize=(14.2, 6.2), dpi=280)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def grp(x, y, w, h, title, fc="#FFFFFF", ec="#334155", tc="#0F172A"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.20,rounding_size=0.60",
                                    fc=fc, ec=ec, lw=1.05, ls="--", zorder=1))
        ax.text(x + w * 0.5, y + h - 0.55, title, ha="center", va="top", fontsize=7.8,
                fontweight="bold", color=tc, family="serif", zorder=6)

    def arr(x1, y1, x2, y2, col="#1E293B", lw=0.95, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=5,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.20",
                                    color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

    # ── Panel (a): Stage-1 Recursive Dilated Backbone & Curve Solver (left 54 units) ──
    grp(1.0, 1.0, 54.5, 44.0,
        r"(a) Stage-1 Dilated Curve Estimator (4×DW-Res + SE r=4) & BT.601 Lock",
        fc="#FAFCF7", ec="#65A30D", tc="#365314")

    _draw_feature_grid(ax, 2.2, 34.4, w=3.0, h=3.0, nx=4, ny=4, stack=2, dx=0.24, dy=0.18,
                       palette=("#FEF08A", "#FED7AA"), ec="#9A3412")
    ax.text(3.8, 33.8, r"$I\ [0,1]$", ha="center", va="top", fontsize=5.8, fontweight="bold", family="serif")
    _draw_vert_pill(ax, 6.8, 33.8, 1.8, 4.2, "3×3", fc="#DCFCE7", ec="#15803D", fs=6.0)
    arr(5.7, 36.0, 6.7, 36.0, "#15803D")

    # 4 sequential DW-ResBlocks (d=1 -> d=2 -> d=4 -> d=1), each feeding concat (C) -> 1x1 Agg!
    bx_list = [(10.2, "DW d=1", "#DCFCE7", "#86EFAC"),
               (17.8, "DW d=2", "#FEF9C3", "#FDE047"),
               (25.4, "DW d=4", "#DBEAFE", "#93C5FD"),
               (33.0, "DW d=1", "#E0E7FF", "#A5B4FC")]
    prev_x = 8.7
    for idx_b, (bx, blbl, fc_b, side_b) in enumerate(bx_list):
        _draw_3d_block(ax, bx, 34.4, 5.4, 3.0, d=0.28, fc=fc_b, top="#FFFFFF", side=side_b, ec="#1E293B",
                       label=blbl + "\nPW+SE", fs=5.2, bold=True)
        arr(prev_x, 35.9, bx - 0.1, 35.9, "#15803D")
        # Tap downward into f1..f4 slice stack -> (C)
        _draw_feature_grid(ax, bx + 1.5, 29.2, w=1.7, h=1.7, nx=3, ny=3, stack=1, palette=(fc_b, "#FFFFFF"), ec="#475569")
        arr(bx + 2.7, 34.3, bx + 2.35, 31.1, "#475569", lw=0.8)
        arr(bx + 2.35, 29.1, 24.4, 26.8, "#15803D", lw=0.8)
        prev_x = bx + 5.75

    _draw_op(ax, 24.4, 26.0, "C", r=0.72, fc="#FEF9C3", ec="#92400E", fs=6.2)
    _draw_vert_pill(ax, 27.2, 23.9, 1.9, 4.2, "1×1 Agg", fc="#DCFCE7", ec="#15803D", fs=5.2)
    _draw_3d_block(ax, 30.8, 24.6, 3.2, 2.8, d=0.30, fc="#BBF7D0", top="#F0FDF4", side="#4ADE80", ec="#15803D",
                   label="F_sh\n32", fs=5.6, bold=True)
    arr(25.2, 26.0, 27.1, 26.0, "#15803D")
    arr(29.2, 26.0, 30.7, 26.0, "#15803D")

    # Inside dotted callout showing exact single DW-ResBlock + SE (r=4) internals
    ax.add_patch(FancyBboxPatch((39.8, 30.0), 14.4, 11.4, boxstyle="round,pad=0.14,rounding_size=0.4",
                                fc="#FFFFFF", ec="#86EFAC", lw=0.9, ls=":", zorder=2))
    ax.text(47.0, 41.0, "DW-Res + SE (r=4)", ha="center", va="top", fontsize=5.6, fontweight="bold", color="#14532D", family="serif")
    _draw_pill(ax, 40.6, 36.8, 6.2, 2.2, "DW3×3→PW1", fc="#F1F5F9", ec="#334155", fs=5.0)
    _draw_pill(ax, 47.6, 36.8, 5.8, 2.2, "PReLU→PW2", fc="#F1F5F9", ec="#334155", fs=5.0)
    _draw_pill(ax, 41.0, 32.0, 7.6, 2.4, "GAP→8→32→σ", fc="#FEF3C7", ec="#B45309", fs=5.0, bold=True)
    _draw_op(ax, 50.4, 33.2, "⊙", r=0.60, fc="#FFFFFF", ec="#0F172A", fs=6.2)
    _draw_op(ax, 52.6, 33.2, "+", r=0.60, fc="#EFF6FF", ec="#1D4ED8", fs=6.4)
    arr(46.9, 37.9, 47.5, 37.9, "#334155", lw=0.75)
    arr(50.5, 36.7, 50.4, 33.9, "#334155", lw=0.75)
    arr(48.7, 33.2, 49.7, 33.2, "#B45309", lw=0.75)
    arr(51.1, 33.2, 51.9, 33.2, "#15803D", lw=0.75)

    # Bottom dual heads: Illum L (left) + Curve A_{1..8} (center) -> 8 Recursive Quadratic Steps -> bc_head -> BT.601 -> I_illum & F_illum!
    _draw_3d_block(ax, 3.0, 17.6, 4.4, 2.8, d=0.28, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#A16207",
                   label="I-Head", fs=5.5, bold=True)
    L_st = (d["L"] - d["L"].min()) / max(d["L"].max() - d["L"].min(), 1e-6)
    ax_l4 = ax.inset_axes([0.088, 0.365, 0.046, 0.095])
    ax_l4.imshow(L_st, cmap="jet"); ax_l4.set_xticks([]); ax_l4.set_yticks([])
    for sp in ax_l4.spines.values(): sp.set_edgecolor("#B45309"); sp.set_linewidth(0.8)
    ax.text(11.4, 15.8, r"$L{\geq}10^{-4}$", ha="center", va="top", fontsize=5.2, fontweight="bold", family="serif")
    arr(32.4, 24.5, 5.2, 20.6, "#B45309", lw=0.9)
    arr(7.7, 19.0, 9.0, 19.0, "#B45309")

    _draw_op(ax, 16.4, 19.0, "C", r=0.64, fc="#FEF9C3", ec="#92400E", fs=5.8)
    _draw_vert_pill(ax, 18.4, 16.6, 1.8, 4.8, "Curve", fc="#FFEDD5", ec="#C2410C", fs=5.2)
    _draw_feature_grid(ax, 21.4, 17.4, w=2.2, h=2.2, nx=3, ny=3, stack=3, dx=0.26, dy=0.22,
                       palette=("#FED7AA", "#FDE68A", "#FECACA"), ec="#9A3412")
    ax.text(22.8, 16.8, r"$A_{1..8}\ (24)$", ha="center", va="top", fontsize=5.2, fontweight="bold", family="serif")
    arr(14.0, 19.0, 15.7, 19.0, "#B45309")
    arr(31.8, 24.5, 16.9, 19.6, "#15803D", lw=0.8)
    arr(17.1, 19.0, 18.3, 19.0, "#C2410C")
    arr(20.3, 19.0, 21.3, 19.0, "#C2410C")

    # Visual 8-step Quadratic Cascade: X_0 -> (X_1) -> ... -> (X_8)
    for step_idx, sx_q in enumerate([26.8, 30.8, 34.8]):
        lbl_q = [r"$X_1$", r"$X_k$", r"$X_8$"][step_idx]
        _draw_pill(ax, sx_q, 17.8, 2.8, 2.4, lbl_q, fc="#FFEDD5", ec="#C2410C", fs=5.6, bold=True)
        if step_idx > 0:
            arr(sx_q - 1.1, 19.0, sx_q - 0.1, 19.0, "#C2410C", ls="--" if step_idx == 1 else "-")
    arr(24.6, 18.8, 26.7, 19.0, "#C2410C")
    ax.text(32.2, 20.6, r"$X_k = X_{k-1} + A_k X(1-X)$", ha="center", va="bottom", fontsize=5.1, style="italic", color="#9A3412", family="serif")

    # Brightness-Color Head + BT.601 Luminance Preservation + feature_proj -> I_illum & F_illum (strict L->R clean flow!)
    _draw_3d_block(ax, 38.8, 17.6, 4.4, 2.8, d=0.28, fc="#FEF9C3", top="#FFFFFF", side="#FDE047", ec="#A16207",
                   label="bc_head", fs=5.3, bold=True)
    _draw_op(ax, 25.0, 11.4, "⊙", r=0.64, fc="#FFFFFF", ec="#92400E", fs=6.2)
    _draw_op(ax, 27.0, 11.4, "+", r=0.64, fc="#FFFFFF", ec="#92400E", fs=6.2)
    _draw_pill(ax, 2.4, 8.8, 9.2, 3.2, r"BT.601 $Y$" + "\n" + r"$0.30R{+}0.59G{+}0.11B$", fc="#FEF3C7", ec="#B45309", fs=4.8, bold=True)
    _draw_pill(ax, 12.8, 9.0, 9.2, 2.8, r"$I_{\mathrm{cp}}=I\cdot\frac{Y_b+\epsilon}{Y_I+\epsilon}$", fc="#FFFBEB", ec="#92400E", fs=5.1, bold=True)
    _draw_pill(ax, 29.0, 9.8, 9.0, 3.0, r"$(1{-}w_{\mathrm{cp}})X_b{+}w_{\mathrm{cp}}I_{\mathrm{cp}}$", fc="#DCFCE7", ec="#15803D", fs=4.9, bold=True)

    ax_ii4 = ax.inset_axes([0.382, 0.055, 0.048, 0.095])
    ax_ii4.imshow(np.clip(d["I_illum"], 0, 1)); ax_ii4.set_xticks([]); ax_ii4.set_yticks([])
    for sp in ax_ii4.spines.values(): sp.set_edgecolor("#15803D"); sp.set_linewidth(0.9)
    ax.text(41.4, 2.3, r"$I_{\mathrm{illum}}\ (3)$", ha="center", va="top", fontsize=5.2, fontweight="bold", family="serif")

    _draw_3d_block(ax, 46.8, 9.2, 6.2, 3.4, d=0.30, fc="#DCFCE7", top="#F0FDF4", side="#86EFAC", ec="#15803D",
                   label="feat_proj\n36→64", fs=5.4, bold=True)
    ax.text(50.0, 7.6, r"$F_{\mathrm{illum}}\ (64)$", ha="center", va="top", fontsize=5.5, fontweight="bold", color="#14532D", family="serif")

    arr(37.7, 19.0, 38.7, 19.0, "#B45309")
    arr(34.8, 17.7, 25.4, 12.1, "#C2410C", lw=0.8)
    ax.plot([40.6, 40.6, 27.0, 27.0], [17.5, 13.7, 13.7, 12.1], color="#A16207", lw=0.85, zorder=4)
    arr(27.0, 12.4, 27.0, 12.05, "#A16207", lw=0.85)
    arr(25.7, 11.4, 26.3, 11.4, "#92400E")
    arr(11.7, 10.4, 12.7, 10.4, "#B45309")
    arr(22.1, 10.0, 29.0, 10.4, "#15803D", lw=0.8)
    arr(27.7, 11.4, 28.9, 11.4, "#92400E")
    arr(38.1, 10.8, 39.8, 6.8, "#15803D")
    arr(44.2, 5.4, 46.7, 10.4, "#15803D")

    # ── Panel (b): 5-Term Composite Objective & Stage Weights (right 44 units) ──
    grp(57.0, 1.0, 44.0, 44.0,
        r"(b) 5-Term Loss Architecture (HybridEnhancementLoss) & Curriculum",
        fc="#FFFFFF", ec="#334155", tc="#0F172A")

    _draw_feature_grid(ax, 58.6, 36.8, w=3.0, h=3.0, nx=4, ny=4, stack=2, dx=0.24, dy=0.20,
                       palette=("#A7F3D0", "#FEF08A"), ec="#065F46")
    ax.text(60.2, 36.1, r"Pred $\hat{I}$", ha="center", va="top", fontsize=5.6, fontweight="bold", color="#065F46", family="serif")

    _draw_feature_grid(ax, 58.6, 15.2, w=3.0, h=3.0, nx=4, ny=4, stack=2, dx=0.24, dy=0.20,
                       palette=("#BFDBFE", "#FDE68A"), ec="#1E3A8A")
    ax.text(60.2, 14.5, r"Target $Y$", ha="center", va="top", fontsize=5.6, fontweight="bold", color="#1E3A8A", family="serif")

    # Five clean loss rows with roomy pills (zero clipping!)
    loss_rows = [
        (37.6, r"$\mathcal{L}_{\mathrm{L1}}$", "Pixel MAE", r"$|\hat{I}-Y|_1$", "#EFF6FF", "#1D4ED8", "1.0 → 1.0 → 1.5"),
        (31.2, r"$1{-}\mathrm{SSIM}$", "11×11 σ=1.5", r"$c_1,c_2$ Win", "#ECFEFF", "#0E7490", "0.25 → 0.35 → 0.50"),
        (24.8, r"$\mathcal{L}_{\mathrm{color}}$", "GrayW + Cos", r"$1-\cos(\hat{I},Y)$", "#FFFBEB", "#B45309", "0.10 → 0.15 → 0.00"),
        (18.4, r"$\mathcal{L}_{\mathrm{smooth}}$", "TV(L) + ∇A", r"$e^{-10|\nabla Y(I)|}$", "#F4FAEE", "#15803D", "0.05 → 0.50 → 0.10"),
    ]
    for ly, lsym, ldesc, lmath, lfc, lec, lsched in loss_rows:
        _draw_pill(ax, 64.4, ly, 7.6, 3.6, f"{lsym}\n{ldesc}", fc=lfc, ec=lec, fs=5.7, bold=True)
        _draw_pill(ax, 73.0, ly + 0.3, 6.8, 3.0, lmath, fc="#FFFFFF", ec="#94A3B8", fs=5.6)
        _draw_pill(ax, 80.8, ly + 0.3, 9.4, 3.0, lsched, fc="#F8FAFC", ec=lec, fs=5.5, bold=True)
        arr(62.2, 38.2 if ly > 28 else 16.8, 64.3, ly + 1.8, lec, lw=0.8)
        arr(72.1, ly + 1.8, 72.9, ly + 1.8, "#475569", lw=0.8)
        arr(79.9, ly + 1.8, 80.7, ly + 1.8, lec, lw=0.8)

    # Bottom highlight: Frozen VGG16 3-Tap Stacked Feature Pyramid ({3, 8, 15}) -> 0.05 in Stage 2!
    _draw_stacked_cards(ax, 64.6, 9.6, 4.8, 4.0, n=3, dx=0.28, dy=0.24, fc="#FCE7F3", side="#F9A8D4", ec="#BE185D",
                        label="VGG16\n{3,8,15}", fs=5.0)
    _draw_3d_block(ax, 72.6, 9.8, 7.2, 3.6, d=0.30, fc="#FDF2F8", top="#FFFFFF", side="#F9A8D4", ec="#BE185D",
                   label=r"$\frac{1}{3}\sum|\phi_\ell(\hat{I})-\phi_\ell(Y)|$", fs=5.1, bold=True)
    _draw_pill(ax, 80.8, 10.1, 9.4, 3.0, "0.00 → 0.05 → 0.00", fc="#FDF2F8", ec="#BE185D", fs=4.9, bold=True)
    arr(62.2, 16.6, 64.5, 11.6, "#BE185D", lw=0.85)
    arr(70.4, 11.6, 72.5, 11.6, "#BE185D")
    arr(80.1, 11.6, 80.7, 11.6, "#BE185D")

    # Right Sum & Backprop Curriculum Strip
    _draw_op(ax, 94.8, 24.8, "∑", r=0.86, fc="#FFFFFF", ec="#0F172A", fs=7.4)
    _draw_3d_block(ax, 92.4, 13.6, 6.2, 4.6, d=0.32, fc="#E0E7FF", top="#EEF2FF", side="#A5B4FC", ec="#3730A3",
                   label="AdamW\nAMP\n100+15+15", fs=5.2, bold=True)
    arr(90.3, 39.4, 94.6, 25.8, "#1D4ED8", lw=0.8)
    arr(90.3, 33.0, 94.2, 25.5, "#0E7490", lw=0.8)
    arr(90.3, 26.6, 93.8, 24.8, "#B45309", lw=0.8)
    arr(90.3, 20.2, 94.2, 24.0, "#15803D", lw=0.8)
    arr(90.3, 11.6, 94.6, 23.8, "#BE185D", lw=0.8)
    arr(94.8, 23.8, 94.8, 18.6, "#3730A3", lw=1.1)

    _draw_pill(ax, 60.4, 2.4, 38.6, 4.0,
               "Stg 1 (128², BS=4, 100ep) → Stg 2 (192², 1×4 Acc, +VGG, 15ep) → Stg 3 (w_col=0, 1.5 L1, 15ep)",
               fc="#F1F5F9", ec="#334155", fs=5.6, bold=True)

    out_p = os.path.join(OUT_DIR, "fig03b_stage1_loss_macnet.png")
    fig.savefig(out_p, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig03b_stage1_loss_macnet.png (MacNet Stage-1 & Loss architecture)")


def fig03c_mirnet_msrb_macnet():
    """MacNet-style detailed anatomy of MIRNet 3xRRG -> 2xMSRB 3-scale exchange and Binomial [1,2,1] Down/Upsample residual blocks."""
    fig, ax = plt.subplots(figsize=(14.2, 6.2), dpi=280)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def grp(x, y, w, h, title, fc="#FFFFFF", ec="#334155", tc="#0F172A"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.20,rounding_size=0.60",
                                    fc=fc, ec=ec, lw=1.05, ls="--", zorder=1))
        ax.text(x + w * 0.5, y + h - 0.55, title, ha="center", va="top", fontsize=7.8,
                fontweight="bold", color=tc, family="serif", zorder=6)

    def arr(x1, y1, x2, y2, col="#1E293B", lw=0.95, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=5,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.20",
                                    color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

    # ── Panel (a): MSRB 3-Scale Exchange Matrix & 3x RRG Outer Loop (left 61 units) ──
    grp(1.0, 1.0, 61.0, 44.0,
        r"(a) MIRNet Multi-Scale Residual Block (MSRB, w=2) & 3×RRG Hierarchy",
        fc="#F8FAFC", ec="#2563EB", tc="#1E3A8A")

    # Top RRG Macro Banner showing FirstConv -> RRG1 -> RRG2 -> RRG3 -> FinalConv + x_pad
    ax.add_patch(FancyBboxPatch((2.6, 34.4), 57.8, 7.6, boxstyle="round,pad=0.14,rounding_size=0.45",
                                fc="#FFFFFF", ec="#93C5FD", lw=0.9, ls=":", zorder=2))
    ax.text(31.5, 41.6, "Stage-2 Outer Topology: 3 × RRG (Each: MSRB₁ → MSRB₂ → Conv 3×3 + Residual Skip)",
            ha="center", va="top", fontsize=5.8, fontweight="bold", color="#1D4ED8", family="serif")
    _draw_vert_pill(ax, 3.6, 35.2, 1.8, 4.4, "3×3", fc="#E2E8F0", ec="#334155", fs=5.8)
    _draw_stacked_cards(ax, 7.4, 35.6, 6.2, 3.0, n=2, dx=0.22, dy=0.18, fc="#DBEAFE", side="#93C5FD", ec="#1D4ED8", label="RRG 1", fs=5.8)
    _draw_stacked_cards(ax, 16.4, 35.6, 6.2, 3.0, n=2, dx=0.22, dy=0.18, fc="#DBEAFE", side="#93C5FD", ec="#1D4ED8", label="RRG 2", fs=5.8)
    _draw_stacked_cards(ax, 25.4, 35.6, 6.2, 3.0, n=2, dx=0.22, dy=0.18, fc="#DBEAFE", side="#93C5FD", ec="#1D4ED8", label="RRG 3", fs=5.8)
    _draw_pill(ax, 34.8, 35.8, 9.2, 2.8, "MSRB→MSRB→3×3\n(+ Inner Skip)", fc="#EFF6FF", ec="#1D4ED8", fs=5.0, bold=True)
    _draw_vert_pill(ax, 46.2, 35.2, 1.8, 4.4, "3×3", fc="#E2E8F0", ec="#334155", fs=5.8)
    _draw_op(ax, 50.4, 37.4, "+", r=0.68, fc="#EFF6FF", ec="#1D4ED8", fs=7.0)
    _draw_pill(ax, 52.8, 35.8, 6.4, 2.8, r"$I_{\mathrm{mir}}, F_{\mathrm{mir}}$", fc="#DBEAFE", ec="#1E3A8A", fs=5.8, bold=True)
    arr(5.5, 37.4, 7.3, 37.4, "#1D4ED8")
    arr(14.1, 37.4, 16.3, 37.4, "#1D4ED8")
    arr(23.1, 37.4, 25.3, 37.4, "#1D4ED8")
    arr(32.1, 37.4, 34.7, 37.4, "#1D4ED8")
    arr(44.1, 37.4, 46.1, 37.4, "#1D4ED8")
    arr(48.1, 37.4, 49.6, 37.4, "#1D4ED8")
    arr(51.2, 37.4, 52.7, 37.4, "#1D4ED8")
    ax.plot([2.8, 2.8, 50.4, 50.4], [37.4, 40.2, 40.2, 38.2], color="#1D4ED8", lw=0.85, ls="-.", zorder=4)
    arr(50.4, 38.6, 50.4, 38.15, "#1D4ED8")

    # MSRB Pyramid Streams (Exact sequential init step + 3x3 cross-scale SKFF + shared DAU2 + last_up!)
    # 3 Tracks y = 26.8 (64ch HxW), 16.4 (128ch H/2xW/2), 6.2 (256ch H/4xW/4)
    tracks = [
        (26.6, r"$H{\times}W{\times}64$", 3.1, 4, ("#BFDBFE", "#BBF7D0"), "#1D4ED8", "64"),
        (16.0, r"$\frac{H}{2}{\times}\frac{W}{2}{\times}128$", 2.5, 3, ("#93C5FD", "#FEF08A"), "#1D4ED8", "128"),
        (5.6,  r"$\frac{H}{4}{\times}\frac{W}{4}{\times}256$", 2.0, 2, ("#60A5FA", "#FDE68A"), "#1E3A8A", "256"),
    ]
    for idx_t, (ty, tlbl, gsz, gnx, gpal, tec, chlbl) in enumerate(tracks):
        _draw_feature_grid(ax, 2.4, ty, w=gsz, h=gsz, nx=gnx, ny=gnx, stack=2, dx=0.22, dy=0.18, palette=gpal, ec=tec)
        ax.text(2.4 + gsz * 0.5, ty - 0.45, tlbl, ha="center", va="top", fontsize=5.1, fontweight="bold", color=tec, family="serif")
        if idx_t > 0:
            _draw_pill(ax, 7.6, ty + 0.5, 3.8, 1.8, "↓2", fc="#E0F2FE", ec="#0284C7", fs=5.2, bold=True)
            arr(12.8 if idx_t == 2 else 6.1, tracks[idx_t - 1][0] + 0.6, 9.5, ty + 2.4, "#0284C7", lw=0.9)
            arr(11.5, ty + 1.4, 12.6, ty + 1.4, "#0284C7")
        else:
            arr(6.0, ty + 1.5, 12.6, ty + 1.5, "#1D4ED8")

        # Shared DAU pass 1
        _draw_3d_block(ax, 12.8, ty + 0.2, 4.8, 2.6, d=0.30, fc="#DBEAFE", top="#EFF6FF", side="#93C5FD", ec=tec,
                       label=f"DAU₀({chlbl})", fs=5.3, bold=True)
        # 3-Scale SKFF Exchange Cube
        _draw_3d_block(ax, 26.2, ty + 0.2, 4.4, 2.6, d=0.28, fc="#FCE7F3", top="#FDF2F8", side="#F9A8D4", ec="#BE185D",
                       label=f"SKFF[{idx_t}]", fs=5.2, bold=True)
        # Shared DAU pass 2 (same weights w=2)
        _draw_3d_block(ax, 34.0, ty + 0.2, 4.8, 2.6, d=0.30, fc="#DBEAFE", top="#EFF6FF", side="#93C5FD", ec=tec,
                       label=f"DAU₁*({chlbl})", fs=5.2)
        arr(18.0, ty + 1.5, 26.1, ty + 1.5, tec)
        arr(31.0, ty + 1.5, 33.9, ty + 1.5, "#BE185D")

    # Cross-Scale Exchange Rays (from DAU_0 outputs at x=19..25 into ALL 3 SKFF[j] at x=26.1!)
    for src_y in (28.0, 17.4, 7.0):
        for dst_y in (28.0, 17.4, 7.0):
            if abs(src_y - dst_y) > 1.0:
                arr(20.6, src_y, 26.0, dst_y, "#BE185D" if src_y < dst_y else "#0284C7", lw=0.75, ls=":")
    ax.text(22.4, 23.0, "Up/Down\nExchange", ha="center", va="center", fontsize=4.9, style="italic", color="#475569", family="serif",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.92), zorder=6)

    # Last_up upsamplers -> Final SKFF[0] -> Conv 3x3 -> (+) MSRB outer skip!
    _draw_pill(ax, 40.6, 16.4, 4.2, 2.0, "Bilin ↑2", fc="#E0F2FE", ec="#0284C7", fs=5.1, bold=True)
    _draw_pill(ax, 40.6, 6.0, 4.2, 2.0, "Bilin ↑4", fc="#E0F2FE", ec="#0284C7", fs=5.1, bold=True)
    _draw_stacked_cards(ax, 46.8, 26.2, 4.2, 2.8, n=3, dx=0.22, dy=0.18, fc="#FCE7F3", side="#F9A8D4", ec="#BE185D",
                        label="SKFF₀", fs=5.3)
    _draw_vert_pill(ax, 53.0, 25.4, 1.7, 4.2, "3×3", fc="#E2E8F0", ec="#334155", fs=5.8)
    _draw_op(ax, 56.6, 27.6, "+", r=0.68, fc="#EFF6FF", ec="#1D4ED8", fs=7.0)
    _draw_feature_grid(ax, 58.2, 26.0, w=2.6, h=2.6, nx=4, ny=4, stack=2, dx=0.20, dy=0.16, palette=("#BBF7D0", "#BFDBFE"), ec="#1D4ED8")

    arr(39.1, 28.0, 46.6, 28.0, "#1D4ED8")
    arr(39.1, 17.4, 40.5, 17.4, "#0284C7")
    arr(44.9, 17.8, 46.7, 27.2, "#0284C7", lw=0.9)
    arr(39.1, 7.0, 40.5, 7.0, "#0284C7")
    arr(44.9, 7.4, 46.7, 26.6, "#0284C7", lw=0.9)
    arr(51.6, 27.6, 52.9, 27.6, "#BE185D")
    arr(54.8, 27.6, 55.85, 27.6, "#1E293B")
    arr(57.3, 27.6, 58.1, 27.6, "#1D4ED8")
    ax.plot([4.2, 4.2, 56.6, 56.6], [30.2, 32.6, 32.6, 28.4], color="#1D4ED8", lw=0.9, ls="--", zorder=4)
    arr(56.6, 28.8, 56.6, 28.35, "#1D4ED8")

    # ── Panel (b): Binomial [1,2,1] Anti-Aliased DownSample & Bilinear Upsample (right 37 units) ──
    grp(63.4, 1.0, 37.6, 44.0,
        r"(b) Anti-Aliased DownSample [1,2,1] & Upsample Blocks",
        fc="#FFFFFF", ec="#334155", tc="#0F172A")

    # Top Sub-box: 3x3 Pascal Binomial Filter Matrix Stencil!
    ax.add_patch(FancyBboxPatch((64.8, 32.8), 34.8, 8.8, boxstyle="round,pad=0.14,rounding_size=0.45",
                                fc="#F0F9FF", ec="#0284C7", lw=0.95, zorder=2))
    ax.text(82.2, 41.2, "Binomial Anti-Alias Blur Kernel (antialias_downsample.py, s=2)",
            ha="center", va="top", fontsize=5.6, fontweight="bold", color="#0369A1", family="serif")
    # Draw literal 3x3 weighted matrix grid!
    kern = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    kx0, ky0, ksz = 66.2, 34.0, 1.8
    for r_k in range(3):
        for c_k in range(3):
            v = kern[r_k][c_k]
            fc_k = "#0284C7" if v == 4 else ("#7DD3FC" if v == 2 else "#E0F2FE")
            tc_k = "#FFFFFF" if v == 4 else "#0F172A"
            ax.add_patch(patches.Rectangle((kx0 + c_k * ksz, ky0 + (2 - r_k) * ksz), ksz, ksz,
                                           fc=fc_k, ec="#0369A1", lw=0.75, zorder=3))
            ax.text(kx0 + (c_k + 0.5) * ksz, ky0 + (2 - r_k + 0.5) * ksz, str(v),
                    ha="center", va="center", fontsize=6.4, fontweight="bold", color=tc_k, family="serif", zorder=4)
    ax.text(72.6, 36.7, r"$\times\frac{1}{16}$", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#0369A1")
    _draw_pill(ax, 76.6, 35.0, 10.6, 3.4, "ReflectPad2d\n(groups = C)", fc="#FFFFFF", ec="#0284C7", fs=5.2, bold=True)
    _draw_pill(ax, 88.6, 35.0, 10.0, 3.4, "Conv2d(s=2)\nC → C @ H/2", fc="#E0F2FE", ec="#0369A1", fs=5.2, bold=True)
    arr(75.0, 36.7, 76.5, 36.7, "#0369A1")
    arr(87.3, 36.7, 88.5, 36.7, "#0369A1")

    # Middle Sub-box: DownSampleBlock Dual Residual Branches (H,W,C -> H/2,W/2,2C)
    ax.add_patch(FancyBboxPatch((64.8, 17.6), 34.8, 13.8, boxstyle="round,pad=0.14,rounding_size=0.45",
                                fc="#FFFBEB", ec="#D97706", lw=0.95, zorder=2))
    ax.text(82.2, 31.0, r"DownSampleBlock ($H{\times}W{\times}C \rightarrow \frac{H}{2}{\times}\frac{W}{2}{\times}2C$)",
            ha="center", va="top", fontsize=5.8, fontweight="bold", color="#9A3412", family="serif")
    # Main top path: 1x1 -> 3x3 -> Binom Down -> 1x1(2C)
    _draw_feature_grid(ax, 65.6, 22.8, w=2.3, h=2.3, nx=3, ny=3, stack=2, dx=0.18, dy=0.14, palette=("#FEF08A", "#BFDBFE"), ec="#9A3412")
    _draw_vert_pill(ax, 69.5, 23.4, 1.6, 4.2, "1×1", fc="#FFFFFF", ec="#B45309", fs=5.3)
    _draw_vert_pill(ax, 71.9, 23.4, 1.6, 4.2, "3×3", fc="#FFFFFF", ec="#B45309", fs=5.3)
    _draw_pill(ax, 74.6, 24.4, 5.2, 2.2, "Binom ↓2", fc="#E0F2FE", ec="#0284C7", fs=5.1, bold=True)
    _draw_vert_pill(ax, 81.0, 23.4, 1.6, 4.2, "2C", fc="#FEF3C7", ec="#B45309", fs=5.3)
    # Shortcut bottom path: Binom Down -> 1x1(2C) -> (+)
    _draw_pill(ax, 72.2, 19.0, 5.4, 2.2, "Binom ↓2", fc="#E0F2FE", ec="#0284C7", fs=5.1, bold=True)
    _draw_vert_pill(ax, 79.2, 18.2, 1.6, 3.6, "2C", fc="#FEF3C7", ec="#B45309", fs=5.3)
    _draw_op(ax, 86.2, 23.8, "+", r=0.68, fc="#FFFFFF", ec="#B45309", fs=7.0)
    _draw_feature_grid(ax, 89.2, 22.2, w=1.9, h=1.9, nx=2, ny=2, stack=3, dx=0.20, dy=0.16, palette=("#FED7AA", "#93C5FD", "#FDE68A"), ec="#9A3412")
    ax.text(95.2, 23.4, r"$\frac{H}{2}{\times}\frac{W}{2}{\times}2C$", ha="center", va="center", fontsize=5.3, fontweight="bold", family="serif")

    arr(68.2, 25.0, 69.5, 25.5, "#B45309")
    arr(71.2, 25.5, 71.9, 25.5, "#B45309")
    arr(73.6, 25.5, 74.5, 25.5, "#0284C7")
    arr(79.9, 25.5, 80.9, 25.5, "#B45309")
    arr(82.7, 25.5, 85.5, 24.1, "#B45309")
    arr(68.2, 23.2, 72.1, 20.1, "#0284C7", lw=0.85)
    arr(77.7, 20.1, 79.1, 20.1, "#B45309", lw=0.85)
    arr(80.9, 20.1, 85.6, 23.3, "#B45309", lw=0.85)
    arr(87.0, 23.8, 89.0, 23.5, "#9A3412")

    # Bottom Sub-box: UpsampleBlock Dual Residual Branches (H,W,C -> 2H,2W,C/2)
    ax.add_patch(FancyBboxPatch((64.8, 2.2), 34.8, 14.0, boxstyle="round,pad=0.14,rounding_size=0.45",
                                fc="#F4FAEE", ec="#15803D", lw=0.95, zorder=2))
    ax.text(82.2, 15.8, r"UpsampleBlock ($H{\times}W{\times}C \rightarrow 2H{\times}2W{\times}\frac{C}{2}$)",
            ha="center", va="top", fontsize=5.8, fontweight="bold", color="#14532D", family="serif")
    _draw_feature_grid(ax, 65.6, 7.2, w=1.9, h=1.9, nx=2, ny=2, stack=3, dx=0.18, dy=0.14, palette=("#BFDBFE", "#BBF7D0", "#FDE68A"), ec="#14532D")
    _draw_vert_pill(ax, 69.3, 8.0, 1.6, 4.2, "1×1", fc="#FFFFFF", ec="#15803D", fs=5.3)
    _draw_vert_pill(ax, 71.7, 8.0, 1.6, 4.2, "3×3", fc="#FFFFFF", ec="#15803D", fs=5.3)
    _draw_pill(ax, 74.4, 9.0, 5.2, 2.2, "Bilin ↑2", fc="#DCFCE7", ec="#15803D", fs=5.1, bold=True)
    _draw_vert_pill(ax, 80.8, 8.0, 1.6, 4.2, "C/2", fc="#DCFCE7", ec="#15803D", fs=5.2)
    _draw_pill(ax, 72.0, 3.4, 5.4, 2.2, "Bilin ↑2", fc="#DCFCE7", ec="#15803D", fs=5.1, bold=True)
    _draw_vert_pill(ax, 79.0, 2.7, 1.6, 3.6, "C/2", fc="#DCFCE7", ec="#15803D", fs=5.2)
    _draw_op(ax, 86.0, 8.4, "+", r=0.68, fc="#FFFFFF", ec="#15803D", fs=7.0)
    _draw_feature_grid(ax, 88.8, 6.8, w=2.4, h=2.4, nx=3, ny=3, stack=2, dx=0.18, dy=0.14, palette=("#BBF7D0", "#DBEAFE"), ec="#14532D")
    ax.text(95.4, 8.0, r"$2H{\times}2W{\times}\frac{C}{2}$", ha="center", va="center", fontsize=5.3, fontweight="bold", family="serif")

    arr(68.0, 9.4, 69.3, 10.0, "#15803D")
    arr(71.0, 10.0, 71.7, 10.0, "#15803D")
    arr(73.4, 10.0, 74.3, 10.0, "#15803D")
    arr(79.7, 10.0, 80.7, 10.0, "#15803D")
    arr(82.5, 10.0, 85.3, 8.7, "#15803D")
    arr(68.0, 7.6, 71.9, 4.5, "#15803D", lw=0.85)
    arr(77.5, 4.5, 78.9, 4.5, "#15803D", lw=0.85)
    arr(80.7, 4.5, 85.4, 7.9, "#15803D", lw=0.85)
    arr(86.8, 8.4, 88.6, 8.1, "#14532D")

    out_p = os.path.join(OUT_DIR, "fig03c_mirnet_msrb_macnet.png")
    fig.savefig(out_p, dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig03c_mirnet_msrb_macnet.png (MacNet MSRB & Binomial architecture)")


def fig04_curve_jacobian_compute():
    """4-panel analytical & measured complexity figure (Curve, Jacobian, GMACs/VRAM, AFF Weights)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 6.2), dpi=260)
    plt.subplots_adjust(hspace=0.36, wspace=0.26)

    # (a) Iterative Quadratic Mapping X_k across k=0..8
    ax = axes[0, 0]
    x0 = np.linspace(0, 1, 250)
    for a, col in [(-0.6, "#64748B"), (0.0, "#0F172A"), (0.4, "#0EA5E9"), (0.8, "#F59E0B"), (1.0, "#E11D48")]:
        xk = x0.copy()
        for _ in range(8):
            xk = xk + a * xk * (1.0 - xk)
        ax.plot(x0, xk, color=col, lw=1.7, ls="--" if a == 0 else "-", label=f"$A_k={a:+.1f}$")
    ax.set_title("(a) 8-Step Recursive Quadratic Tone Curves ($X_8$)", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Normalized Input Intensity $X_0$", fontsize=8.0)
    ax.set_ylabel("Mapped Intensity $X_8$", fontsize=8.0)
    ax.legend(fontsize=7.0, ncol=2, loc="lower right")
    ax.grid(True, ls=":", alpha=0.45)
    ax.tick_params(labelsize=7.5)

    # (b) Per-step Jacobian & Sensitivity
    ax = axes[0, 1]
    for a, col in [(-1.0, "#475569"), (-0.5, "#0284C7"), (0.5, "#D97706"), (1.0, "#E11D48")]:
        jac = 1.0 + a * (1.0 - 2.0 * x0)
        ax.plot(x0, jac, color=col, lw=1.6, label=rf"$\partial X_k/\partial X_{{k-1}}\ (A={a:+.1f})$")
    sens = x0 * (1.0 - x0)
    ax.plot(x0, sens * 4.0, color="#16A34A", lw=1.8, ls="-.", label=r"$4\cdot\partial X_k/\partial A_k$ (scaled)")
    ax.axhspan(0, 2, color="#EFF6FF", alpha=0.35, zorder=0)
    ax.set_title(r"(b) Bounded Single-Step Jacobian $\in [0, 2]$ & Sensitivity", fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Current Intensity $X_{k-1}$", fontsize=8.0)
    ax.set_ylabel("Derivative Magnitude", fontsize=8.0)
    ax.set_ylim(-0.08, 2.15)
    ax.legend(fontsize=6.6, loc="upper right", ncol=2)
    ax.grid(True, ls=":", alpha=0.45)
    ax.tick_params(labelsize=7.5)

    # (c) Stage-wise GMACs (600x400) & VRAM footprint
    ax = axes[1, 0]
    stages = ["Stage 1\n(Curve)", "Stage 2\n(MIRNet)", "Stage 3\n(AFF)", "Stage 4\n(Refine)"]
    gmacs = [17.061, 1755.746, 43.384, 18.109]
    cols = ["#F59E0B", "#2563EB", "#7C3AED", "#10B981"]
    bars = ax.bar(stages, gmacs, color=cols, width=0.52, edgecolor="#1E293B", lw=0.7)
    ax.set_yscale("log")
    ax.set_ylim(5, 6500)
    for b, g in zip(bars, gmacs):
        pct = g / sum(gmacs) * 100.0
        ax.text(b.get_x() + b.get_width() / 2, g * 1.18, f"{g:.1f}\n({pct:.2f}%)",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_title("(c) Stage-Wise Compute at 600×400 (Total: 1,834.30 GMACs)", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("GMACs (Log Scale)", fontsize=8.0)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.tick_params(labelsize=7.5)
    ax.text(0.03, 0.87, "Peak VRAM @ 600×400 (Isolated):\nFP32: 1,236.0 MB | FP16 AMP: 957.4 MB",
            transform=ax.transAxes, fontsize=7.0, bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#94A3B8"))

    # (d) Learned AFF Spatial & Channel Branch Weights across eval15 (Clean D_130ep)
    ax = axes[1, 1]
    branches = ["Raw Input ($F_{orig}$)", "MIRNet ($F_{mir}$)", "Illum. ($F_{illum}$)"]
    comp_path = os.path.join(ROOT, "experiments", "eval_results", "comprehensive_eval.json")
    with open(comp_path, "r", encoding="utf-8") as f:
        _c_ev = json.load(f)["D_130ep_clean"]["splits"]["eval15"]["summary"]
    ws_m = _c_ev["Ws_mean"]
    wc_m = _c_ev["Wc_mean"]
    gamma_d = _c_ev["gamma"]
    x_idx = np.arange(3)
    w = 0.34
    b1 = ax.bar(x_idx - w / 2, ws_m, width=w, color="#6366F1", edgecolor="#1E293B", lw=0.7, label="Spatial Gate $W_s$")
    b2 = ax.bar(x_idx + w / 2, wc_m, width=w, color="#EC4899", edgecolor="#1E293B", lw=0.7, label="Channel Gate $W_c$")
    for bar, v in list(zip(b1, ws_m)) + list(zip(b2, wc_m)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axhline(1 / 3, color="#64748B", ls="--", lw=1.0, label="Uniform Init (0.333)")
    ax.set_xticks(x_idx); ax.set_xticklabels(branches, fontsize=7.8)
    ax.set_ylim(0.20, 0.44)
    ax.set_ylabel("Mean Simplex Weight", fontsize=8.0)
    ax.set_title(rf"(d) Clean D AFF Weights on LOL eval15 ($\gamma={gamma_d:.4f}$)", fontsize=9.0, fontweight="bold")
    ax.legend(fontsize=6.8, loc="upper left")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.tick_params(labelsize=7.5)

    out_p = os.path.join(OUT_DIR, "fig04_curve_jacobian_compute.png")
    fig.savefig(out_p, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig04_curve_jacobian_compute.png")


def fig05_training_130ep_all():
    """Complete 130-epoch 3-stage trajectory: clean val35-selected B vs D + legacy eval15 + D loss terms."""
    df_a = pd.read_csv(os.path.join(ROOT, "experiments/config_A/training_history.csv"))
    df_s1 = pd.read_csv(os.path.join(ROOT, "experiments/config_D/training_history.csv"))
    df_s2 = pd.read_csv(os.path.join(ROOT, "experiments/config_D_finetune/training_history.csv"))
    df_s3 = pd.read_csv(os.path.join(ROOT, "experiments/config_D_stage3/training_history.csv"))

    def _load_3stage(prefix: str) -> pd.DataFrame:
        p1 = pd.read_csv(os.path.join(ROOT, f"experiments/{prefix}_stage1/training_history.csv")).copy()
        p2 = pd.read_csv(os.path.join(ROOT, f"experiments/{prefix}_stage2/training_history.csv")).copy()
        p3 = pd.read_csv(os.path.join(ROOT, f"experiments/{prefix}/training_history.csv")).copy()
        p1["ep_global"] = p1["epoch"]
        p2["ep_global"] = p2["epoch"] + 100
        p3["ep_global"] = p3["epoch"] + 115
        return pd.concat([p1, p2, p3], ignore_index=True)

    df_s2 = df_s2.copy(); df_s2["ep_global"] = df_s2["epoch"] + 100
    df_s3 = df_s3.copy(); df_s3["ep_global"] = df_s3["epoch"] + 115
    df_s1 = df_s1.copy(); df_s1["ep_global"] = df_s1["epoch"]
    df_full = pd.concat([df_s1, df_s2, df_s3], ignore_index=True)

    df_bc = _load_3stage("clean_B_130ep")
    df_dc = _load_3stage("clean_D_130ep")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), dpi=260)
    plt.subplots_adjust(wspace=0.25)

    # Panel 1: PSNR
    ax = axes[0]
    ax.plot(df_a["epoch"], df_a["val_psnr"], color="#F59E0B", ls="--", lw=1.2, label="Config A Val (20 ep)")
    ax.plot(df_bc["ep_global"], df_bc["val_psnr"], color="#0D9488", lw=1.4, alpha=0.88, label="Clean B Val (val35)")
    ax.plot(df_dc["ep_global"], df_dc["val_psnr"], color="#1D4ED8", lw=1.7, label="Clean D Val (val35)")
    ax.plot(df_full["ep_global"], df_full["val_psnr"], color="#EF4444", ls=":", lw=1.3, alpha=0.85, label="Legacy D Val (eval15)")
    for b in [100.5, 115.5]:
        ax.axvline(b, color="#334155", ls=":", lw=1.1)
    ax.text(50, 22.85, "Stage 1 (128×128)", ha="center", fontsize=6.6, color="#334155")
    ax.text(108, 22.90, "Stg 2", ha="center", fontsize=6.2, color="#334155")
    ax.text(123, 23.10, "Stg 3", ha="center", fontsize=6.2, color="#065F46", fontweight="bold")
    ax.set_ylim(16.6, 23.5)
    ax.set_title("(a) 130-Epoch Validation PSNR (dB)", fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Global Epoch", fontsize=7.8); ax.set_ylabel("PSNR (dB)", fontsize=7.8)
    ax.legend(fontsize=6.1, loc="lower right"); ax.grid(True, ls=":", alpha=0.4); ax.tick_params(labelsize=7.2)

    # Panel 2: SSIM
    ax = axes[1]
    ax.plot(df_a["epoch"], df_a["val_ssim"], color="#F59E0B", ls="--", lw=1.2, label="Config A Val")
    ax.plot(df_bc["ep_global"], df_bc["val_ssim"], color="#0D9488", lw=1.4, alpha=0.88, label="Clean B Val (val35)")
    ax.plot(df_dc["ep_global"], df_dc["val_ssim"], color="#1D4ED8", lw=1.7, label="Clean D Val (val35)")
    ax.plot(df_full["ep_global"], df_full["val_ssim"], color="#EF4444", ls=":", lw=1.3, alpha=0.85, label="Legacy D Val (eval15)")
    for b in [100.5, 115.5]:
        ax.axvline(b, color="#334155", ls=":", lw=1.1)
    ax.set_ylim(0.54, 0.90)
    ax.set_title("(b) 130-Epoch Validation SSIM", fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Global Epoch", fontsize=7.8); ax.set_ylabel("SSIM", fontsize=7.8)
    ax.legend(fontsize=6.1, loc="lower right"); ax.grid(True, ls=":", alpha=0.4); ax.tick_params(labelsize=7.2)

    # Panel 3: Component Losses across Stage 1–3 (Clean D)
    ax = axes[2]
    ax.plot(df_dc["ep_global"], df_dc["train_l1"], color="#2563EB", lw=1.4, label="L1 Loss")
    ax.plot(df_dc["ep_global"], df_dc["train_ssim_loss"], color="#7C3AED", lw=1.4, label="1 - SSIM")
    ax.plot(df_dc["ep_global"], df_dc["train_color"], color="#D97706", lw=1.4, label="Color Loss")
    ax.plot(df_dc["ep_global"], df_dc["train_perceptual"], color="#E11D48", lw=1.5, label="VGG16 Loss (Stg 2)")
    for b in [100.5, 115.5]:
        ax.axvline(b, color="#334155", ls=":", lw=1.1)
    ax.set_title("(c) Clean D Training Loss Across Stages", fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Global Epoch", fontsize=7.8); ax.set_ylabel("Unweighted Term Value", fontsize=7.8)
    ax.legend(fontsize=6.3, loc="upper right"); ax.grid(True, ls=":", alpha=0.4); ax.tick_params(labelsize=7.2)

    out_p = os.path.join(OUT_DIR, "fig05_training_130ep_all.png")
    fig.savefig(out_p, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig05_training_130ep_all.png")


def fig06_benchmark_and_perceptual():
    """Complete 13-method benchmark chart + richer FR perceptual metrics (MS-SSIM, FSIM, VIF, GMSD, LPIPS)."""
    fig = plt.figure(figsize=(13.2, 4.8), dpi=260)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.34)

    methods = [
        ("Raw Input (eval15)", 7.7733, 0.1914, "#94A3B8"),
        ("Zero-DCE", 14.86, 0.5590, "#A78BFA"),
        ("Zero-DCE++", 14.86, 0.5500, "#C4B5FD"),
        ("RetinexNet", 16.77, 0.5600, "#78716C"),
        ("EnlightenGAN", 17.48, 0.6510, "#64748B"),
        ("KinD", 17.65, 0.7750, "#10B981"),
        ("URetinex-Net", 21.33, 0.8350, "#0EA5E9"),
        ("Restormer", 22.37, 0.8160, "#F59E0B"),
        ("MIRNet (Orig.)", 24.14, 0.8300, "#3B82F6"),
        ("LLFormer", 23.65, 0.8160, "#FB923C"),
        ("SNR-Net", 24.61, 0.8420, "#14B8A6"),
        ("Retinexformer", 25.16, 0.8450, "#6366F1"),
        ("Clean B (130ep)", 21.1843, 0.8287, "#0D9488"),
        ("Clean D (Ours)", 21.4130, 0.8341, "#E11D48"),
    ]
    names = [m[0] for m in methods]
    psnrs = [m[1] for m in methods]
    ssims = [m[2] for m in methods]
    cols = [m[3] for m in methods]
    y_pos = np.arange(len(methods))

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.barh(y_pos, psnrs, color=cols, edgecolor="#1E293B", lw=0.55, height=0.72)
    ax0.set_yticks(y_pos); ax0.set_yticklabels(names, fontsize=7.0)
    for i, v in enumerate(psnrs):
        ax0.text(v + 0.3, i, f"{v:.2f}", va="center", fontsize=6.6, fontweight="bold" if i == len(methods) - 1 else "normal")
    ax0.set_xlim(0, 29.0)
    ax0.set_title("(a) LOL eval15 PSNR (dB) ↑", fontsize=8.6, fontweight="bold")
    ax0.set_xlabel("PSNR (dB)", fontsize=7.8); ax0.grid(axis="x", ls=":", alpha=0.4); ax0.tick_params(labelsize=7.0)

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.barh(y_pos, ssims, color=cols, edgecolor="#1E293B", lw=0.55, height=0.72)
    ax1.set_yticks(y_pos); ax1.set_yticklabels([])
    for i, v in enumerate(ssims):
        ax1.text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=6.6, fontweight="bold" if i == len(methods) - 1 else "normal")
    ax1.set_xlim(0, 1.03)
    ax1.set_title("(b) LOL eval15 SSIM ↑", fontsize=8.6, fontweight="bold")
    ax1.set_xlabel("SSIM", fontsize=7.8); ax1.grid(axis="x", ls=":", alpha=0.4); ax1.tick_params(labelsize=7.0)

    # Panel (c): Multi-Metric FR Perceptual Evaluation (verified from eval_deep_metrics.py!)
    ax2 = fig.add_subplot(gs[0, 2])
    metrics = ["MS-SSIM↑", "FSIM↑", "VIF↑", "1−GMSD↑", "1−LPIPS↑"]
    raw_v = [0.5014, 0.7078, 0.2414, 1.0 - 0.2249, 1.0 - 0.5596]
    cfgA_v = [0.8762, 0.9122, 0.4176, 1.0 - 0.1025, 1.0 - 0.3321]
    cfgD_v = [0.9411, 0.9557, 0.5506, 1.0 - 0.0502, 1.0 - 0.1433]
    xm = np.arange(len(metrics))
    bw = 0.25
    ax2.bar(xm - bw, raw_v, width=bw, color="#94A3B8", edgecolor="#1E293B", lw=0.55, label="Raw Input")
    ax2.bar(xm, cfgA_v, width=bw, color="#F59E0B", edgecolor="#1E293B", lw=0.55, label="Config A (Curve)")
    bD = ax2.bar(xm + bw, cfgD_v, width=bw, color="#E11D48", edgecolor="#1E293B", lw=0.55, label="HybridMIRNet (Ours)")
    for b, v in zip(bD, cfgD_v):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#9F1239")
    ax2.set_xticks(xm); ax2.set_xticklabels(metrics, fontsize=6.8, rotation=15)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("(c) Perceptual Metrics (eval15, p≤6.1e-5)", fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("Normalized Score (Higher Better)", fontsize=7.5)
    ax2.legend(fontsize=6.5, loc="lower right"); ax2.grid(axis="y", ls=":", alpha=0.4); ax2.tick_params(labelsize=7.0)

    out_p = os.path.join(OUT_DIR, "fig06_benchmark_and_perceptual.png")
    fig.savefig(out_p, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig06_benchmark_and_perceptual.png")


def fig09_heatmaps_contrast(cache):
    """Fixed Diagnostic Heatmaps: Contrast-stretched L(x) & W_s(MIRNet) with exact [min,max] range."""
    scenes = ["22.png", "23.png", "146.png"]
    fig, axes = plt.subplots(3, 5, figsize=(13.2, 6.1), dpi=240)
    titles = [
        "(a) Low-Light Input",
        "(b) Illum. L(x) [Stretched]",
        "(c) AFF W_s(MIR) [Stretched]",
        "(d) Abs. Error |Î − Y|",
        "(e) Luminance Histogram",
    ]
    for r, fn in enumerate(scenes):
        d = cache[fn]
        low, out_d, gt = d["input"], d["D"], d["gt"]
        L = d["L"]
        ws_mir = d["Ws"][1]
        err = np.mean(np.abs(out_d - gt), axis=2)

        # (a) Input
        axes[r, 0].imshow(low); axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(f"Scene {fn[:-4]}", fontsize=8.2, fontweight="bold")

        # (b) Contrast-stretched L(x)
        lmin, lmax = float(L.min()), float(L.max())
        im1 = axes[r, 1].imshow(L, cmap="inferno", vmin=lmin, vmax=lmax)
        axes[r, 1].set_xticks([]); axes[r, 1].set_yticks([])
        cb1 = plt.colorbar(im1, ax=axes[r, 1], fraction=0.046, pad=0.03)
        cb1.ax.tick_params(labelsize=6.0)
        axes[r, 1].set_xlabel(f"μ={L.mean():.3f} [{lmin:.3f}, {lmax:.3f}]", fontsize=6.4, labelpad=2)

        # (c) Contrast-stretched W_s(MIRNet)
        wmin, wmax = float(ws_mir.min()), float(ws_mir.max())
        im2 = axes[r, 2].imshow(ws_mir, cmap="viridis", vmin=wmin, vmax=wmax)
        axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])
        cb2 = plt.colorbar(im2, ax=axes[r, 2], fraction=0.046, pad=0.03)
        cb2.ax.tick_params(labelsize=6.0)
        axes[r, 2].set_xlabel(f"μ={ws_mir.mean():.3f} [{wmin:.3f}, {wmax:.3f}]", fontsize=6.4, labelpad=2)

        # (d) Error map |Î - Y|
        im3 = axes[r, 3].imshow(err, cmap="jet", vmin=0.0, vmax=0.30)
        axes[r, 3].set_xticks([]); axes[r, 3].set_yticks([])
        cb3 = plt.colorbar(im3, ax=axes[r, 3], fraction=0.046, pad=0.03)
        cb3.ax.tick_params(labelsize=6.0)
        axes[r, 3].set_xlabel(f"MAE={err.mean():.4f}", fontsize=6.4, labelpad=2)

        # (e) Luminance histogram
        axh = axes[r, 4]
        lin = (0.299 * low[:, :, 0] + 0.587 * low[:, :, 1] + 0.114 * low[:, :, 2]).ravel() * 255.0
        lout = (0.299 * out_d[:, :, 0] + 0.587 * out_d[:, :, 1] + 0.114 * out_d[:, :, 2]).ravel() * 255.0
        lgt = (0.299 * gt[:, :, 0] + 0.587 * gt[:, :, 1] + 0.114 * gt[:, :, 2]).ravel() * 255.0
        axh.hist(lin, bins=40, range=(0, 255), alpha=0.4, color="#5C6BC0", label="Input", density=True)
        axh.hist(lout, bins=40, range=(0, 255), alpha=0.6, color="#E11D48", label="Ours", density=True)
        axh.hist(lgt, bins=40, range=(0, 255), histtype="step", lw=1.2, color="#15803D", label="GT", density=True)
        if r == 0:
            axh.legend(fontsize=6.5, loc="upper right")
        axh.tick_params(labelsize=6.5); axh.grid(alpha=0.25)

        if r == 0:
            for c in range(5):
                axes[0, c].set_title(titles[c], fontsize=8.2, fontweight="bold")

    plt.tight_layout(pad=0.5)
    out_p = os.path.join(OUT_DIR, "fig09_heatmaps_contrast.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig09_heatmaps_contrast.png")


def fig10_per_scene_eval15():
    """Per-scene eval15 breakdown across all 15 scenes from verified_paper_stats.json."""
    with open(STATS_PATH, "r") as f:
        stats = json.load(f)
    rows = stats["eval15_per_image"]
    scenes = [r["image"].replace(".png", "") for r in rows]
    psnr_d = [r["D_psnr"] for r in rows]
    psnr_raw = [r["raw_psnr"] for r in rows]
    ssim_d = [r["D_ssim"] for r in rows]
    lpips_d = [r["D_lpips"] for r in rows]
    de_d = [r["D_de76"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 3.6), dpi=260)
    plt.subplots_adjust(wspace=0.24)
    x = np.arange(len(scenes))

    ax = axes[0]
    ax.bar(x - 0.18, psnr_raw, width=0.35, color="#94A3B8", label="Raw Input PSNR")
    ax.bar(x + 0.18, psnr_d, width=0.35, color=["#DC2626" if p < 18.5 else "#2563EB" for p in psnr_d], label="HybridMIRNet PSNR")
    ax.axhline(np.mean(psnr_d), color="#1E3A8A", ls="--", lw=1.1, label=f"Mean: {np.mean(psnr_d):.2f} dB")
    ax.set_xticks(x); ax.set_xticklabels(scenes, fontsize=7.0, rotation=25)
    ax.set_ylabel("PSNR (dB) ↑", fontsize=8.0)
    ax.set_title("(a) Per-Scene PSNR on LOL eval15 (Red: Heavy-Noise Scenes 179, 493, 780)", fontsize=8.4, fontweight="bold")
    ax.legend(fontsize=6.8, loc="upper right"); ax.grid(axis="y", ls=":", alpha=0.4); ax.tick_params(labelsize=7.2)

    ax2 = axes[1]
    ax2.plot(x, ssim_d, marker="o", color="#059669", lw=1.7, label="SSIM ↑")
    ax2.plot(x, lpips_d, marker="s", color="#E11D48", lw=1.6, ls="--", label="LPIPS ↓")
    ax2_r = ax2.twinx()
    ax2_r.plot(x, de_d, marker="^", color="#D97706", lw=1.3, ls=":", label=r"$\Delta E_{76}$ ↓")
    ax2.set_xticks(x); ax2.set_xticklabels(scenes, fontsize=7.0, rotation=25)
    ax2.set_ylabel("SSIM / LPIPS", fontsize=8.0); ax2_r.set_ylabel(r"CIELAB $\Delta E_{76}$", fontsize=8.0, color="#B45309")
    ax2.set_ylim(0, 1.04); ax2_r.set_ylim(0, 28)
    ax2.set_title("(b) Per-Scene SSIM, LPIPS, and CIELAB Color Error", fontsize=8.4, fontweight="bold")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=6.5, loc="upper right", ncol=3, framealpha=0.92)
    ax2.grid(True, ls=":", alpha=0.4); ax2.tick_params(labelsize=7.2); ax2_r.tick_params(labelsize=7.2)

    out_p = os.path.join(OUT_DIR, "fig10_per_scene_eval15.png")
    fig.savefig(out_p, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig10_per_scene_eval15.png")


def fig11_ablation_dual_split():
    """3-panel ablation & LOL-v2 figure from experiments/eval_results/comprehensive_eval.json."""
    comp_path = os.path.join(ROOT, "experiments", "eval_results", "comprehensive_eval.json")
    with open(comp_path, "r", encoding="utf-8") as f:
        comp = json.load(f)

    def _agg3(cfg, split, metric):
        vals = [comp[f"{cfg}_15ep_s{s}"]["splits"][split]["summary"][metric] for s in (42, 123, 456)]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    fig = plt.figure(figsize=(13.2, 4.15), dpi=260)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.1], wspace=0.27)

    labels = ["B\n(3s)", "C\n(3s)", "D\n(3s)", "E-NoC\n(3s)", "F-Avg\n(3s)", "G-Cat\n(3s)"]
    xi = np.arange(len(labels))

    def _get_vals(split, metric):
        means, errs = [], []
        for c in ("B", "C", "D", "E", "F", "G"):
            m, s = _agg3(c, split, metric)
            means.append(m); errs.append(s)
        return means, errs

    # (a) 15-ep Controlled Ablation & Mechanistic Controls: PSNR
    ax0 = fig.add_subplot(gs[0, 0])
    v_m, v_e = _get_vals("val35", "psnr")
    e_m, e_e = _get_vals("eval15", "psnr")
    b1 = ax0.bar(xi - 0.19, v_m, width=0.36, yerr=v_e, capsize=2.5, color="#3B82F6", edgecolor="#1E293B", lw=0.6, label="val35 (35)")
    b2 = ax0.bar(xi + 0.19, e_m, width=0.36, yerr=e_e, capsize=2.5, color="#E11D48", edgecolor="#1E293B", lw=0.6, label="eval15 (15)")
    for b, v, err in list(zip(b1, v_m, v_e)) + list(zip(b2, e_m, e_e)):
        ax0.text(b.get_x() + b.get_width() / 2, v + err + 0.18, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax0.set_xticks(xi); ax0.set_xticklabels(labels, fontsize=7.0)
    ax0.set_ylim(16.5, 23.6); ax0.set_ylabel("PSNR (dB) ↑", fontsize=7.8)
    ax0.set_title("(a) 15-Epoch Controls: PSNR (val35 & eval15)", fontsize=8.3, fontweight="bold")
    ax0.legend(fontsize=6.5, loc="upper right", ncol=2); ax0.grid(axis="y", ls=":", alpha=0.4); ax0.tick_params(labelsize=7.0)

    # (b) 15-ep Controlled Ablation & Mechanistic Controls: LPIPS (lower better)
    ax1 = fig.add_subplot(gs[0, 1])
    vl_m, vl_e = _get_vals("val35", "lpips")
    el_m, el_e = _get_vals("eval15", "lpips")
    b3 = ax1.bar(xi - 0.19, vl_m, width=0.36, yerr=vl_e, capsize=2.5, color="#10B981", edgecolor="#1E293B", lw=0.6, label="val35 (35)")
    b4 = ax1.bar(xi + 0.19, el_m, width=0.36, yerr=el_e, capsize=2.5, color="#F59E0B", edgecolor="#1E293B", lw=0.6, label="eval15 (15)")
    for b, v, err in list(zip(b3, vl_m, vl_e)) + list(zip(b4, el_m, el_e)):
        ax1.text(b.get_x() + b.get_width() / 2, v + err + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
    ax1.set_xticks(xi); ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylim(0.14, 0.34); ax1.set_ylabel("AlexNet LPIPS ↓", fontsize=7.8)
    ax1.set_title("(b) 15-Epoch Controls: LPIPS (Raw-Skip Effect)", fontsize=8.3, fontweight="bold")
    ax1.legend(fontsize=6.5, loc="upper right", ncol=2); ax1.grid(axis="y", ls=":", alpha=0.4); ax1.tick_params(labelsize=7.0)

    # (c) Cross-Dataset Generalization on LOL-v2 Real (100) & LOL-v2 Syn (100)
    ax2 = fig.add_subplot(gs[0, 2])
    v2_tags = ["A_20ep", "B_15ep_s42", "C_15ep_s42", "D_15ep_s42", "E_15ep_s42", "F_15ep_s42", "G_15ep_s42", "B_130ep_clean", "D_130ep_clean"]
    v2_lbls = ["A", "B15", "C15", "D15", "E15", "F15", "G15", "B130", "D130"]
    xr = np.arange(len(v2_lbls))
    r_psnr = [comp[t]["splits"]["lolv2_real"]["summary"]["psnr"] for t in v2_tags]
    s_psnr = [comp[t]["splits"]["lolv2_syn"]["summary"]["psnr"] for t in v2_tags]
    b5 = ax2.bar(xr - 0.19, r_psnr, width=0.36, color="#6366F1", edgecolor="#1E293B", lw=0.6, label="LOL-v2 Real")
    b6 = ax2.bar(xr + 0.19, s_psnr, width=0.36, color="#0EA5E9", edgecolor="#1E293B", lw=0.6, label="LOL-v2 Syn")
    for b, v in list(zip(b5, r_psnr)) + list(zip(b6, s_psnr)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    ax2.set_xticks(xr); ax2.set_xticklabels(v2_lbls, fontsize=6.4)
    ax2.set_ylim(12.0, 26.2); ax2.set_ylabel("PSNR (dB) ↑", fontsize=7.8)
    ax2.set_title("(c) Cross-Dataset Generalization (LOL-v2)", fontsize=8.3, fontweight="bold")
    ax2.legend(fontsize=6.5, loc="upper left"); ax2.grid(axis="y", ls=":", alpha=0.4); ax2.tick_params(labelsize=7.0)

    out_p = os.path.join(OUT_DIR, "fig11_ablation_dual_split.png")
    fig.savefig(out_p, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig11_ablation_dual_split.png")


def fig07b_dual_roi_clean(cache):
    """Clean 130ep dual ROI visual comparison on LOL eval15 Scenes 111 & 79."""
    scenes = [
        ("111.png", (160, 320, 110, 110), (190, 440, 110, 110)),
        ("79.png", (150, 90, 110, 110), (155, 420, 110, 110)),
    ]
    cols = [
        ("input", "(a) Low-Light"),
        ("A", "(b) Config A"),
        ("B", "(c) Clean B (130ep)"),
        ("C", "(d) Config C"),
        ("D", "(e) Clean D (Ours)"),
        ("gt", "(f) Normal-Light GT"),
    ]
    fig, axes = plt.subplots(4, 6, figsize=(13.2, 6.4), dpi=240,
                             gridspec_kw={"height_ratios": [1.35, 1.0, 1.35, 1.0], "hspace": 0.14, "wspace": 0.06})
    for idx, (fn, (ry, rx, rh, rw), (yy, yx, yh, yw)) in enumerate(scenes):
        d = cache[fn]
        r_img, r_zoom = idx * 2, idx * 2 + 1
        for c, (k, title) in enumerate(cols):
            im = np.clip(d[k], 0, 1)
            ax = axes[r_img, c]
            ax.imshow(im)
            ax.add_patch(patches.Rectangle((rx, ry), rw, rh, lw=1.2, ec="#EF4444", fc="none"))
            ax.add_patch(patches.Rectangle((yx, yy), yw, yh, lw=1.2, ec="#FACC15", fc="none"))
            ax.set_xticks([]); ax.set_yticks([])
            if idx == 0:
                ax.set_title(title, fontsize=8.0, fontweight="bold", color="#1E3A8A" if k == "D" else "#111827", pad=3)
            if c == 0:
                ax.set_ylabel(f"Scene {fn[:-4]}", fontsize=8.0, fontweight="bold")

            # Side-by-side red/yellow crops inside zoom row
            crop_r = im[ry:ry+rh, rx:rx+rw]
            crop_y = im[yy:yy+yh, yx:yx+yw]
            combo = np.concatenate([crop_r, np.ones((rh, 6, 3), dtype=np.float32), crop_y], axis=1)
            az = axes[r_zoom, c]
            az.imshow(combo)
            az.set_xticks([]); az.set_yticks([])
            if c == 0:
                az.set_ylabel("Red / Yellow\nZoom", fontsize=7.6, fontweight="bold")
    out_p = os.path.join(OUT_DIR, "fig7_dual_roi_clean.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig7_dual_roi_clean.png")


def fig10b_ablation_hist_clean(cache):
    """Clean 130ep Scenes 55 & 748 + BT.601 luminance histograms with exact mode peaks printed."""
    scenes = ["55.png", "748.png"]
    cols = [
        ("input", "(a) Low-Light"),
        ("A", "(b) Config A"),
        ("B", "(c) Clean B (130ep)"),
        ("C", "(d) Config C"),
        ("D", "(e) Clean D (Ours)"),
        ("gt", "(f) Normal-Light GT"),
    ]
    fig, axes = plt.subplots(4, 6, figsize=(13.2, 6.8), dpi=240,
                             gridspec_kw={"height_ratios": [1.3, 0.9, 1.3, 0.9], "hspace": 0.22, "wspace": 0.08})
    peak_report = {}
    for idx, fn in enumerate(scenes):
        d = cache[fn]
        peak_report[fn] = {}
        r_img, r_hist = idx * 2, idx * 2 + 1
        for c, (k, title) in enumerate(cols):
            im = np.clip(d[k], 0, 1)
            y = (0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]) * 255.0
            counts, edges = np.histogram(y.ravel(), bins=64, range=(0, 255))
            peak_bin = int(np.argmax(counts))
            peak_val = int(round(0.5 * (edges[peak_bin] + edges[peak_bin + 1])))
            peak_report[fn][k] = peak_val

            ax = axes[r_img, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if idx == 0:
                ax.set_title(title, fontsize=8.0, fontweight="bold", color="#1E3A8A" if k == "D" else "#111827", pad=3)
            if c == 0:
                ax.set_ylabel(f"Scene {fn[:-4]}", fontsize=8.0, fontweight="bold")

            ah = axes[r_hist, c]
            ah.hist(y.ravel(), bins=48, range=(0, 255), color="#2563EB", alpha=0.88)
            ah.axvline(peak_val, color="#DC2626", ls="--", lw=1.0)
            tx = peak_val - 68 if peak_val > 145 else peak_val + 6
            ah.text(tx, ah.get_ylim()[1] * 0.82, f"Peak {peak_val}", fontsize=6.4, fontweight="bold", color="#991B1B",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
            ah.set_xlim(0, 255); ah.set_yticks([]); ah.tick_params(axis="x", labelsize=6.2)
            ah.grid(axis="x", alpha=0.25)
            if c == 0:
                ah.set_ylabel("Lum. Hist.", fontsize=7.8, fontweight="bold")
    out_p = os.path.join(OUT_DIR, "fig10_ablation_hist_clean.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ fig10_ablation_hist_clean.png | Peaks: {peak_report}")


def fig12_realworld_clean(m_a, m_d, device):
    """Unpaired qualitative LIME (1.bmp, 10.bmp) & DICM (01.jpg) processed cleanly with Config A & Clean D."""
    items = [
        ("LIME 1.bmp", os.path.join(ROOT, "data/benchmarks/LIME/1.bmp")),
        ("LIME 10.bmp", os.path.join(ROOT, "data/benchmarks/LIME/10.bmp")),
        ("DICM 01.jpg", os.path.join(ROOT, "data/benchmarks/DICM/01.jpg")),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(12.4, 6.2), dpi=240, gridspec_kw={"wspace": 0.06, "hspace": 0.10})
    titles = ["Raw Input", "Config A (Curve)", "Clean D (Ours)", "Clean D Luminance (Jet)"]
    for r, (lbl, path) in enumerate(items):
        pil = Image.open(path).convert("RGB")
        w, h = pil.size
        if max(w, h) > 768:
            sc = 768.0 / max(w, h)
            pil = pil.resize((int(w * sc) // 4 * 4, int(h * sc) // 4 * 4), Image.BICUBIC)
        x = to_tensor(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            oa = m_a(x).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
            od = m_d(x).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
        arr_in = np.asarray(pil, dtype=np.float32) / 255.0
        lum = 0.299 * od[:, :, 0] + 0.587 * od[:, :, 1] + 0.114 * od[:, :, 2]

        for c, (img, cm) in enumerate([(arr_in, None), (oa, None), (od, None), (lum, "jet")]):
            ax = axes[r, c]
            if cm:
                ax.imshow(img, cmap=cm, vmin=0.0, vmax=1.0)
            else:
                ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=8.4, fontweight="bold", color="#1E3A8A" if c == 2 else "#111827")
            if c == 0:
                ax.set_ylabel(lbl, fontsize=8.0, fontweight="bold")
    out_p = os.path.join(OUT_DIR, "fig12_realworld_clean.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig12_realworld_clean.png")


def fig14_deployment_pipeline(m_d, device):
    """Genuine low-light real-world scene processed via HybridMIRNet + app.py RL/IBP 4K post-pipeline."""
    from app import upscale_to_hd_crisp

    src_p = os.path.join(ROOT, "data/benchmarks/LIME/10.bmp")
    pil_in = Image.open(src_p).convert("RGB")
    w, h = pil_in.size
    sc = 640.0 / max(w, h)
    pil_proc = pil_in.resize((int(w * sc) // 4 * 4, int(h * sc) // 4 * 4), Image.BICUBIC)
    x = to_tensor(pil_proc).unsqueeze(0).to(device)
    with torch.no_grad():
        od = m_d(x).clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    pil_deep = Image.fromarray((od * 255.0).round().astype(np.uint8))
    pil_4k = upscale_to_hd_crisp(pil_deep, target_long_side=2560, clarity=0.40, rl_iters=2, n_ibp=2)

    arr_in = np.asarray(pil_proc)
    arr_deep = np.asarray(pil_deep)
    arr_4k = np.asarray(pil_4k)

    # Crop central streetlight/tree region for zoom comparison
    ih, iw = arr_deep.shape[:2]
    uh, uw = arr_4k.shape[:2]
    ry0, rx0, rh, rw = int(ih * 0.18), int(iw * 0.42), int(ih * 0.36), int(iw * 0.36)
    uy0, ux0, urh, urw = int(uh * 0.18), int(uw * 0.42), int(uh * 0.36), int(uw * 0.36)

    fig = plt.figure(figsize=(13.4, 4.25), dpi=260)
    gs = fig.add_gridspec(2, 6, height_ratios=[0.74, 1.08], hspace=0.14, wspace=0.12)

    # Top-Left Columns (0..5): Full Image + Yellow Zoomed ROI Inset neatly stacked beside each!
    panels = [
        (arr_in, f"(a) Dark Input ({iw}×{ih})", (rx0, ry0, rw, rh), arr_in[ry0:ry0+rh, rx0:rx0+rw]),
        (arr_deep, f"(b) HybridMIRNet ({iw}×{ih})", (rx0, ry0, rw, rh), arr_deep[ry0:ry0+rh, rx0:rx0+rw]),
        (arr_4k, f"(c) +RL & 2× IBP ({uw}×{uh})", (ux0, uy0, urw, urh), arr_4k[uy0:uy0+urh, ux0:ux0+urw]),
    ]
    for c, (full_im, title, (bx, by, bw, bh), crop) in enumerate(panels):
        ax = fig.add_subplot(gs[0, c * 2])
        ax.imshow(full_im)
        ax.add_patch(patches.Rectangle((bx, by), bw, bh, lw=1.3, ec="#FACC15", fc="none"))
        ax.set_title(title, fontsize=7.4, fontweight="bold", pad=3)
        ax.set_xticks([]); ax.set_yticks([])

        az = fig.add_subplot(gs[0, c * 2 + 1])
        az.imshow(crop)
        az.set_title("ROI Zoom", fontsize=6.9, fontweight="bold", color="#B45309", pad=3)
        az.set_xticks([]); az.set_yticks([])
        for sp in az.spines.values():
            sp.set_edgecolor("#FACC15"); sp.set_linewidth(1.3)

    # Bottom Row: Full-Width MacNet-Style Interactive Inference & Optical RL/IBP/DoG Architecture Schematic!
    axd = fig.add_subplot(gs[1, :])
    axd.set_xlim(0, 104); axd.set_ylim(0, 24); axd.axis("off")
    axd.add_patch(FancyBboxPatch((0.6, 0.6), 102.8, 22.6, boxstyle="round,pad=0.2,rounding_size=0.6",
                                 fc="#F8FAFC", ec="#334155", lw=1.1, ls="--", zorder=1))
    axd.text(52.0, 22.4, "(d) Streamlit Dispatch & Optical Post-Processing Graph (app.py)",
             ha="center", va="top", fontsize=7.8, fontweight="bold", color="#0F172A", family="serif", zorder=6)

    def _darr(x1, y1, x2, y2, col="#1E293B", lw=0.95, ls="-"):
        axd.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=5,
                     arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20",
                                     color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

    # Left: Input + Mode Dispatch + HybridMIRNet / Classical Engine
    _draw_feature_grid(axd, 2.2, 8.8, w=2.8, h=2.8, nx=3, ny=3, stack=2, dx=0.22, dy=0.18,
                       palette=("#DBEAFE", "#E2E8F0"), ec="#1D4ED8")
    axd.text(3.8, 7.6, "Upload\n(RGB Image)", ha="center", va="top", fontsize=5.2, fontweight="bold", family="serif")
    _draw_3d_block(axd, 7.4, 12.6, 8.4, 4.4, d=0.32, fc="#DBEAFE", top="#EFF6FF", side="#93C5FD", ec="#1D4ED8",
                   label="HybridMIRNet\nConfigs A–D", fs=5.5, bold=True)
    _draw_3d_block(axd, 7.4, 4.8, 8.4, 4.2, d=0.32, fc="#F1F5F9", top="#FFFFFF", side="#CBD5E1", ec="#475569",
                   label="ClassicalEnh\nRetinex+CLAHE", fs=5.3)
    _draw_op(axd, 18.6, 11.4, "+", r=0.72, fc="#FFFFFF", ec="#0F172A", fs=6.4)
    axd.text(18.6, 8.6, "Auto/User\nSelect", ha="center", va="top", fontsize=5.0, style="italic", family="serif")
    _darr(5.6, 10.6, 7.3, 14.6, "#1D4ED8")
    _darr(5.6, 10.2, 7.3, 6.8, "#475569", ls="--")
    _darr(16.2, 14.8, 18.0, 12.0, "#1D4ED8")
    _darr(16.2, 7.0, 18.0, 10.8, "#475569", ls="--")

    # Stage 1 of Upscaler: MAD Noise Gate + 2x Richardson-Lucy Optical PSF (sigma=0.58)
    axd.add_patch(FancyBboxPatch((21.6, 2.2), 23.0, 17.6, boxstyle="round,pad=0.15,rounding_size=0.45",
                                 fc="#FFFBEB", ec="#D97706", lw=0.95, zorder=2))
    axd.text(33.1, 19.3, "1. Noise-Gated Richardson-Lucy", ha="center", va="top", fontsize=5.8, fontweight="bold", color="#9A3412", family="serif")
    _draw_pill(axd, 22.8, 12.2, 6.2, 3.6, "MAD Est.\nLuma Y₀", fc="#FFFFFF", ec="#B45309", fs=5.2, bold=True)
    _draw_3d_block(axd, 30.8, 12.0, 7.0, 4.0, d=0.30, fc="#FEF3C7", top="#FFFBEB", side="#FDE047", ec="#B45309",
                   label="2× RL DeBlur\nPSF σ=0.58", fs=5.3, bold=True)
    _draw_pill(axd, 24.4, 3.6, 12.8, 3.6, "Ratio Clamp [0.84, 1.20]", fc="#FEF9C3", ec="#92400E", fs=5.1, bold=True)
    _draw_op(axd, 41.2, 11.4, "⊙", r=0.72, fc="#FFFFFF", ec="#B45309", fs=6.8)
    _darr(19.4, 11.4, 22.7, 13.8, "#B45309")
    _darr(29.1, 14.0, 30.7, 14.0, "#B45309")
    _darr(34.3, 11.9, 34.3, 7.3, "#B45309")
    _darr(37.3, 5.4, 40.7, 10.8, "#B45309")
    _darr(19.4, 11.4, 40.4, 11.4, "#475569", lw=0.8)

    # Stage 2 of Upscaler: Progressive 2x Iterative Back-Projection Loop (step <= 2048 -> 2 iters; > 2048 -> 1 iter)
    axd.add_patch(FancyBboxPatch((46.4, 2.2), 27.0, 17.6, boxstyle="round,pad=0.15,rounding_size=0.45",
                                 fc="#EFF6FF", ec="#2563EB", lw=0.95, zorder=2))
    axd.text(59.9, 19.3, "2. Progressive 2× IBP Feedback Loop", ha="center", va="top", fontsize=5.8, fontweight="bold", color="#1E3A8A", family="serif")
    _draw_pill(axd, 47.6, 12.4, 6.2, 3.4, "Bicubic ↑2", fc="#DBEAFE", ec="#1D4ED8", fs=5.4, bold=True)
    _draw_pill(axd, 55.2, 4.2, 6.4, 3.2, "Area ↓2", fc="#FFFFFF", ec="#0284C7", fs=5.3, bold=True)
    _draw_op(axd, 63.4, 5.8, "−", r=0.66, fc="#FFFFFF", ec="#1D4ED8", fs=7.2)
    _draw_pill(axd, 65.4, 12.2, 6.8, 3.6, "Bicubic ↑2\n×0.65 Err", fc="#DBEAFE", ec="#1D4ED8", fs=5.1, bold=True)
    _draw_op(axd, 60.0, 14.0, "+", r=0.68, fc="#FFFFFF", ec="#1D4ED8", fs=7.0)
    _darr(42.0, 11.4, 47.5, 14.0, "#1D4ED8")
    _darr(53.9, 14.0, 59.2, 14.0, "#1D4ED8")
    _darr(60.0, 13.2, 58.4, 7.5, "#0284C7", lw=0.85)
    _darr(61.7, 5.8, 62.7, 5.8, "#1D4ED8")
    axd.plot([47.0, 47.0, 63.4, 63.4], [11.6, 8.8, 8.8, 6.55], color="#0284C7", lw=0.8, ls=":", zorder=4)
    _darr(63.4, 7.0, 63.4, 6.5, "#0284C7", lw=0.8)
    axd.text(53.2, 9.2, r"$Y_{\mathrm{prev}}$", ha="center", va="bottom", fontsize=4.8, style="italic", color="#0369A1")
    _darr(64.1, 6.2, 68.4, 12.1, "#1D4ED8", lw=0.85)
    _darr(65.3, 14.0, 60.8, 14.0, "#1D4ED8", lw=0.85)
    axd.text(59.9, 2.8, "Luma Clamp [0.80, 1.25]", ha="center", va="bottom", fontsize=5.0, style="italic", color="#1E3A8A", family="serif")

    # Stage 3 of Upscaler: Multi-Octave DoG Clarity + 4K Export + OOM Fallback
    axd.add_patch(FancyBboxPatch((75.2, 2.2), 26.8, 17.6, boxstyle="round,pad=0.15,rounding_size=0.45",
                                 fc="#F0FDF4", ec="#15803D", lw=0.95, zorder=2))
    axd.text(88.6, 19.3, "3. Multi-Octave DoG & 4K Export", ha="center", va="top", fontsize=5.8, fontweight="bold", color="#14532D", family="serif")
    _draw_3d_block(axd, 76.6, 11.6, 7.6, 4.4, d=0.30, fc="#DCFCE7", top="#F0FDF4", side="#86EFAC", ec="#15803D",
                   label="0.68 DoG₀\n+0.32 DoG₁", fs=5.2, bold=True)
    _draw_pill(axd, 77.0, 3.6, 7.0, 3.4, "0.098 tanh\nEdge Gate", fc="#FFFFFF", ec="#15803D", fs=5.0, bold=True)
    _draw_feature_grid(axd, 90.8, 10.8, w=3.4, h=3.4, nx=4, ny=4, stack=2, dx=0.22, dy=0.18,
                       palette=("#A7F3D0", "#FEF08A"), ec="#065F46")
    axd.text(92.7, 9.6, "4K (3840px)\n[OOM→USM]", ha="center", va="top", fontsize=5.1, fontweight="bold", color="#065F46", family="serif")
    _darr(72.3, 14.0, 76.5, 13.8, "#15803D")
    _darr(80.4, 11.5, 80.4, 7.1, "#15803D")
    _darr(84.1, 5.4, 90.6, 12.2, "#15803D")

    out_p = os.path.join(OUT_DIR, "fig14_deployment_pipeline.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig14_deployment_pipeline.png (MacNet-style Optical RL/IBP/DoG graph)")


def fig07_lol_zoom_fixed(cache):
    """Fixed zoomed LOL eval15 visual comparison (using properly loaded Config A weights)."""
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn

    scenes = [
        ("22.png", (120, 220, 120, 120)),
        ("23.png", (100, 180, 120, 120)),
        ("146.png", (140, 240, 120, 120)),
    ]
    fig, axes = plt.subplots(len(scenes) * 2, 5, figsize=(12.6, 8.2), dpi=240,
                             gridspec_kw={"height_ratios": [1.55, 1.0] * len(scenes), "hspace": 0.22, "wspace": 0.06})
    col_titles = [
        "(a) Low-Light Input",
        "(b) Curve-Only (Config A)",
        "(c) Stage-1 I_illum",
        "(d) HybridMIRNet (Ours)",
        "(e) Normal-Light GT",
    ]
    for idx, (fname, (y0, x0, ch, cw)) in enumerate(scenes):
        d = cache[fname]
        low, out_a, i_illum, out_d, gt = d["input"], d["A"], d["I_illum"], d["D"], d["gt"]
        pa, sa = psnr_fn(gt, out_a, data_range=1.0), ssim_fn(gt, out_a, data_range=1.0, channel_axis=2)
        pi, si = psnr_fn(gt, i_illum, data_range=1.0), ssim_fn(gt, i_illum, data_range=1.0, channel_axis=2)
        pd_, sd = psnr_fn(gt, out_d, data_range=1.0), ssim_fn(gt, out_d, data_range=1.0, channel_axis=2)
        imgs = [
            (low, f"Scene {fname[:-4]}"),
            (out_a, f"{pa:.2f} dB / {sa:.3f}"),
            (i_illum, f"{pi:.2f} dB / {si:.3f}"),
            (out_d, f"{pd_:.2f} dB / {sd:.3f}"),
            (gt, "Reference"),
        ]
        r_full, r_zoom = idx * 2, idx * 2 + 1
        for c, (im, lbl) in enumerate(imgs):
            ax = axes[r_full, c]
            ax.imshow(np.clip(im, 0, 1))
            ax.add_patch(patches.Rectangle((x0, y0), cw, ch, lw=1.3, ec="#EF4444", fc="none"))
            ax.set_xticks([]); ax.set_yticks([])
            if idx == 0:
                ax.set_title(col_titles[c], fontsize=8.4, fontweight="bold", color="#1E3A8A" if c == 3 else "#111827")
            ax.set_xlabel(lbl, fontsize=6.9, labelpad=1.5)

            az = axes[r_zoom, c]
            az.imshow(np.clip(im[y0:y0+ch, x0:x0+cw], 0, 1))
            az.set_xticks([]); az.set_yticks([])
            for sp in az.spines.values():
                sp.set_edgecolor("#EF4444"); sp.set_linewidth(1.1)

    out_p = os.path.join(OUT_DIR, "fig07_lol_zoom_fixed.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig07_lol_zoom_fixed.png")


def fig08_luminance_decomp(cache):
    """Accurately labeled BT.601 output luminance Y(I_hat), |Y(I_hat) - Y(GT)|, and histogram on Scene 23."""
    d = cache["23.png"]
    cols = [("input", "(a) Low-Light"), ("A", "(b) Config A"), ("B", "(c) Config B"),
            ("C", "(d) Config C"), ("D", "(e) HybridMIRNet"), ("gt", "(f) Normal-Light GT")]

    def lum(im):
        return 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]

    gt_y = lum(d["gt"])
    fig, axes = plt.subplots(3, 6, figsize=(13.2, 5.1), dpi=240,
                             gridspec_kw={"height_ratios": [1.1, 1.1, 0.85], "hspace": 0.16, "wspace": 0.08})
    for j, (k, title) in enumerate(cols):
        yk = lum(d[k])
        im0 = axes[0, j].imshow(yk, cmap="jet", vmin=0, vmax=1)
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        axes[0, j].set_title(title, fontsize=8.4, fontweight="bold", color="#1E3A8A" if k == "D" else "#111827", pad=4)

        err = np.abs(yk - gt_y)
        im1 = axes[1, j].imshow(err, cmap="jet", vmin=0, vmax=0.40)
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])

        axes[2, j].hist((yk * 255.0).ravel(), bins=48, range=(0, 255), color="#2563EB", alpha=0.88)
        axes[2, j].set_xlim(0, 255); axes[2, j].set_yticks([]); axes[2, j].tick_params(axis="x", labelsize=6.5)
        axes[2, j].grid(axis="x", alpha=0.25)

    axes[0, 0].set_ylabel("BT.601 Y(Î)\n(Jet)", fontsize=8.0, fontweight="bold")
    axes[1, 0].set_ylabel("Lum. Diff.\n|Y(Î) - Y_GT|", fontsize=8.0, fontweight="bold")
    axes[2, 0].set_ylabel("Lum. Hist.", fontsize=8.0, fontweight="bold")
    fig.colorbar(im0, ax=axes[0, :], fraction=0.014, pad=0.01, aspect=14)
    fig.colorbar(im1, ax=axes[1, :], fraction=0.014, pad=0.01, aspect=14)

    out_p = os.path.join(OUT_DIR, "fig08_luminance_decomp.png")
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ fig08_luminance_decomp.png")


def main():
    import argparse
    import gc
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution without touching GPU VRAM")
    parser.add_argument("--skip_fig14", action="store_true", help="Skip re-rendering fig14 deployment image")
    parser.add_argument("--update_v2", action="store_true", help="Only regenerate updated equations, fig02, fig03b, fig06, fig11")
    args = parser.parse_args()
    print("Rendering math equations and IEEE v2 figures...")
    render_equations()
    if args.update_v2:
        # fig02 and fig03b only read cache["22.png"] (I_illum & L from Clean D, I_mir from Clean D)
        device = torch.device("cpu")
        m_d = build_ablation_model("D").to(device).eval()
        m_d.load_state_dict(torch.load(os.path.join(ROOT, "experiments/clean_D_130ep/checkpoints/best_model.pth"), map_location=device, weights_only=False)["model_state_dict"])
        lp = os.path.join(ROOT, "data/LOL/eval15/low/22.png")
        gp = os.path.join(ROOT, "data/LOL/eval15/high/22.png")
        with torch.no_grad():
            x = to_tensor(Image.open(lp).convert("RGB")).unsqueeze(0).to(device)
            dd = m_d(x, return_dict=True)
        cache = {
            "22.png": {
                "input": x.squeeze(0).permute(1, 2, 0).cpu().numpy(),
                "gt": load_rgb_np(gp),
                "D": dd["enhanced"].clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy(),
                "I_illum": dd["illum_enhanced"].clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy(),
                "I_mir": dd["mirnet_output"].clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy(),
                "L": dd["illumination_map"].clamp(0, 1).squeeze().cpu().numpy(),
                "Ws": dd["fusion_weights"]["spatial_weights"].squeeze(0).cpu().numpy(),
            }
        }
        fig02_arch_master(cache)
        fig03_submodules_verified()
        fig03b_stage1_loss_macnet(cache)
        fig04_curve_jacobian_compute()
        fig05_training_130ep_all()
        fig06_benchmark_and_perceptual()
        fig11_ablation_dual_split()
        print("Updated v2 assets generated successfully!")
        return
    cache, m_a, m_d, device = run_models(force_cpu=args.cpu)
    fig01_motivation_fixed(cache)
    fig02_arch_master(cache)
    fig03_submodules_verified()
    fig03b_stage1_loss_macnet(cache)
    fig03c_mirnet_msrb_macnet()
    fig04_curve_jacobian_compute()
    fig05_training_130ep_all()
    fig06_benchmark_and_perceptual()
    fig07_lol_zoom_fixed(cache)
    fig07b_dual_roi_clean(cache)
    fig08_luminance_decomp(cache)
    fig09_heatmaps_contrast(cache)
    fig10_per_scene_eval15()
    fig10b_ablation_hist_clean(cache)
    fig11_ablation_dual_split()
    del cache
    gc.collect()
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.empty_cache()
    fig12_realworld_clean(m_a, m_d, device)
    if not args.skip_fig14:
        fig14_deployment_pipeline(m_d, device)
    print("All IEEE v2 assets generated successfully!")


if __name__ == "__main__":
    main()
