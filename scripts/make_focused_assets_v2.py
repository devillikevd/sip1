"""Create print-readable, reviewer-clean figures for Paper_Focused_IEEE.pdf (CPU-only):
  - paper_figures/focused/fig01_arch_simple.png  (clean minimal diagram, large 11-12pt fonts)
  - paper_figures/focused/btgd_ht_curve_clean.png (no fake H_t for Unbounded/IsupOnly: horizontal ref lines!)
  - paper_figures/focused/fig05_qualitative_clean.png (drops L_MIR col, renames Clean D -> HybridMIRNet, larger labels)
"""
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_figures", "focused")
os.makedirs(OUT, exist_ok=True)


def make_fig01_simple():
    fig, ax = plt.subplots(figsize=(10.6, 2.85), dpi=280)
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 29.5)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc="#0F172A", tfs=10.2, sfs=8.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.9",
                                    fc=fc, ec=ec, lw=1.4, zorder=2))
        if sub:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=tc, zorder=3)
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=sfs, color="#334155", zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=tc, zorder=3)

    def arr(x1, y1, x2, y2, lbl=None, ly=None, col="#1E293B", ls="-", lw=1.45):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=4,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.30", color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
        if lbl:
            ax.text((x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 + 1.1, lbl,
                    ha="center", va="center", fontsize=8.3, fontweight="bold", color=col)

    # Main 4-stage pipeline boxes (left -> right)
    box(1.5, 11.2, 10.5, 10.0, "Input", "Low-light\n$I \\in [0,1]^{3\\times H\\times W}$", "#F1F5F9", "#475569", tfs=10.0, sfs=7.6)
    box(16.0, 10.0, 19.0, 12.4, "Stage 1: Illum.\n& Curves", "8× quad. curves + $L$\n74.3K (D) / 44.4K (L_RST)", "#ECFDF5", "#15803D", tc="#14532D", tfs=9.8, sfs=7.1)
    box(39.0, 10.0, 20.5, 12.4, "Stage 2:\nBackbone", "MIRNet CNN (32.21M) or\nRestormer U-Net (2.69M)", "#EFF6FF", "#1D4ED8", tc="#1E3A8A", tfs=9.8, sfs=7.3)
    box(63.5, 10.0, 18.0, 12.4, "Stage 3:\nAFF + SNR", "3-branch softmax $W_s$\n($F_o,\\ F_m,\\ F_{il}$)", "#FFF7ED", "#C2410C", tc="#7C2D12", tfs=9.8, sfs=7.5)
    box(85.5, 11.2, 11.0, 10.0, "Stage 4:\nRefinement", "Residual $\\Delta I$\n+ $I_m$", "#F5F3FF", "#6D28D9", tc="#4C1D95", tfs=9.6, sfs=7.5)
    box(99.2, 11.2, 5.8, 10.0, "Output", "$\\hat{I}$", "#F1F5F9", "#0F172A", tfs=9.3, sfs=8.8)

    arr(12.2, 16.2, 15.8, 16.2)
    arr(35.2, 16.2, 38.8, 16.2, "$I_{il}$", 18.0)
    arr(59.7, 16.2, 63.3, 16.2, "$F_m$", 18.0)
    arr(81.7, 16.2, 85.3, 16.2)
    arr(96.7, 16.2, 99.0, 16.2)

    # Top skip: raw input I -> F_o -> Stage 3 AFF (with SNR prior)
    ax.plot([6.75, 6.75, 70.0, 70.0], [21.4, 26.2, 26.2, 22.6], color="#334155", lw=1.35, zorder=1)
    ax.annotate("", xy=(70.0, 22.5), xytext=(70.0, 23.8), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color="#334155", lw=1.35))
    ax.text(38.4, 27.6, "Raw branch $F_o$  +  local SNR prior $M_{\\mathrm{snr}}$ (direct skip into AFF)", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.8))

    # Illum feature skip F_il: Stage 1 -> Stage 3
    ax.plot([28.5, 28.5, 74.8, 74.8], [9.8, 7.6, 7.6, 9.8], color="#15803D", lw=1.3, ls="--", zorder=1)
    ax.annotate("", xy=(74.8, 9.9), xytext=(74.8, 8.7), arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.24", color="#15803D", lw=1.3))
    ax.text(51.6, 6.0, "Illumination features $F_{il}$ (64-ch)", ha="center", va="center", fontsize=8.0, color="#15803D", fontweight="bold")

    # Backbone image skip I_m -> Stage 4 residual add
    ax.plot([53.5, 53.5, 91.0, 91.0], [22.6, 24.4, 24.4, 21.4], color="#1D4ED8", lw=1.2, ls="--", zorder=1)
    ax.annotate("", xy=(91.0, 21.3), xytext=(91.0, 22.5), arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.24", color="#1D4ED8", lw=1.2))
    ax.text(80.5, 24.9, "$I_m$", ha="center", va="bottom", fontsize=8.2, color="#1D4ED8", fontweight="bold")

    # Bottom training supervision pills
    ax.text(25.5, 2.3, "Supervision: $\\mathcal{L}_{\\mathrm{isup}} + \\mathcal{L}_{\\mathrm{iaux}}$ (Eqs. 1–2)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#14532D",
            bbox=dict(boxstyle="round,pad=0.35", fc="#DCFCE7", ec="#15803D", lw=1.0))
    ax.text(72.5, 2.3, "Entropy control: $\\mathcal{L}_{\\mathrm{btgd}}$ (Eqs. 3–4)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#7C2D12",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFEDD5", ec="#C2410C", lw=1.0))
    ax.annotate("", xy=(25.5, 9.8), xytext=(25.5, 4.0), arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22", color="#15803D", lw=1.1, ls=":"))
    ax.annotate("", xy=(72.5, 9.8), xytext=(72.5, 4.0), arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22", color="#C2410C", lw=1.1, ls=":"))

    plt.tight_layout(pad=0.15)
    p = os.path.join(OUT, "fig01_arch_simple.png")
    fig.savefig(p, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {p} ({Image.open(p).size})")


def make_fig03_clean():
    """Plot ONLY target-entropy arms against H_t; show Unbounded & IsupOnly as horizontal ref lines!"""
    a = json.load(open(os.path.join(ROOT, "Results/btgd_gate_ablation.json")))
    b = json.load(open(os.path.join(ROOT, "Results/btgd_followup_sweep.json")))
    c = json.load(open(os.path.join(ROOT, "Results/btgd_perpixel_ablation.json")))

    unb = [a["BTGD_1_Unbounded"], b["BTGD_1_Unbounded_s123"], b["BTGD_1_Unbounded_s456"]]
    iso = [a["BTGD_0_IsupOnly"], b["BTGD_0_IsupOnly_s123"], b["BTGD_0_IsupOnly_s456"]]
    m55 = [a["BTGD_2_Bounded055"], b["BTGD_2_Bounded055_s123"], b["BTGD_2_Bounded055_s456"]]
    m80 = [b["BTGD_3_Bounded080_s42"], b["BTGD_3_Bounded080_s123"], b["BTGD_3_Bounded080_s456_ep30"]]
    px55 = [c[f"BTGD_PerPixel055_s{s}"] for s in ("42", "123", "456")]

    def st(rows, sp, k):
        vs = [r[sp][k] for r in rows]
        return float(np.mean(vs)), float(np.std(vs, ddof=1))

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2), dpi=250)
    ht_pts = np.array([0.55, 0.80])

    # Panel (a): Measured H vs Target H_t
    ax = axes[0]
    ax.plot([0.35, 1.0], [0.35, 1.0], "k--", lw=1.0, alpha=0.5, label="Ideal H = H_t")
    ax.axhline(st(iso, "val35", "pixel_ent")[0], color="#475569", ls="-.", lw=1.35, label="IsupOnly (no H_t): 1.083")
    ax.axhline(st(unb, "val35", "pixel_ent")[0], color="#991B1B", ls=":", lw=1.6, label="Unbounded (no H_t): 0.033")
    ax.errorbar(ht_pts, [st(m55, "val35", "pixel_ent")[0], st(m80, "val35", "pixel_ent")[0]],
                yerr=[st(m55, "val35", "pixel_ent")[1], st(m80, "val35", "pixel_ent")[1]],
                fmt="o-", color="#1D4ED8", lw=2.0, ms=7.0, capsize=4.0, label="Mean L_btgd (3s)")
    ax.errorbar([0.55], [st(px55, "val35", "pixel_ent")[0]], yerr=[st(px55, "val35", "pixel_ent")[1]],
                fmt="s", color="#EA580C", ms=7.5, capsize=4.0, zorder=5, label="Per-pixel 0.55 (3s)")
    ax.axvline(np.log(2), color="#15803D", ls="--", lw=1.0, alpha=0.7)
    ax.text(np.log(2) - 0.015, 0.96, "ln 2\n=0.693", ha="right", fontsize=6.9, color="#15803D", fontweight="bold")
    ax.set_xlabel("Target Entropy H_t [nats]", fontsize=8.8)
    ax.set_ylabel("Measured H(W_s|p) [nats]", fontsize=8.8)
    ax.set_title("(a) Entropy Tracking (val35)", fontsize=9.3, fontweight="bold")
    ax.set_xlim(0.38, 0.96); ax.set_ylim(-0.08, 1.24)
    ax.legend(fontsize=6.0, loc="lower right", bbox_to_anchor=(0.99, 0.11), framealpha=0.95)
    ax.grid(alpha=0.22, ls="--")

    # Panel (b): Saturation % vs idealized {0, ln 2} estimate
    ax = axes[1]
    hg = np.linspace(0.38, np.log(2), 80)
    ax.plot(hg, 100.0 * (1.0 - hg / np.log(2)), "r--", lw=1.35, alpha=0.75, label="Idealized {0, ln 2}: 1−H_t/ln 2")
    ax.plot([np.log(2), 0.96], [0.0, 0.0], "r--", lw=1.35, alpha=0.75)
    ax.axhline(st(unb, "val35", "pct_max_gt_095")[0], color="#991B1B", ls=":", lw=1.6, label="Unbounded (no H_t): 94.0%")
    ax.axhline(st(iso, "val35", "pct_max_gt_095")[0], color="#475569", ls="-.", lw=1.35, label="IsupOnly (no H_t): 0.0%")
    ax.errorbar(ht_pts, [st(m55, "val35", "pct_max_gt_095")[0], st(m80, "val35", "pct_max_gt_095")[0]],
                yerr=[st(m55, "val35", "pct_max_gt_095")[1], st(m80, "val35", "pct_max_gt_095")[1]],
                fmt="o-", color="#DC2626", lw=2.0, ms=7.0, capsize=4.0, label="Mean L_btgd (3s)")
    ax.errorbar([0.55], [st(px55, "val35", "pct_max_gt_095")[0]], yerr=[st(px55, "val35", "pct_max_gt_095")[1]],
                fmt="s", color="#EA580C", ms=7.5, capsize=4.0, zorder=5, label="Per-pixel 0.55 (0.03%)")
    ax.axvline(np.log(2), color="#15803D", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Target Entropy H_t [nats]", fontsize=8.8)
    ax.set_ylabel("Near-One-Hot Pixels (max > 0.95) [%]", fontsize=8.8)
    ax.set_title("(b) Saturation vs. Idealized Estimate", fontsize=9.3, fontweight="bold")
    ax.set_xlim(0.38, 0.96); ax.set_ylim(-6, 108)
    ax.legend(fontsize=6.4, loc="center right", bbox_to_anchor=(0.99, 0.56), framealpha=0.92)
    ax.grid(alpha=0.22, ls="--")

    # Panel (c): Clean PSNR trade-off (val35 & eval15)
    ax = axes[2]
    ax.axhline(st(iso, "val35", "psnr")[0], color="#475569", ls="-.", lw=1.25, label="IsupOnly val35 (21.92)")
    ax.axhline(st(unb, "val35", "psnr")[0], color="#991B1B", ls=":", lw=1.45, label="Unbounded val35 (21.96)")
    ax.errorbar(ht_pts, [st(m55, "val35", "psnr")[0], st(m80, "val35", "psnr")[0]],
                yerr=[st(m55, "val35", "psnr")[1], st(m80, "val35", "psnr")[1]],
                fmt="o-", color="#0F294A", lw=2.0, ms=7.0, capsize=4.0, label="Mean L_btgd val35")
    ax.errorbar(ht_pts, [st(m55, "eval15", "psnr")[0], st(m80, "eval15", "psnr")[0]],
                yerr=[st(m55, "eval15", "psnr")[1], st(m80, "eval15", "psnr")[1]],
                fmt="^-", color="#15803D", lw=1.8, ms=6.8, capsize=4.0, label="Mean L_btgd eval15")
    ax.errorbar([0.55], [st(px55, "val35", "psnr")[0]], yerr=[st(px55, "val35", "psnr")[1]],
                fmt="s", color="#EA580C", ms=7.2, capsize=4.0, zorder=5, label="Px-0.55 val35 (21.80)")
    ax.axvline(np.log(2), color="#15803D", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Target Entropy H_t [nats]", fontsize=8.8)
    ax.set_ylabel("PSNR [dB] (3-seed mean ± std)", fontsize=8.8)
    ax.set_title("(c) Clean Fidelity (3-Seed)", fontsize=9.3, fontweight="bold")
    ax.set_xlim(0.38, 0.96); ax.set_ylim(20.1, 22.6)
    ax.legend(fontsize=5.8, loc="center", bbox_to_anchor=(0.50, 0.50), ncol=2, framealpha=0.95)
    ax.grid(alpha=0.22, ls="--")

    plt.tight_layout(pad=0.8)
    p = os.path.join(OUT, "btgd_ht_curve_clean.png")
    fig.savefig(p, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {p} ({Image.open(p).size})")


def make_fig05_clean():
    """Build crisp 5-col Fig. 5 from day8_qualitative_sota.png (drops L_MIR col, renames Clean D -> HybridMIRNet)."""
    src = os.path.join(ROOT, "Results", "day8_qualitative_sota.png")
    im = Image.open(src).convert("RGB")
    arr = np.array(im)
    H, W = arr.shape[:2]

    # Locate the 3 horizontal image rows & 6 columns automatically by detecting non-white pixel strips
    is_fg = (arr.mean(axis=2) < 245)
    # Remove thin matplotlib text rows: keep rows with >45% foreground width
    row_dens = is_fg.mean(axis=1)
    row_mask = row_dens > 0.45
    r_spans = []
    in_r = False
    for y in range(H):
        if row_mask[y] and not in_r:
            y0, in_r = y, True
        elif not row_mask[y] and in_r:
            if y - y0 > 120:
                r_spans.append((y0, y))
            in_r = False
    if in_r and H - y0 > 120:
        r_spans.append((y0, H))

    # Detect 6 column x-spans from row 0
    y0, y1 = r_spans[0]
    col_dens = is_fg[y0:y1, :].mean(axis=0)
    col_mask = col_dens > 0.45
    c_spans = []
    in_c = False
    for x in range(W):
        if col_mask[x] and not in_c:
            x0, in_c = x, True
        elif not col_mask[x] and in_c:
            if x - x0 > 150:
                c_spans.append((x0, x))
            in_c = False
    if in_c and W - x0 > 150:
        c_spans.append((x0, W))

    print(f"Detected {len(r_spans)} rows, {len(c_spans)} cols: {r_spans} | {c_spans}")
    assert len(r_spans) == 3 and len(c_spans) == 6, "Unexpected grid geometry in day8_qualitative_sota.png"

    # Keep columns 0 (Raw), 1 (HybridMIRNet), 3 (L_RST), 4 (Retinexformer), 5 (GT) -> DROP col 2 (L_MIR)!
    keep_cols = [0, 1, 3, 4, 5]
    headers = ["Raw Input", "HybridMIRNet\n(32.56M)", "L_RST\n(2.89M)", "Retinexformer\n(LOL-v1)", "Ground Truth\n(Reference)"]
    row_labels = ["LOL eval15\n#146", "LOL eval15\n#780", "LOL-v2\nstrict-14 #00705"]

    cw = c_spans[0][1] - c_spans[0][0]
    ch = r_spans[0][1] - r_spans[0][0]
    gap = 18
    left_pad = 225
    top_pad = 105
    canvas_w = left_pad + len(keep_cols) * cw + (len(keep_cols) - 1) * gap + 20
    canvas_h = top_pad + len(r_spans) * ch + (len(r_spans) - 1) * gap + 18

    out = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    f_hdr = ImageFont.truetype(r"C:\Windows\Fonts\timesbd.ttf", 40)
    f_hdr_b = ImageFont.truetype(r"C:\Windows\Fonts\timesbd.ttf", 42)
    f_row = ImageFont.truetype(r"C:\Windows\Fonts\timesbd.ttf", 34)

    for ci, orig_ci in enumerate(keep_cols):
        cx0, cx1 = c_spans[orig_ci]
        dx = left_pad + ci * (cw + gap)
        hdr = headers[ci]
        fnt = f_hdr_b if "L_RST" in hdr else f_hdr
        col = (15, 41, 74) if "L_RST" in hdr else (17, 24, 39)
        bb = draw.multiline_textbbox((0, 0), hdr, font=fnt, align="center", spacing=4)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.multiline_text((dx + (cw - tw) // 2, (top_pad - th) // 2 - 4), hdr, font=fnt, fill=col, align="center", spacing=4)

        for ri, (ry0, ry1) in enumerate(r_spans):
            crop = im.crop((cx0, ry0, cx1, ry1)).resize((cw, ch), Image.LANCZOS)
            dy = top_pad + ri * (ch + gap)
            out.paste(crop, (dx, dy))
            if ci == 0:
                rl = row_labels[ri]
                bb2 = draw.multiline_textbbox((0, 0), rl, font=f_row, align="center", spacing=5)
                rw, rh = bb2[2] - bb2[0], bb2[3] - bb2[1]
                draw.multiline_text(((left_pad - rw) // 2, dy + (ch - rh) // 2), rl, font=f_row, fill=(17, 24, 39), align="center", spacing=5)

    p = os.path.join(OUT, "fig05_qualitative_clean.png")
    out.save(p)
    print(f"Saved {p} ({out.size})")


if __name__ == "__main__":
    make_fig01_simple()
    make_fig03_clean()
    make_fig05_clean()
