"""Generate crisp focused-manuscript visual assets (CPU-only, OPENBLAS_NUM_THREADS=1).

Outputs into paper_figures/focused/:
  - eq1_isup.png, eq2_iaux_snr.png, eq3_btgd.png, eq4_btgd_px.png (400 DPI CM LaTeX mathtext)
  - fig11_ablation_clean.png (2-panel clean ablation, overlap-polluted panel (c) removed)
  - fig02_arch_master_clean.png (updates '17.06 GMACs' -> '12.15 GMACs' cleanly)
"""
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_figures", "focused")
os.makedirs(OUT, exist_ok=True)


def make_equations():
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.family"] = "serif"
    eqs = [
        ("eq1_isup.png", r"$\mathcal{L}_{\mathrm{isup}} = \left\| L - \mathrm{clamp}\!\left(\frac{B_9(\max_c I)}{B_9(\max_c I_{\mathrm{gt}}) + 0.05},\; 0.02,\; 1\right) \right\|_1$", 13.0, (4.3, 0.72)),
        ("eq2_iaux_snr.png", r"$\mathcal{L}_{\mathrm{iaux}} = \| I_{il} - I_{\mathrm{gt}} \|_1, \qquad M_{\mathrm{snr}} = \frac{s}{s + 1}$", 13.0, (4.3, 0.56)),
        ("eq3_btgd.png", r"$\mathcal{L}_{\mathrm{btgd}} = \left( \mathbb{E}_p\!\left[ H(W_s \mid p) \right] - H_t \right)^2 - H(\mu_W)$", 13.0, (4.3, 0.52)),
        ("eq4_btgd_px.png", r"$\mathcal{L}_{\mathrm{btgd,px}} = \mathbb{E}_p\!\left[ \left( H(W_s \mid p) - H_t \right)^2 \right] - H(\mu_W)$", 13.0, (4.3, 0.52)),
    ]
    for fn, tex, fs, sz in eqs:
        fig = plt.figure(figsize=sz, dpi=400, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], facecolor="white")
        ax.axis("off")
        ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fs, color="#111827")
        p = os.path.join(OUT, fn)
        fig.savefig(p, dpi=400, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        plt.close(fig)
        print(f"Saved {p} ({Image.open(p).size})")


def make_fig11_clean():
    comp_path = os.path.join(ROOT, "experiments", "eval_results", "comprehensive_eval.json")
    comp = json.load(open(comp_path, encoding="utf-8"))

    def _agg3(cfg, split, metric):
        vals = [comp[f"{cfg}_15ep_s{s}"]["splits"][split]["summary"][metric] for s in (42, 123, 456)]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.2, 3.25), dpi=280)
    plt.subplots_adjust(wspace=0.25)
    labels = ["B\nMIRNet", "C\nSeq.", "D\nFull AFF", "E\nNo-Curve", "F\n1/3 Avg", "G\n1×1 Cat"]
    xi = np.arange(len(labels))

    def _vals(split, metric):
        ms, es = zip(*[_agg3(c, split, metric) for c in ("B", "C", "D", "E", "F", "G")])
        return list(ms), list(es)

    v_m, v_e = _vals("val35", "psnr")
    e_m, e_e = _vals("eval15", "psnr")
    b1 = ax0.bar(xi - 0.19, v_m, width=0.36, yerr=v_e, capsize=2.8, color="#2563EB", edgecolor="#1E293B", lw=0.65, label="val35 (n=35)")
    b2 = ax0.bar(xi + 0.19, e_m, width=0.36, yerr=e_e, capsize=2.8, color="#DC2626", edgecolor="#1E293B", lw=0.65, label="eval15 (n=15)")
    for b, v, err in list(zip(b1, v_m, v_e)) + list(zip(b2, e_m, e_e)):
        ax0.text(b.get_x() + b.get_width() / 2, v + err + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax0.set_xticks(xi); ax0.set_xticklabels(labels, fontsize=7.0)
    ax0.set_ylim(17.2, 23.2); ax0.set_ylabel("PSNR (dB) ↑", fontsize=8.8)
    ax0.set_title("(a) Controlled 15-Epoch Ablations: PSNR (3 seeds)", fontsize=9.2, fontweight="bold")
    ax0.legend(fontsize=7.3, loc="upper right", ncol=2, frameon=True)
    ax0.grid(axis="y", ls=":", alpha=0.45); ax0.tick_params(labelsize=7.5)

    vl_m, vl_e = _vals("val35", "lpips")
    el_m, el_e = _vals("eval15", "lpips")
    b3 = ax1.bar(xi - 0.19, vl_m, width=0.36, yerr=vl_e, capsize=2.8, color="#059669", edgecolor="#1E293B", lw=0.65, label="val35 (n=35)")
    b4 = ax1.bar(xi + 0.19, el_m, width=0.36, yerr=el_e, capsize=2.8, color="#D97706", edgecolor="#1E293B", lw=0.65, label="eval15 (n=15)")
    for b, v, err in list(zip(b3, vl_m, vl_e)) + list(zip(b4, el_m, el_e)):
        ax1.text(b.get_x() + b.get_width() / 2, v + err + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax1.set_xticks(xi); ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylim(0.16, 0.33); ax1.set_ylabel("AlexNet LPIPS ↓", fontsize=8.8)
    ax1.set_title("(b) Controlled 15-Epoch Ablations: LPIPS (3 seeds)", fontsize=9.2, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="upper right", ncol=2, frameon=True)
    ax1.grid(axis="y", ls=":", alpha=0.45); ax1.tick_params(labelsize=7.5)

    p = os.path.join(OUT, "fig11_ablation_clean.png")
    fig.savefig(p, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {p} ({Image.open(p).size})")


def make_fig02_clean():
    """Patch only the legacy '17.06 GMACs' label in fig02_arch_master.png -> '12.15 GMACs' cleanly."""
    src = os.path.join(ROOT, "paper_figures", "ieee_v2", "fig02_arch_master.png")
    im = Image.open(src).convert("RGB")
    arr = np.array(im)
    # Locate the top banner green zone title text bounding box:
    # "(a) Stage 1: Dilated Illumination & Curve Estimator (74,317 params, 17.06 GMACs)"
    # Save a tight preview band first so exact coordinates can be verified visually if needed.
    # For clean regeneration, use exact background color sampled at top-left inside Stage-1 box.
    H, W = arr.shape[:2]
    # Region covering title line inside Stage-1 green dashed box (top ~5-11%, x ~55-70%)
    bg = tuple(int(v) for v in arr[int(H * 0.055), int(W * 0.15)])
    print(f"fig02 size=({W},{H}), Stage-1 bg={bg}")
    # Cleanly repaint the exact '17.06 GMACs)' title text area and draw '12.15 GMACs)' in matching bold serif.
    draw = ImageDraw.Draw(im)
    # In _fig02_title_check.png crop (x: 0.50W..0.72W, y: 0.03H..0.11H), '17.06' sits around 0.525W..0.562W, y: 0.044H..0.068H
    x0, y0, x1, y1 = int(W * 0.526), int(H * 0.041), int(W * 0.606), int(H * 0.072)
    draw.rectangle([x0, y0, x1, y1], fill=bg)
    # Render exact matching bold serif matplotlib text overlay cleanly
    fig = plt.figure(figsize=(2.4, 0.5), dpi=280, facecolor=tuple(v / 255.0 for v in bg))
    ax = fig.add_axes([0, 0, 1, 1], facecolor=tuple(v / 255.0 for v in bg))
    ax.axis("off")
    ax.text(0.0, 0.5, "12.15 GMACs)", ha="left", va="center", fontsize=11.0, fontweight="bold", family="serif", color="#365314")
    tmp = os.path.join(OUT, "_tmp_gmac.png")
    fig.savefig(tmp, dpi=280, bbox_inches="tight", pad_inches=0.01, facecolor=tuple(v / 255.0 for v in bg))
    plt.close(fig)
    # Use font directly for exact crisp pixel match instead of scaled PNG
    fnt = ImageFont.truetype(r"C:\Windows\Fonts\timesbd.ttf", 35)
    im = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(im)
    # Tightly cover just '17.06' (leaving 'GMACs)' untouched? Better replace '17.06' only so kerning is flawless!)
    sub = arr[int(H * 0.040):int(H * 0.072), int(W * 0.50):int(W * 0.61)]
    # Find dark green pixels belonging to '17.06' (first token left of 'GMACs')
    mask = (sub[:, :, 1] < 180)
    cols = np.where(mask.any(axis=0))[0]
    # Split on wide whitespace gap between 'rams,' and '17.06' and 'GMACs)'
    gaps = np.where(np.diff(cols) > 10)[0]
    tok_boxes = []
    start = 0
    for g in list(gaps) + [len(cols) - 1]:
        tok_boxes.append((cols[start], cols[g]))
        start = g + 1
    print("Detected token x-spans inside 0.50W..0.61W:", tok_boxes)
    if len(tok_boxes) >= 2:
        tx0 = int(W * 0.50) + tok_boxes[1][0] - 2
        tx1 = int(W * 0.50) + tok_boxes[1][1] + 2
        rows = np.where(mask[:, tok_boxes[1][0]:tok_boxes[1][1]+1].any(axis=1))[0]
        ty0 = int(H * 0.040) + int(rows[0]) - 2
        ty1 = int(H * 0.040) + int(rows[-1]) + 2
        draw.rectangle([tx0, ty0, tx1, ty1], fill=bg)
        # Fit font size so '12.15' height matches '17.06' height exactly
        target_h = int(rows[-1] - rows[0])
        best_sz = 34
        for sz in range(26, 48):
            f_try = ImageFont.truetype(r"C:\Windows\Fonts\timesbd.ttf", sz)
            bb = draw.textbbox((0, 0), "12.15", font=f_try)
            if (bb[3] - bb[1]) <= target_h + 1:
                best_sz = sz
        fnt = ImageFont.truetype(r"C:\Windows\Fonts\timesbd.ttf", best_sz)
        bb = draw.textbbox((0, 0), "12.15", font=fnt)
        draw.text(((tx0 + tx1 - (bb[2] - bb[0])) // 2, ty0 + 2 - bb[1]), "12.15", font=fnt, fill=(54, 83, 20))
    out_p = os.path.join(OUT, "fig02_arch_master_clean.png")
    im.save(out_p)
    for junk in (tmp, os.path.join(OUT, "_fig02_title_check.png"), os.path.join(OUT, "_fig02_after.png")):
        if os.path.isfile(junk): os.remove(junk)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    make_equations()
    make_fig11_clean()
    make_fig02_clean()
