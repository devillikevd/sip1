"""Generate publication-grade 3-panel n=50 multi-sigma Gaussian noise robustness curve."""
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(r"d:\sip project submission")
d = json.load(open("Results/btgd_multinoise_n50_wilcoxon.json"))
sigmas = d["sigmas"]
xs = np.array(sigmas)
summ = d["summary"]

styles = [
    ("Bounded080", "L_btgd Mean 0.80 (0.0% sat)", "#1D4ED8", "o-", 2.2, 6.0, 5),
    ("Bounded055", "L_btgd Mean 0.55 (23.5% sat)", "#0D9488", "s--", 1.5, 4.8, 4),
    ("PerPixel055", "L_btgd,px Per-Px 0.55 (0.03% sat)", "#EA580C", "^:", 1.5, 5.2, 3),
    ("IsupOnly", "IsupOnly (unreg., 0.0% sat)", "#475569", "d-.", 1.7, 5.2, 3),
    ("Unbounded", "Unbounded L_gdiv (94.0% sat)", "#DC2626", "x-", 1.9, 6.0, 4),
]

fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), dpi=260)

for ax, (mk, yl, ttl) in zip(axes, [
    ("psnr", "PSNR [dB] ↑ (n=50, 3-seed avg)", "(a) Noise PSNR Robustness"),
    ("ssim", "SSIM ↑ (n=50, 3-seed avg)", "(b) Noise SSIM Robustness"),
    ("lpips", "AlexNet LPIPS ↓ (n=50, 3-seed avg)", "(c) Noise LPIPS Robustness"),
]):
    for key, lbl, col, fmt, lw, ms, zo in styles:
        m = np.array([summ[key][str(s)][mk]["mean"] for s in sigmas])
        sd = np.array([summ[key][str(s)][mk]["std"] for s in sigmas])
        ax.plot(xs, m, fmt, color=col, lw=lw, ms=ms, label=lbl, zorder=zo)
        if key in ("Bounded080", "Unbounded"):
            ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.12, zorder=1)
    if mk == "ssim":
        for sv in (0.02, 0.03, 0.05, 0.08):
            y0 = summ["Bounded080"][str(sv)]["ssim"]["mean"]
            ax.text(sv, y0 + 0.024, "***", ha="center", va="bottom", fontsize=7.5, color="#1D4ED8", fontweight="bold")
    if mk == "psnr":
        for sv in (0.03, 0.05, 0.08):
            y0 = summ["Bounded080"][str(sv)]["psnr"]["mean"]
            ax.text(sv, y0 + 0.55, "*" if sv == 0.08 else "***", ha="center", va="bottom", fontsize=7.5, color="#1D4ED8", fontweight="bold")
    ax.set_xlabel("Gaussian Noise σ (input scale [0, 1])", fontsize=8.4)
    ax.set_ylabel(yl, fontsize=8.4)
    ax.set_title(ttl, fontsize=9.2, fontweight="bold")
    ax.set_xticks(sigmas)
    ax.set_xticklabels([str(s) for s in sigmas], fontsize=7.6)
    ax.grid(alpha=0.25, ls="--")

handles, leg_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=7.6, frameon=True)
plt.tight_layout(pad=0.85, rect=[0, 0, 1, 0.96])
out_p = "paper_figures/focused/fig_multinoise_n50.png"
fig.savefig(out_p, dpi=260, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {out_p}")
