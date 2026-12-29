"""Generate unified-naming, print-readable v4 figures matching the text 1-to-1.

Unified names used everywhere (figures + tables + prose):
  Models:   L_RST (2.89M)   and   HybridMIRNet (32.56M)
  Arms:     No gate loss (w=0.00), Unbounded (w=0.05),
            Target-Entropy 0.55 (w=0.08), Target-Entropy 0.80 (w=0.08),
            Per-Px 0.55 (w=0.08)

Outputs:
  - paper_figures/focused/fig_cross_arch_v4.png
  - paper_figures/focused/btgd_ht_curve_v4.png
  - paper_figures/focused/fig_multinoise_delta_v4.png   (delta plots, zero overlap!)
  - paper_figures/focused/fig_pg_noise_v4.png
  - paper_figures/focused/fig_skip_intv_3seed_v4.png    (3-seed L_RST + HMIR + I_m skip!)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.makedirs("paper_figures/focused", exist_ok=True)

ep = json.load(open("Results/uniform_ep30_and_eval15_noise.json", encoding="utf-8"))
hmir = json.load(open("Results/hybridmirnet_32m_btgd.json", encoding="utf-8"))
cpg = json.load(open("Results/causal_gate_and_pg_noise.json", encoding="utf-8"))
v4 = json.load(open("Results/v4_skip_intv_and_dhash.json", encoding="utf-8"))
cl = ep["lrst_ep30_clean"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
})

# ---- 1. fig_cross_arch_v4.png (unified labels) ----
fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.95), constrained_layout=False)
x = np.arange(3)
w = 0.34
lbls = ["No gate loss\n(w=0.00)", "Unbounded\n(w=0.05)", "Target-Ent. 0.80\n(w=0.08)"]
lrst_k = ["IsupOnly", "Unbounded", "Bounded080"]
hmir_k = ["HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"]
panels = [
    ("pct_max_gt_095", "Near-One-Hot (max>0.95) [%]", "(a) Gate Saturation (val35)", (0, 114), "{:.1f}%", "{:.2f}%"),
    ("ssim", "SSIM ↑ (val35)", "(b) Structural Fidelity (val35)", (0.820, 0.858), "{:.4f}", "{:.4f}"),
    ("psnr", "PSNR [dB] ↑ (eval15)", "(c) eval15 Clean PSNR", (18.9, 21.15), "{:.2f}", "{:.2f}"),
]
for ax, (mk, yl, ti, ylim, fl, fh) in zip(axes, panels):
    split = "eval15" if "eval15" in ti else "val35"
    lm = [cl[k][split + "_mean"][mk] for k in lrst_k]
    ls = [float(np.std([r[split][mk] for r in cl[k]["per_seed"]], ddof=1)) for k in lrst_k]
    hv = [hmir[k][split][mk] for k in hmir_k]
    b1 = ax.bar(x - w / 2, lm, w, yerr=ls, capsize=3.5, color="#2563EB", edgecolor="#0F294A", lw=0.7, label="L_RST 2.89M (Ep30, 3 seeds)")
    b2 = ax.bar(x + w / 2, hv, w, color="#F97316", edgecolor="#9A3412", lw=0.7, label="HybridMIRNet 32.56M (Ep20, s42)")
    pad = (ylim[1] - ylim[0]) * 0.025
    for rect, er, val in zip(b1, ls, lm):
        ax.text(rect.get_x() + rect.get_width() / 2, val + er + pad, fl.format(val) if val > 0.01 else "0.0%", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    for rect, val in zip(b2, hv):
        ax.text(rect.get_x() + rect.get_width() / 2, val + pad, fh.format(val) if val > 0.01 else "0.0%", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.0); ax.set_ylim(*ylim); ax.set_ylabel(yl); ax.set_title(ti)
    ax.grid(True, axis="y", alpha=0.28, ls="--")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.5)
fig.subplots_adjust(left=0.065, right=0.99, top=0.78, bottom=0.19, wspace=0.28)
fig.savefig("paper_figures/focused/fig_cross_arch_v4.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 2. btgd_ht_curve_v4.png (unified labels, no {0, ln 2}!) ----
fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.95), constrained_layout=False)
hts = [0.55, 0.80]
m_h = [cl["Bounded055"]["val35_mean"]["pixel_ent"], cl["Bounded080"]["val35_mean"]["pixel_ent"]]
s_h = [float(np.std([r["val35"]["pixel_ent"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
px_h = cl["PerPixel055"]["val35_mean"]["pixel_ent"]
px_hs = float(np.std([r["val35"]["pixel_ent"] for r in cl["PerPixel055"]["per_seed"]], ddof=1))
ax = axes[0]
ax.plot([0.45, 0.88], [0.45, 0.88], "--", color="#64748B", lw=1.3, label="Target H = H_t")
ax.axhline(cl["IsupOnly"]["val35_mean"]["pixel_ent"], ls=":", color="#1E293B", lw=1.5, label="No gate loss (1.08)")
ax.axhline(cl["Unbounded"]["val35_mean"]["pixel_ent"], ls=":", color="#DC2626", lw=1.5, label="Unbounded (0.03)")
ax.errorbar(hts, m_h, yerr=s_h, fmt="s-", color="#2563EB", lw=2.0, ms=6.4, capsize=4, label="Target-Ent. (3s)")
ax.errorbar([0.55], [px_h], yerr=[px_hs], fmt="^", color="#EA580C", ms=7.4, capsize=4, zorder=5, label="Per-Px 0.55")
ax.set_xlim(0.43, 0.90); ax.set_ylim(-0.05, 1.24)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("Measured H [nats]"); ax.set_title("(a) Entropy Tracking (val35)")
ax.grid(True, alpha=0.28, ls="--"); ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=True, framealpha=0.95, fontsize=7.0)

ax = axes[1]
m_sat = [cl["Bounded055"]["val35_mean"]["pct_max_gt_095"], cl["Bounded080"]["val35_mean"]["pct_max_gt_095"]]
s_sat = [float(np.std([r["val35"]["pct_max_gt_095"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
ax.axhline(cl["Unbounded"]["val35_mean"]["pct_max_gt_095"], ls=":", color="#DC2626", lw=1.5, label="Unbounded (94.0%)")
ax.axhline(0.0, ls=":", color="#1E293B", lw=1.5, label="No gate loss (0.0%)")
ax.errorbar(hts, m_sat, yerr=s_sat, fmt="s-", color="#DC2626", lw=2.0, ms=6.4, capsize=4, label="Target-Ent. (3s)")
ax.plot([0.55], [cl["PerPixel055"]["val35_mean"]["pct_max_gt_095"]], "^", color="#EA580C", ms=7.4, zorder=5, label="Per-Px 0.55 (0.03%)")
ax.set_xlim(0.43, 0.90); ax.set_ylim(-4, 108)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("Near-One-Hot (max>0.95) [%]"); ax.set_title("(b) Empirical Gate Saturation")
ax.grid(True, alpha=0.28, ls="--"); ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=True, framealpha=0.95, fontsize=7.0)

ax = axes[2]
m_pv = [cl["Bounded055"]["val35_mean"]["psnr"], cl["Bounded080"]["val35_mean"]["psnr"]]
s_pv = [float(np.std([r["val35"]["psnr"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
m_pe = [cl["Bounded055"]["eval15_mean"]["psnr"], cl["Bounded080"]["eval15_mean"]["psnr"]]
s_pe = [float(np.std([r["eval15"]["psnr"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
ax.axhline(cl["IsupOnly"]["val35_mean"]["psnr"], ls=":", color="#1E293B", lw=1.5, label="No gate loss (val35)")
ax.axhline(cl["Unbounded"]["val35_mean"]["psnr"], ls=":", color="#DC2626", lw=1.5, label="Unbounded (val35)")
ax.errorbar(hts, m_pv, yerr=s_pv, fmt="s-", color="#0F294A", lw=2.0, ms=6.4, capsize=4, label="Target-Ent. (val35)")
ax.errorbar(hts, m_pe, yerr=s_pe, fmt="^-", color="#059669", lw=1.8, ms=6.4, capsize=4, label="Target-Ent. (eval15)")
ax.plot([0.55], [cl["PerPixel055"]["val35_mean"]["psnr"]], "^", color="#EA580C", ms=7.4, zorder=5, label="Per-Px 0.55 (val35)")
ax.set_xlim(0.43, 0.90); ax.set_ylim(20.1, 22.35)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("PSNR [dB] (3-seed ± std)"); ax.set_title("(c) Clean Fidelity (Ep30)")
ax.grid(True, alpha=0.28, ls="--"); ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.45), frameon=True, framealpha=0.95, fontsize=6.9)
fig.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.19, wspace=0.27)
fig.savefig("paper_figures/focused/btgd_ht_curve_v4.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 3. fig_multinoise_delta_v4.png (NON-OVERLAPPING DELTA PLOT on eval15 ONLY!) ----
sigs = [0.01, 0.02, 0.03, 0.05, 0.08]
sm = ep["lrst_ep30_eval15_noise"]["summary"]
wt = {t["test"]: t for t in ep["lrst_ep30_eval15_noise"]["wilcoxon_holm_20"]}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.85), constrained_layout=False)

for ax, mk, yl, ti, ylim in [
    (axes[0], "psnr", "Δ PSNR vs. Reference [dB] ↑", "(a) eval15 Δ PSNR (Target-Ent. 0.80 − Ref.)", (-0.25, 0.68)),
    (axes[1], "ssim", "Δ SSIM vs. Reference ↑", "(b) eval15 Δ SSIM (Target-Ent. 0.80 − Ref.)", (-0.013, 0.021)),
]:
    xs = np.arange(len(sigs))
    for i, (ref, rlbl, col) in enumerate([("Unbounded", "vs. Unbounded (w=0.05)", "#DC2626"), ("IsupOnly", "vs. No gate loss (w=0.00)", "#2563EB")]):
        diffs = [wt[f"B080 vs {ref} s={s} {mk.upper()}"]["diff"] for s in sigs]
        sigs_f = [wt[f"B080 vs {ref} s={s} {mk.upper()}"]["sig_005"] for s in sigs]
        bars = ax.bar(xs + (i - 0.5) * 0.34, diffs, 0.32, color=col, edgecolor="#0F172A", lw=0.65, label=rlbl)
        for rect, val, sg in zip(bars, diffs, sigs_f):
            dy = (ylim[1] - ylim[0]) * 0.022
            va = "bottom" if val >= 0 else "top"
            txt = f"{val:+.2f}" if mk == "psnr" else f"{val:+.3f}"
            if sg:
                txt += "*"
            ax.text(rect.get_x() + rect.get_width() / 2, val + (dy if val >= 0 else -dy), txt, ha="center", va=va, fontsize=6.9, fontweight="bold" if sg else "normal")
    ax.axhline(0, color="#0F172A", lw=1.0)
    ax.set_xticks(xs); ax.set_xticklabels([f"σ={s:.2f}" for s in sigs], fontsize=8.3)
    ax.set_ylim(*ylim); ax.set_ylabel(yl); ax.set_title(ti)
    ax.grid(True, axis="y", alpha=0.28, ls="--")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.4)
fig.subplots_adjust(left=0.075, right=0.99, top=0.78, bottom=0.17, wspace=0.24)
fig.savefig("paper_figures/focused/fig_multinoise_delta_v4.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 4. fig_pg_noise_v4.png (unified labels) ----
lpg = cpg["lrst_ep30_pg_eval15"]["summary"]
hpg = cpg["hmir_ep20_pg_eval15"]["summary"]
rks = ["PG_low", "PG_med", "PG_high"]
rlbls = ["PG-Low\n(a=.002, b=.008)", "PG-Med\n(a=.008, b=.015)", "PG-High\n(a=.020, b=.025)"]
x = np.arange(3); w = 0.25
fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.85), constrained_layout=False)
for i, (ak, al, col) in enumerate([("IsupOnly", "No gate loss", "#64748B"), ("Bounded080", "Target-Ent. 0.80", "#2563EB"), ("Unbounded", "Unbounded", "#DC2626")]):
    ms = [lpg[ak][r]["psnr"] for r in rks]; es = [lpg[ak][r]["psnr_std"] for r in rks]
    bars = axes[0].bar(x + (i - 1) * w, ms, w, yerr=es, capsize=3.5, color=col, edgecolor="#0F172A", lw=0.65, label=al)
    for rect, m, e in zip(bars, ms, es):
        axes[0].text(rect.get_x() + rect.get_width() / 2, m + e + 0.12, f"{m:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels(rlbls); axes[0].set_ylim(13.6, 21.1)
axes[0].set_ylabel("PSNR [dB] (3-seed ± std) ↑"); axes[0].set_title("(a) L_RST 2.89M (eval15, Ep30)"); axes[0].grid(True, axis="y", alpha=0.28, ls="--")
for i, (ak, al, col) in enumerate([("HMIR_IsupOnly", "No gate loss", "#64748B"), ("HMIR_Bounded080", "Target-Ent. 0.80", "#2563EB"), ("HMIR_Unbounded", "Unbounded", "#DC2626")]):
    ms = [hpg[ak][r]["psnr"] for r in rks]
    bars = axes[1].bar(x + (i - 1) * w, ms, w, color=col, edgecolor="#0F172A", lw=0.65, label=al)
    for rect, m in zip(bars, ms):
        axes[1].text(rect.get_x() + rect.get_width() / 2, m + 0.08, f"{m:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
axes[1].set_xticks(x); axes[1].set_xticklabels(rlbls); axes[1].set_ylim(15.8, 20.3)
axes[1].set_ylabel("PSNR [dB] (s42) ↑"); axes[1].set_title("(b) HybridMIRNet 32.56M (eval15, Ep20)"); axes[1].grid(True, axis="y", alpha=0.28, ls="--")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.4)
fig.subplots_adjust(left=0.065, right=0.99, top=0.78, bottom=0.20, wspace=0.20)
fig.savefig("paper_figures/focused/fig_pg_noise_v4.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 5. fig_skip_intv_3seed_v4.png (3-seed L_RST + HMIR s42 + I_m skip + dI only!) ----
modes = ["natural", "skip_only_Im", "uniform", "raw", "backbone", "illum", "noskip_natural"]
mlbls = ["Learned\nGate", "I_m Only\n(ΔI=0)", "Uniform\n(1/3,1/3,1/3)", "Raw\n(1,0,0)", "Backbone\n(0,1,0)", "Illum.\n(0,0,1)", "ΔI Only\n(I_m=0)"]
x = np.arange(len(modes)); w = 0.26
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.05), constrained_layout=False)

# (a) HybridMIRNet s42
hs = v4["hmir_s42_skip_intv_e15_s005"]
for i, (ak, al, col) in enumerate([("HMIR_IsupOnly", "No gate loss", "#64748B"), ("HMIR_Bounded080", "Target-Ent. 0.80", "#2563EB"), ("HMIR_Unbounded", "Unbounded", "#DC2626")]):
    ys = [hs[ak][m]["psnr"] for m in modes]
    bars = axes[0].bar(x + (i - 1) * w, ys, w, color=col, edgecolor="#0F172A", lw=0.6, label=al)
    for rect, v in zip(bars, ys):
        axes[0].text(rect.get_x() + rect.get_width() / 2, v + 0.16, f"{v:.1f}", ha="center", va="bottom", fontsize=4.85, fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels(mlbls, fontsize=7.0); axes[0].set_ylim(5.4, 18.6)
axes[0].set_ylabel("PSNR [dB] ↑"); axes[0].set_title("(a) HybridMIRNet 32.56M (eval15, s42, σ=0.05)"); axes[0].grid(True, axis="y", alpha=0.28, ls="--")

# (b) L_RST 3-seed mean +/- std
ls_ = v4["lrst_3seed_skip_intv_e15_s005"]
for i, (ak, al, col) in enumerate([("IsupOnly", "No gate loss", "#64748B"), ("Bounded080", "Target-Ent. 0.80", "#2563EB"), ("Unbounded", "Unbounded", "#DC2626")]):
    ms = [ls_[ak][m]["mean"] for m in modes]
    es = [ls_[ak][m]["std"] for m in modes]
    bars = axes[1].bar(x + (i - 1) * w, ms, w, yerr=es, capsize=2.5, color=col, edgecolor="#0F172A", lw=0.6, label=al)
    for rect, m, e in zip(bars, ms, es):
        axes[1].text(rect.get_x() + rect.get_width() / 2, m + e + 0.18, f"{m:.1f}", ha="center", va="bottom", fontsize=4.85, fontweight="bold")
axes[1].set_xticks(x); axes[1].set_xticklabels(mlbls, fontsize=7.0); axes[1].set_ylim(5.4, 16.2)
axes[1].set_ylabel("PSNR [dB] (3-seed ± std) ↑"); axes[1].set_title("(b) L_RST 2.89M (eval15, 3 seeds, σ=0.05)"); axes[1].grid(True, axis="y", alpha=0.28, ls="--")

h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.4)
fig.subplots_adjust(left=0.055, right=0.99, top=0.78, bottom=0.19, wspace=0.18)
fig.savefig("paper_figures/focused/fig_skip_intv_3seed_v4.png", dpi=260, facecolor="white")
plt.close(fig)
print("Generated all 5 unified-naming v4 figures!")
