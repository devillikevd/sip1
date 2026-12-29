"""Generate larger-font, print-readable revised figures for the reframed 8-page manuscript.

- Drops the {0, ln 2} dashed heuristic curve from the H_t sweep figure.
- Adds NEW fig_causal_intervention.png (HMIR + L_RST forced-gate intervention @ sigma=0.05).
- Adds NEW fig_pg_noise_eval15.png (Poisson-Gaussian shot+read noise on L_RST & HMIR).
- Regenerates fig_multinoise_revised.png with enlarged, print-readable fonts.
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
cpg = json.load(open("Results/causal_gate_and_pg_noise.json", encoding="utf-8"))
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

# ---- 1. btgd_ht_curve_revised.png (NO {0, ln 2} heuristic!) ----
fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.95), constrained_layout=False)
hts = [0.55, 0.80]
m_h = [cl["Bounded055"]["val35_mean"]["pixel_ent"], cl["Bounded080"]["val35_mean"]["pixel_ent"]]
s_h = [float(np.std([r["val35"]["pixel_ent"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
px_h = cl["PerPixel055"]["val35_mean"]["pixel_ent"]
px_hs = float(np.std([r["val35"]["pixel_ent"] for r in cl["PerPixel055"]["per_seed"]], ddof=1))
h_isup = cl["IsupOnly"]["val35_mean"]["pixel_ent"]
h_unb = cl["Unbounded"]["val35_mean"]["pixel_ent"]

ax = axes[0]
xs_id = np.linspace(0.45, 0.88, 30)
ax.plot(xs_id, xs_id, "--", color="#64748B", lw=1.3, label="Target H = H_t")
ax.axhline(h_isup, ls=":", color="#1E293B", lw=1.4, label=f"No gate loss ({h_isup:.2f})")
ax.axhline(h_unb, ls=":", color="#DC2626", lw=1.4, label=f"Unbounded ({h_unb:.2f})")
ax.errorbar(hts, m_h, yerr=s_h, fmt="s-", color="#2563EB", lw=2.0, ms=6.2, capsize=4, label="Mean bounded (3s)")
ax.errorbar([0.55], [px_h], yerr=[px_hs], fmt="^", color="#EA580C", ms=7.2, capsize=4, zorder=5, label=f"Per-pixel 0.55")
ax.set_xlim(0.43, 0.90); ax.set_ylim(-0.05, 1.24)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("Measured H [nats]")
ax.set_title("(a) Entropy Tracking (val35)")
ax.grid(True, alpha=0.28, ls="--")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.35), frameon=True, framealpha=0.94, fontsize=6.9)

ax = axes[1]
m_sat = [cl["Bounded055"]["val35_mean"]["pct_max_gt_095"], cl["Bounded080"]["val35_mean"]["pct_max_gt_095"]]
s_sat = [float(np.std([r["val35"]["pct_max_gt_095"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
px_sat = cl["PerPixel055"]["val35_mean"]["pct_max_gt_095"]
ax.axhline(cl["Unbounded"]["val35_mean"]["pct_max_gt_095"], ls=":", color="#DC2626", lw=1.4, label="Unbounded (94.0%)")
ax.axhline(0.0, ls=":", color="#1E293B", lw=1.4, label="No gate loss (0.0%)")
ax.errorbar(hts, m_sat, yerr=s_sat, fmt="s-", color="#DC2626", lw=2.0, ms=6.2, capsize=4, label="Mean bounded (3s)")
ax.plot([0.55], [px_sat], "^", color="#EA580C", ms=7.2, zorder=5, label=f"Per-pixel 0.55 ({px_sat:.2f}%)")
ax.set_xlim(0.43, 0.90); ax.set_ylim(-4, 108)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("Near-One-Hot (max>0.95) [%]")
ax.set_title("(b) Empirical Gate Saturation")
ax.grid(True, alpha=0.28, ls="--")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=True, framealpha=0.94, fontsize=7.0)

ax = axes[2]
m_pv = [cl["Bounded055"]["val35_mean"]["psnr"], cl["Bounded080"]["val35_mean"]["psnr"]]
s_pv = [float(np.std([r["val35"]["psnr"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
m_pe = [cl["Bounded055"]["eval15_mean"]["psnr"], cl["Bounded080"]["eval15_mean"]["psnr"]]
s_pe = [float(np.std([r["eval15"]["psnr"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
ax.axhline(cl["IsupOnly"]["val35_mean"]["psnr"], ls=":", color="#1E293B", lw=1.4, label="No gate loss (val35)")
ax.axhline(cl["Unbounded"]["val35_mean"]["psnr"], ls=":", color="#DC2626", lw=1.4, label="Unbounded (val35)")
ax.errorbar(hts, m_pv, yerr=s_pv, fmt="s-", color="#0F294A", lw=2.0, ms=6.2, capsize=4, label="Bounded (val35)")
ax.errorbar(hts, m_pe, yerr=s_pe, fmt="^-", color="#059669", lw=1.8, ms=6.2, capsize=4, label="Bounded (eval15)")
ax.plot([0.55], [cl["PerPixel055"]["val35_mean"]["psnr"]], "^", color="#EA580C", ms=7.2, zorder=5, label="Per-pixel (val35)")
ax.set_xlim(0.43, 0.90); ax.set_ylim(20.1, 22.35)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("PSNR [dB] (3-seed ± std)")
ax.set_title("(c) Clean Fidelity (Ep30)")
ax.grid(True, alpha=0.28, ls="--")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.45), frameon=True, framealpha=0.94, fontsize=6.8)

fig.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.19, wspace=0.26)
fig.savefig("paper_figures/focused/btgd_ht_curve_revised.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 2. NEW fig_causal_intervention.png (HMIR + L_RST forced-gate @ sigma=0.05) ----
intv = cpg["intervention_eval15"]
modes = ["natural", "force_uniform", "force_raw", "force_backbone", "force_illum"]
mlbls = ["Learned\nGate", "Uniform\n(1/3,1/3,1/3)", "Pure Raw\n(1,0,0)", "Pure Back.\n(0,1,0)", "Pure Illum.\n(0,0,1)"]
x = np.arange(len(modes))
w = 0.25

fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.0), constrained_layout=False)
specs = [
    (axes[0], intv["hmir_ep20_s42"], [("HMIR_IsupOnly", "No gate loss", "#64748B"), ("HMIR_Bounded080", "Bounded (H_t=0.80)", "#2563EB"), ("HMIR_Unbounded", "Unbounded (hard)", "#DC2626")], "(a) HybridMIRNet 32.56M CNN (eval15, σ=0.05)", (9.2, 18.2)),
    (axes[1], intv["lrst_ep30_s42"], [("IsupOnly", "No gate loss", "#64748B"), ("Bounded080", "Bounded (H_t=0.80)", "#2563EB"), ("Unbounded", "Unbounded (hard)", "#DC2626")], "(b) Restormer-Hybrid 2.89M (eval15, s42, σ=0.05)", (10.5, 15.2)),
]
for ax, src, arms_s, title, ylim in specs:
    for i, (ak, al, col) in enumerate(arms_s):
        ys = [src[ak]["gauss_0.05"][m]["psnr"] for m in modes]
        bars = ax.bar(x + (i - 1) * w, ys, w, color=col, edgecolor="#0F172A", lw=0.65, label=al)
        for rect, val in zip(bars, ys):
            ax.text(rect.get_x() + rect.get_width() / 2, val + (ylim[1]-ylim[0])*0.014, f"{val:.1f}", ha="center", va="bottom", fontsize=5.85, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=7.9)
    ax.set_ylim(*ylim); ax.set_ylabel("PSNR [dB] ↑"); ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.28, ls="--")

axes[0].annotate("−5.95 dB\ncollapse", xy=(2.75, 10.65), xytext=(2.18, 12.1),
                 arrowprops=dict(arrowstyle="->", color="#1E293B", lw=1.1),
                 fontsize=7.0, fontweight="bold", color="#1E293B", ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82))
handles, ltxt = axes[0].get_legend_handles_labels()
fig.legend(handles, ltxt, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.4)
fig.subplots_adjust(left=0.06, right=0.99, top=0.79, bottom=0.19, wspace=0.20)
fig.savefig("paper_figures/focused/fig_causal_intervention.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 3. fig_multinoise_revised.png (larger fonts, cleaner!) ----
sigs = [0.01, 0.02, 0.03, 0.05, 0.08]
fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.75), constrained_layout=False)
styles = [
    ("Bounded080", "Bounded 0.80", "#2563EB", "o-", 2.1),
    ("Bounded055", "Bounded 0.55", "#0D9488", "s--", 1.4),
    ("PerPixel055", "Per-Px 0.55", "#EA580C", "^:", 1.5),
    ("IsupOnly", "No gate loss", "#475569", "d-.", 1.5),
    ("Unbounded", "Unbounded", "#DC2626", "x-", 1.7),
]
cfgs = [
    (axes[0], "lrst_ep30_eval15_noise", "psnr", "PSNR [dB] ↑", "(a) eval15 PSNR"),
    (axes[1], "lrst_ep30_eval15_noise", "ssim", "SSIM ↑", "(b) eval15 SSIM"),
    (axes[2], "lrst_ep30_n50_noise", "psnr", "PSNR [dB] ↑", "(c) n=50 PSNR"),
    (axes[3], "lrst_ep30_n50_noise", "ssim", "SSIM ↑", "(d) n=50 SSIM"),
]
for ax, key, mk, yl, ti in cfgs:
    sm = ep[key]["summary"]
    wt = {t["test"]: t for t in ep[key]["wilcoxon_holm_20"]}
    for ak, al, col, st, lw in styles:
        ys = np.array([sm[ak][str(s)][mk]["mean"] for s in sigs])
        es = np.array([sm[ak][str(s)][mk]["std"] for s in sigs])
        ax.plot(sigs, ys, st, color=col, lw=lw, ms=4.5, label=al)
        if ak in ("Bounded080", "Unbounded"):
            ax.fill_between(sigs, ys - es, ys + es, color=col, alpha=0.11)
    for s in sigs:
        t = wt[f"B080 vs IsupOnly s={s} {mk.upper()}"]
        if t["sig_005"]:
            y0 = sm["Bounded080"][str(s)][mk]["mean"]
            pad = 0.55 if mk == "psnr" else 0.029
            lbl = "***" if t["p_holm"] < 0.001 else ("**" if t["p_holm"] < 0.01 else "*")
            col = "#2563EB" if t["diff"] > 0 else "#475569"
            dy = pad if t["diff"] > 0 else -pad * 1.4
            ax.text(s, y0 + dy, lbl, ha="center", va="center", fontsize=8.0, color=col, fontweight="bold")
    ax.set_xticks(sigs); ax.set_xticklabels([f"{s:.2f}" for s in sigs], fontsize=7.8)
    ax.set_xlabel("Gaussian σ"); ax.set_ylabel(yl); ax.set_title(ti, fontsize=9.4)
    ax.grid(True, alpha=0.28, ls="--")

handles, ltxt = axes[0].get_legend_handles_labels()
fig.legend(handles, ltxt, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.0)
fig.subplots_adjust(left=0.055, right=0.995, top=0.77, bottom=0.21, wspace=0.30)
fig.savefig("paper_figures/focused/fig_multinoise_revised.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 4. NEW fig_pg_noise_eval15.png (Poisson-Gaussian shot+read on L_RST & HMIR) ----
lpg = cpg["lrst_ep30_pg_eval15"]["summary"]
hpg = cpg["hmir_ep20_pg_eval15"]["summary"]
rks = ["PG_low", "PG_med", "PG_high"]
rlbls = ["PG-Low\n(a=.002, b=.008)", "PG-Med\n(a=.008, b=.015)", "PG-High\n(a=.020, b=.025)"]
x = np.arange(3)
w = 0.25

fig, axes = plt.subplots(1, 2, figsize=(10.4, 2.85), constrained_layout=False)
ax = axes[0]
for i, (ak, al, col) in enumerate([("IsupOnly", "No gate loss", "#64748B"), ("Bounded080", "Bounded 0.80", "#2563EB"), ("Unbounded", "Unbounded", "#DC2626")]):
    ms = [lpg[ak][r]["psnr"] for r in rks]
    es = [lpg[ak][r]["psnr_std"] for r in rks]
    bars = ax.bar(x + (i - 1) * w, ms, w, yerr=es, capsize=3.5, color=col, edgecolor="#0F172A", lw=0.65, label=al)
    for rect, m, e in zip(bars, ms, es):
        ax.text(rect.get_x() + rect.get_width() / 2, m + e + 0.12, f"{m:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(rlbls, fontsize=8.0)
ax.set_ylim(13.6, 21.1); ax.set_ylabel("PSNR [dB] (3-seed ± std) ↑")
ax.set_title("(a) Restormer-Hybrid 2.89M (eval15, Ep30)")
ax.grid(True, axis="y", alpha=0.28, ls="--")

ax = axes[1]
for i, (ak, al, col) in enumerate([("HMIR_IsupOnly", "No gate loss", "#64748B"), ("HMIR_Bounded080", "Bounded 0.80", "#2563EB"), ("HMIR_Unbounded", "Unbounded", "#DC2626")]):
    ms = [hpg[ak][r]["psnr"] for r in rks]
    bars = ax.bar(x + (i - 1) * w, ms, w, color=col, edgecolor="#0F172A", lw=0.65, label=al)
    for rect, m in zip(bars, ms):
        ax.text(rect.get_x() + rect.get_width() / 2, m + 0.08, f"{m:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(rlbls, fontsize=8.0)
ax.set_ylim(15.8, 20.3); ax.set_ylabel("PSNR [dB] (s42) ↑")
ax.set_title("(b) HybridMIRNet 32.56M CNN (eval15, Ep20)")
ax.grid(True, axis="y", alpha=0.28, ls="--")

handles, ltxt = axes[0].get_legend_handles_labels()
fig.legend(handles, ltxt, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=8.4)
fig.subplots_adjust(left=0.065, right=0.99, top=0.79, bottom=0.20, wspace=0.20)
fig.savefig("paper_figures/focused/fig_pg_noise_eval15.png", dpi=260, facecolor="white")
plt.close(fig)
print("Generated all 4 revised larger-font figures!")
