"""Regenerate focused manuscript figures from UNIFORM FINAL-EPOCH (Epoch 30 / Epoch 20) JSONs."""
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
cl = ep["lrst_ep30_clean"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "legend.fontsize": 6.9,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
})

# ---- 1. btgd_ht_curve_ep30.png ----
fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.75), constrained_layout=False)
hts = [0.55, 0.80]
m_h = [cl["Bounded055"]["val35_mean"]["pixel_ent"], cl["Bounded080"]["val35_mean"]["pixel_ent"]]
s_h = [float(np.std([r["val35"]["pixel_ent"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
px_h = cl["PerPixel055"]["val35_mean"]["pixel_ent"]
px_hs = float(np.std([r["val35"]["pixel_ent"] for r in cl["PerPixel055"]["per_seed"]], ddof=1))

h_isup = cl["IsupOnly"]["val35_mean"]["pixel_ent"]
h_unb = cl["Unbounded"]["val35_mean"]["pixel_ent"]
sat_isup = cl["IsupOnly"]["val35_mean"]["pct_max_gt_095"]
sat_unb = cl["Unbounded"]["val35_mean"]["pct_max_gt_095"]
m_sat = [cl["Bounded055"]["val35_mean"]["pct_max_gt_095"], cl["Bounded080"]["val35_mean"]["pct_max_gt_095"]]
s_sat = [float(np.std([r["val35"]["pct_max_gt_095"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
px_sat = cl["PerPixel055"]["val35_mean"]["pct_max_gt_095"]

xs_id = np.linspace(0.42, 0.90, 60)
ax = axes[0]
ax.plot(xs_id, xs_id, "--", color="#64748B", lw=1.2, label="Ideal H = H_t")
ax.axhline(h_isup, ls=":", color="#1E293B", lw=1.2, label=f"IsupOnly (no H_t): {h_isup:.3f}")
ax.axhline(h_unb, ls=":", color="#DC2626", lw=1.2, label=f"Unbounded (no H_t): {h_unb:.3f}")
ax.errorbar(hts, m_h, yerr=s_h, fmt="s-", color="#2563EB", lw=1.8, ms=5.5, capsize=3.5, label="Mean L_btgd (Ep30, 3s)")
ax.errorbar([0.55], [px_h], yerr=[px_hs], fmt="^", color="#EA580C", ms=6.5, capsize=3.5, zorder=5, label=f"Per-pixel 0.55 ({px_h:.3f})")
ax.axvline(np.log(2), ls="-.", color="#059669", lw=1.0, alpha=0.7)
ax.text(np.log(2) + 0.01, 0.95, "ln 2\n=0.693", fontsize=6.4, color="#059669", fontweight="bold")
ax.set_xlim(0.40, 0.92); ax.set_ylim(-0.04, 1.24)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("Measured H(W_s|p) [nats]")
ax.set_title("(a) Entropy Tracking (val35, Ep30)")
ax.grid(True, alpha=0.28, ls="--")
ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.1)

ax = axes[1]
ax.plot(xs_id, np.maximum(0.0, 1.0 - xs_id / np.log(2)) * 100.0, "--", color="#64748B", lw=1.2, label="Idealized {0, ln 2}: 1−H_t/ln 2")
ax.axhline(sat_unb, ls=":", color="#DC2626", lw=1.2, label=f"Unbounded (no H_t): {sat_unb:.1f}%")
ax.axhline(sat_isup, ls=":", color="#1E293B", lw=1.2, label=f"IsupOnly (no H_t): {sat_isup:.1f}%")
ax.errorbar(hts, m_sat, yerr=s_sat, fmt="s-", color="#DC2626", lw=1.8, ms=5.5, capsize=3.5, label="Mean L_btgd (Ep30, 3s)")
ax.plot([0.55], [px_sat], "^", color="#EA580C", ms=6.5, zorder=5, label=f"Per-pixel 0.55 ({px_sat:.2f}%)")
ax.set_xlim(0.40, 0.92); ax.set_ylim(-4, 108)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("Near-One-Hot (max > 0.95) [%]")
ax.set_title("(b) Saturation vs. Idealized Estimate")
ax.grid(True, alpha=0.28, ls="--")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=True, framealpha=0.92, fontsize=6.1)

ax = axes[2]
m_pv = [cl["Bounded055"]["val35_mean"]["psnr"], cl["Bounded080"]["val35_mean"]["psnr"]]
s_pv = [float(np.std([r["val35"]["psnr"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
m_pe = [cl["Bounded055"]["eval15_mean"]["psnr"], cl["Bounded080"]["eval15_mean"]["psnr"]]
s_pe = [float(np.std([r["eval15"]["psnr"] for r in cl[k]["per_seed"]], ddof=1)) for k in ("Bounded055", "Bounded080")]
ax.axhline(cl["IsupOnly"]["val35_mean"]["psnr"], ls=":", color="#1E293B", lw=1.2, label=f"IsupOnly val35 ({cl['IsupOnly']['val35_mean']['psnr']:.2f})")
ax.axhline(cl["Unbounded"]["val35_mean"]["psnr"], ls=":", color="#DC2626", lw=1.2, label=f"Unbounded val35 ({cl['Unbounded']['val35_mean']['psnr']:.2f})")
ax.errorbar(hts, m_pv, yerr=s_pv, fmt="s-", color="#0F294A", lw=1.8, ms=5.5, capsize=3.5, label="Mean L_btgd val35")
ax.errorbar(hts, m_pe, yerr=s_pe, fmt="^-", color="#059669", lw=1.6, ms=5.5, capsize=3.5, label="Mean L_btgd eval15")
ax.plot([0.55], [cl["PerPixel055"]["val35_mean"]["psnr"]], "^", color="#EA580C", ms=6.5, zorder=5, label=f"Per-Px 0.55 val35 ({cl['PerPixel055']['val35_mean']['psnr']:.2f})")
ax.set_xlim(0.40, 0.92); ax.set_ylim(20.1, 22.35)
ax.set_xlabel("Target Entropy H_t [nats]"); ax.set_ylabel("PSNR [dB] (Ep30, 3-seed mean ± std)")
ax.set_title("(c) Clean Fidelity (Ep30, 3-Seed)")
ax.grid(True, alpha=0.28, ls="--")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.45), frameon=True, framealpha=0.92, fontsize=6.0)

fig.subplots_adjust(left=0.055, right=0.99, top=0.88, bottom=0.19, wspace=0.24)
fig.savefig("paper_figures/focused/btgd_ht_curve_clean.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 2. fig_cross_arch_comparison.png (Ep30 L_RST + Ep20 HMIR) ----
fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.85), constrained_layout=False)
x = np.arange(3)
w = 0.34
lbls = ["IsupOnly\n(unreg.)", "Unbounded\nL_gdiv", "L_btgd\nH_t=0.80"]
lrst_keys = ["IsupOnly", "Unbounded", "Bounded080"]
hmir_keys = ["HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"]

panels = [
    ("pct_max_gt_095", "Near-One-Hot (max > 0.95) [%]", "(a) Gate Saturation (val35)", (0, 112), "{:.1f}%", "{:.2f}%"),
    ("ssim", "SSIM ↑ (val35)", "(b) Structural Fidelity (val35)", (0.822, 0.858), "{:.4f}", "{:.4f}"),
    ("psnr", "PSNR [dB] ↑ (eval15)", "(c) eval15 Clean PSNR", (18.9, 21.15), "{:.2f}", "{:.2f}"),
]
for ax, (mk, yl, ti, ylim, fl, fh) in zip(axes, panels):
    split = "eval15" if "eval15" in ti else "val35"
    l_m = [cl[k][split + "_mean"][mk] for k in lrst_keys]
    l_s = [float(np.std([r[split][mk] for r in cl[k]["per_seed"]], ddof=1)) for k in lrst_keys]
    h_v = [hmir[k][split][mk] for k in hmir_keys]
    b1 = ax.bar(x - w / 2, l_m, w, yerr=l_s, capsize=3, color="#2563EB", edgecolor="#0F294A", lw=0.7, label="L_RST 2.89M (Ep30, 3-seed)")
    b2 = ax.bar(x + w / 2, h_v, w, color="#F97316", edgecolor="#9A3412", lw=0.7, label="HybridMIRNet 32.56M (Ep20, s42)")
    pad = (ylim[1] - ylim[0]) * 0.025
    for rect, er, val in zip(b1, l_s, l_m):
        ax.text(rect.get_x() + rect.get_width() / 2, val + er + pad, fl.format(val) if val > 0.01 else "0.0%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    for rect, val in zip(b2, h_v):
        ax.text(rect.get_x() + rect.get_width() / 2, val + pad, fh.format(val) if val > 0.01 else "0.0%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls); ax.set_ylim(*ylim); ax.set_ylabel(yl); ax.set_title(ti)
    ax.grid(True, axis="y", alpha=0.28, ls="--")

handles, ltxt = axes[0].get_legend_handles_labels()
fig.legend(handles, ltxt, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=7.6)
fig.subplots_adjust(left=0.06, right=0.99, top=0.79, bottom=0.18, wspace=0.27)
fig.savefig("paper_figures/focused/fig_cross_arch_comparison.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- 3. fig_multinoise_n50.png (Ep30: eval15 PSNR/SSIM + n=50 PSNR/SSIM) ----
sigs = [0.01, 0.02, 0.03, 0.05, 0.08]
fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.55), constrained_layout=False)
styles = [
    ("Bounded080", "Mean 0.80 (0.0% sat)", "#2563EB", "o-", 1.9),
    ("Bounded055", "Mean 0.55 (24.2% sat)", "#0D9488", "s--", 1.3),
    ("PerPixel055", "Per-Px 0.55 (0.03% sat)", "#EA580C", "^:", 1.4),
    ("IsupOnly", "IsupOnly (0.0% sat)", "#475569", "d-.", 1.4),
    ("Unbounded", "Unbounded (94.0% sat)", "#DC2626", "x-", 1.6),
]
cfgs = [
    (axes[0], "lrst_ep30_eval15_noise", "psnr", "PSNR [dB] ↑", "(a) eval15 (n=15) PSNR"),
    (axes[1], "lrst_ep30_eval15_noise", "ssim", "SSIM ↑", "(b) eval15 (n=15) SSIM"),
    (axes[2], "lrst_ep30_n50_noise", "psnr", "PSNR [dB] ↑", "(c) Pooled n=50 PSNR"),
    (axes[3], "lrst_ep30_n50_noise", "ssim", "SSIM ↑", "(d) Pooled n=50 SSIM"),
]
for ax, key, mk, yl, ti in cfgs:
    sm = ep[key]["summary"]
    wt = {t["test"]: t for t in ep[key]["wilcoxon_holm_20"]}
    for ak, al, col, st, lw in styles:
        ys = np.array([sm[ak][str(s)][mk]["mean"] for s in sigs])
        es = np.array([sm[ak][str(s)][mk]["std"] for s in sigs])
        ax.plot(sigs, ys, st, color=col, lw=lw, ms=4.0, label=al)
        if ak in ("Bounded080", "Unbounded"):
            ax.fill_between(sigs, ys - es, ys + es, color=col, alpha=0.11)
    # mark significance vs IsupOnly (blue star if B080 wins, grey down if IsupOnly wins)
    for s in sigs:
        t = wt[f"B080 vs IsupOnly s={s} {mk.upper()}"]
        if t["sig_005"]:
            y0 = sm["Bounded080"][str(s)][mk]["mean"]
            pad = 0.48 if mk == "psnr" else 0.025
            lbl = "***" if t["p_holm"] < 0.001 else ("**" if t["p_holm"] < 0.01 else "*")
            col = "#2563EB" if t["diff"] > 0 else "#475569"
            dy = pad if t["diff"] > 0 else -pad * 1.4
            ax.text(s, y0 + dy, lbl, ha="center", va="center", fontsize=7.0, color=col, fontweight="bold")
    ax.set_xticks(sigs); ax.set_xticklabels([f"{s:.2f}" for s in sigs], fontsize=6.9)
    ax.set_xlabel("Noise σ"); ax.set_ylabel(yl); ax.set_title(ti, fontsize=8.4)
    ax.grid(True, alpha=0.28, ls="--")

handles, ltxt = axes[0].get_legend_handles_labels()
fig.legend(handles, ltxt, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=7.0)
fig.subplots_adjust(left=0.05, right=0.995, top=0.77, bottom=0.20, wspace=0.28)
fig.savefig("paper_figures/focused/fig_multinoise_n50.png", dpi=260, facecolor="white")
plt.close(fig)
print("Regenerated all 3 Ep30/Ep20 figures cleanly!")

