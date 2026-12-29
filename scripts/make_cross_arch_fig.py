"""Generate crisp side-by-side cross-architecture figure: L_RST (2.89M) vs HybridMIRNet (32.56M)."""
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"d:\sip project submission"
os.chdir(ROOT)
a = json.load(open("Results/btgd_gate_ablation.json"))
b = json.load(open("Results/btgd_followup_sweep.json"))
hm = json.load(open("Results/hybridmirnet_32m_btgd.json"))

# L_RST 3-seed means & stds
def lr_st(rows, sp, k):
    vs = [r[sp][k] for r in rows]
    return float(np.mean(vs)), float(np.std(vs, ddof=1))

lr_iso = [a["BTGD_0_IsupOnly"], b["BTGD_0_IsupOnly_s123"], b["BTGD_0_IsupOnly_s456"]]
lr_unb = [a["BTGD_1_Unbounded"], b["BTGD_1_Unbounded_s123"], b["BTGD_1_Unbounded_s456"]]
lr_b80 = [b["BTGD_3_Bounded080_s42"], b["BTGD_3_Bounded080_s123"], b["BTGD_3_Bounded080_s456_ep30"]]

hm_iso = hm["HMIR_IsupOnly"]
hm_unb = hm["HMIR_Unbounded"]
hm_b80 = hm["HMIR_Bounded080"]

fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3), dpi=260)
labels = ["IsupOnly\n(unreg.)", "Unbounded\nL_gdiv", "L_btgd\nH_t=0.80"]
xi = np.arange(3)
w = 0.34

# (a) Near-one-hot saturation % (val35)
ax = axes[0]
lr_sat = [lr_st(lr_iso, "val35", "pct_max_gt_095")[0], lr_st(lr_unb, "val35", "pct_max_gt_095")[0], lr_st(lr_b80, "val35", "pct_max_gt_095")[0]]
lr_sat_e = [lr_st(lr_iso, "val35", "pct_max_gt_095")[1], lr_st(lr_unb, "val35", "pct_max_gt_095")[1], lr_st(lr_b80, "val35", "pct_max_gt_095")[1]]
hm_sat = [hm_iso["val35"]["pct_max_gt_095"], hm_unb["val35"]["pct_max_gt_095"], hm_b80["val35"]["pct_max_gt_095"]]
b1 = ax.bar(xi - w/2, lr_sat, w, yerr=lr_sat_e, capsize=3, color="#2563EB", edgecolor="#1E293B", lw=0.7, label="L_RST 2.89M (3-seed)")
b2 = ax.bar(xi + w/2, hm_sat, w, color="#EA580C", edgecolor="#1E293B", lw=0.7, label="HybridMIRNet 32.56M (s42)")
for bar, val, err in list(zip(b1, lr_sat, lr_sat_e)) + list(zip(b2, hm_sat, [0, 0, 0])):
    ax.text(bar.get_x() + bar.get_width()/2, val + err + 2.2, f"{val:.1f}%" if val >= 1 else f"{val:.2f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
ax.set_xticks(xi); ax.set_xticklabels(labels, fontsize=8.0)
ax.set_ylim(0, 108); ax.set_ylabel("Near-One-Hot (max > 0.95) [%]", fontsize=8.4)
ax.set_title("(a) Gate Saturation (val35)", fontsize=9.2, fontweight="bold")
ax.grid(axis="y", ls=":", alpha=0.4)

# (b) val35 SSIM
ax = axes[1]
lr_s = [lr_st(lr_iso, "val35", "ssim")[0], lr_st(lr_unb, "val35", "ssim")[0], lr_st(lr_b80, "val35", "ssim")[0]]
lr_se = [lr_st(lr_iso, "val35", "ssim")[1], lr_st(lr_unb, "val35", "ssim")[1], lr_st(lr_b80, "val35", "ssim")[1]]
hm_s = [hm_iso["val35"]["ssim"], hm_unb["val35"]["ssim"], hm_b80["val35"]["ssim"]]
b1 = ax.bar(xi - w/2, lr_s, w, yerr=lr_se, capsize=3, color="#2563EB", edgecolor="#1E293B", lw=0.7, label="L_RST 2.89M")
b2 = ax.bar(xi + w/2, hm_s, w, color="#EA580C", edgecolor="#1E293B", lw=0.7, label="HybridMIRNet 32.56M")
for bar, val, err in list(zip(b1, lr_s, lr_se)) + list(zip(b2, hm_s, [0, 0, 0])):
    ax.text(bar.get_x() + bar.get_width()/2, val + err + 0.0014, f"{val:.4f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
ax.set_xticks(xi); ax.set_xticklabels(labels, fontsize=8.0)
ax.set_ylim(0.818, 0.858); ax.set_ylabel("SSIM ↑ (val35)", fontsize=8.4)
ax.set_title("(b) Structural Fidelity Recovery", fontsize=9.2, fontweight="bold")
ax.grid(axis="y", ls=":", alpha=0.4)

# (c) eval15 PSNR (cross-arch advantage!)
ax = axes[2]
lr_p = [lr_st(lr_iso, "eval15", "psnr")[0], lr_st(lr_unb, "eval15", "psnr")[0], lr_st(lr_b80, "eval15", "psnr")[0]]
lr_pe = [lr_st(lr_iso, "eval15", "psnr")[1], lr_st(lr_unb, "eval15", "psnr")[1], lr_st(lr_b80, "eval15", "psnr")[1]]
hm_p = [hm_iso["eval15"]["psnr"], hm_unb["eval15"]["psnr"], hm_b80["eval15"]["psnr"]]
b1 = ax.bar(xi - w/2, lr_p, w, yerr=lr_pe, capsize=3, color="#2563EB", edgecolor="#1E293B", lw=0.7, label="L_RST 2.89M")
b2 = ax.bar(xi + w/2, hm_p, w, color="#EA580C", edgecolor="#1E293B", lw=0.7, label="HybridMIRNet 32.56M")
for bar, val, err in list(zip(b1, lr_p, lr_pe)) + list(zip(b2, hm_p, [0, 0, 0])):
    ax.text(bar.get_x() + bar.get_width()/2, val + err + 0.06, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
ax.set_xticks(xi); ax.set_xticklabels(labels, fontsize=8.0)
ax.set_ylim(18.8, 21.35); ax.set_ylabel("PSNR [dB] ↑ (eval15)", fontsize=8.4)
ax.set_title("(c) eval15 PSNR Comparison", fontsize=9.2, fontweight="bold")
ax.grid(axis="y", ls=":", alpha=0.4)

handles, leg_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=8.2, frameon=True)
plt.tight_layout(pad=0.8)
out_p = "paper_figures/focused/fig_cross_arch_comparison.png"
fig.savefig(out_p, dpi=260, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {out_p}")
