"""Item #8: Plot 3-Seed Target-Entropy (H_t) Control Curve (Unbounded -> 0.55 -> 0.80 -> IsupOnly).

Shows measured entropy H, one-hot saturation % (max>0.95) with theoretical 1 - H_t/ln(2) bound,
val35/eval15 PSNR, and val35/eval15 LPIPS across 3 seeds (42, 123, 456).
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(r"d:\sip project submission")
a = json.load(open("Results/btgd_gate_ablation.json"))
b = json.load(open("Results/btgd_followup_sweep.json"))
c = json.load(open("Results/btgd_perpixel_ablation.json"))

groups = [
    ("Unbnd.\n(H_t→0)", 0.0, [a["BTGD_1_Unbounded"], b["BTGD_1_Unbounded_s123"], b["BTGD_1_Unbounded_s456"]]),
    ("Mean\n0.55", 0.55, [a["BTGD_2_Bounded055"], b["BTGD_2_Bounded055_s123"], b["BTGD_2_Bounded055_s456"]]),
    ("Mean\n0.80*", 0.80, [b["BTGD_3_Bounded080_s42"], b["BTGD_3_Bounded080_s123"], b["BTGD_3_Bounded080_s456_ep30"]]),
    ("IsupOnly\n(unreg.)", 1.083, [a["BTGD_0_IsupOnly"], b["BTGD_0_IsupOnly_s123"], b["BTGD_0_IsupOnly_s456"]]),
]
px_rows = [c[f"BTGD_PerPixel055_s{s}"] for s in ("42", "123", "456")]

xs = np.array([g[1] for g in groups])
def stats(rows, split, key):
    vals = [r[split][key] for r in rows]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.05), dpi=220)

# Panel (a): Measured H vs Target H_t
ax = axes[0]
hm = [stats(g[2], "val35", "pixel_ent")[0] for g in groups]
hs = [stats(g[2], "val35", "pixel_ent")[1] for g in groups]
ax.plot([0, 1.10], [0, 1.10], "k--", lw=1.0, alpha=0.55, label="Ideal H = H_t")
ax.errorbar(xs, hm, yerr=hs, fmt="o-", color="#1f77b4", lw=1.8, capsize=3.5, label="Mean L_btgd (3s)")
ax.errorbar([0.55], [stats(px_rows, "val35", "pixel_ent")[0]], yerr=[stats(px_rows, "val35", "pixel_ent")[1]],
            fmt="s", color="#ff7f0e", ms=6.5, capsize=3.5, label="Per-pixel 0.55 (3s)")
ax.axvline(np.log(2), color="#2ca02c", ls=":", lw=1.1, label="ln 2 = 0.693")
ax.set_xlabel("Target Entropy H_t [nats]", fontsize=8.3)
ax.set_ylabel("Measured H(W_s|p) [nats]", fontsize=8.3)
ax.set_title("(a) Entropy Tracking (val35)", fontsize=8.8, fontweight="bold")
ax.set_xlim(-0.06, 1.16); ax.set_ylim(-0.04, 1.18)
ax.legend(fontsize=6.5, loc="lower right"); ax.grid(alpha=0.22, ls="--")

# Panel (b): Saturation % vs theoretical bound 1 - H_t / ln(2)
ax = axes[1]
sm = [stats(g[2], "val35", "pct_max_gt_095")[0] for g in groups]
ss = [stats(g[2], "val35", "pct_max_gt_095")[1] for g in groups]
ht_grid = np.linspace(0.0, np.log(2), 100)
bound = 100.0 * np.maximum(0.0, 1.0 - ht_grid / np.log(2))
ax.plot(ht_grid, bound, "r--", lw=1.2, alpha=0.7, label="Prop. 1: 1 − H_t/ln 2")
ax.plot([np.log(2), 1.10], [0.0, 0.0], "r--", lw=1.2, alpha=0.7)
ax.errorbar(xs, sm, yerr=ss, fmt="o-", color="#d62728", lw=1.8, capsize=3.5, label="Mean L_btgd (3s)")
ax.errorbar([0.55], [stats(px_rows, "val35", "pct_max_gt_095")[0]], yerr=[stats(px_rows, "val35", "pct_max_gt_095")[1]],
            fmt="s", color="#ff7f0e", ms=6.5, capsize=3.5, label="Per-pixel 0.55 (0.03%)")
ax.axvline(np.log(2), color="#2ca02c", ls=":", lw=1.1)
ax.set_xlabel("Target Entropy H_t [nats]", fontsize=8.3)
ax.set_ylabel("Saturated Pixels (max > 0.95) [%]", fontsize=8.3)
ax.set_title("(b) One-Hot Saturation vs. Bound", fontsize=8.8, fontweight="bold")
ax.set_xlim(-0.06, 1.16); ax.set_ylim(-5, 106)
ax.legend(fontsize=6.5, loc="upper right"); ax.grid(alpha=0.22, ls="--")

# Panel (c): PSNR / LPIPS trade-off (val35 & eval15)
ax = axes[2]
pm_v = [stats(g[2], "val35", "psnr")[0] for g in groups]
pm_e = [stats(g[2], "eval15", "psnr")[0] for g in groups]
ps_v = [stats(g[2], "val35", "psnr")[1] for g in groups]
ps_e = [stats(g[2], "eval15", "psnr")[1] for g in groups]
ax.errorbar(xs, pm_v, yerr=ps_v, fmt="o-", color="#0F294A", lw=1.7, capsize=3.0, label="val35 PSNR")
ax.errorbar(xs, pm_e, yerr=ps_e, fmt="^-", color="#2ca02c", lw=1.7, capsize=3.0, label="eval15 PSNR")
ax.scatter([0.55], [stats(px_rows, "val35", "psnr")[0]], marker="s", color="#ff7f0e", s=38, zorder=5, label="Px-0.55 val35")
ax.axvline(np.log(2), color="#2ca02c", ls=":", lw=1.1)
ax.set_xlabel("Target Entropy H_t [nats]", fontsize=8.3)
ax.set_ylabel("PSNR [dB] (3-seed mean ± std)", fontsize=8.3)
ax.set_title("(c) Restoration Fidelity (3-Seed)", fontsize=8.8, fontweight="bold")
ax.set_xlim(-0.06, 1.16); ax.set_ylim(20.0, 22.6)
ax.legend(fontsize=6.2, loc="center right", bbox_to_anchor=(0.99, 0.44), ncol=1, framealpha=0.92); ax.grid(alpha=0.22, ls="--")

plt.tight_layout(pad=0.8)
out_p = "Results/btgd_ht_curve_3seed.png"
fig.savefig(out_p, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {out_p}")

