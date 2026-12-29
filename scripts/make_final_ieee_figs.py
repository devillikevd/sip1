"""Generate 2 flagship publication-grade diagrams for Paper_FINAL_IEEE.pdf:
  1. paper_figures/focused/fig_hmir_noise_shift.png
     Branch-mass shift (Clean sigma=0.00 -> Heavy noise sigma=0.05, 8.4M px)
     visually proving WHY HMIR_Unbounded reverses to beat B080 at high sigma.
  2. paper_figures/focused/fig_lolv2syn_frontier.png
     Honest 2022-2025 LOL-v2 Synthetic context (GT-mean bars + Standard vs GMACs@256^2).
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
})

# ---- FIG A: Branch-Mass Shift (Clean -> sigma=0.05, 8.4M px) ----
bins = json.load(open("Results/gate_bimodal_entropy_bins.json", encoding="utf-8"))
models = [
    ("L_RST\nUnbounded", bins["lrst_val35_3seed_ep30"]["Unbounded"]["ws_mean"], bins["lrst_s42_noise005_shift"]["Unbounded"]["ws_mean"]),
    ("L_RST\nMean 0.80", bins["lrst_val35_3seed_ep30"]["Mean080"]["ws_mean"], bins["lrst_s42_noise005_shift"]["Mean080"]["ws_mean"]),
    ("HMIR 32M\nIsupOnly", bins["hmir_val35_s42"]["HMIR_IsupOnly"]["ws_mean"], bins["hmir_s42_noise005_shift"]["HMIR_IsupOnly"]["ws_mean"]),
    ("HMIR 32M\nUnbounded", bins["hmir_val35_s42"]["HMIR_Unbounded"]["ws_mean"], bins["hmir_s42_noise005_shift"]["HMIR_Unbounded"]["ws_mean"]),
    ("HMIR 32M\nMean 0.80", bins["hmir_val35_s42"]["HMIR_Bounded080"]["ws_mean"], bins["hmir_s42_noise005_shift"]["HMIR_Bounded080"]["ws_mean"]),
]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 2.75), constrained_layout=False)
x = np.arange(len(models))
w = 0.25
branch_names = ["Raw branch", "Stage-2 Backbone (denoiser)", "Illumination branch"]
cols = ["#EF4444", "#2563EB", "#10B981"]

ax = axes[0]
for b in range(3):
    clean_v = [m[1][b] for m in models]
    noisy_v = [m[2][b] for m in models]
    d = [n - c for c, n in zip(clean_v, noisy_v)]
    bars = ax.bar(x + (b - 1) * w, d, w, color=cols[b], edgecolor="#0F172A", lw=0.6, label=branch_names[b])
    for rect, val in zip(bars, d):
        if abs(val) >= 0.015:
            va = "bottom" if val >= 0 else "top"
            dy = 0.004 if val >= 0 else -0.004
            ax.text(rect.get_x() + rect.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=6.1, fontweight="bold")
ax.axhline(0, color="#0F172A", lw=0.9)
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in models], fontsize=7.0)
ax.set_ylim(-0.145, 0.165)
ax.set_ylabel("Δ Mean Gate Weight (σ=0.05 − Clean)")
ax.set_title("(a) Branch Routing Shift Under Heavy Noise (σ=0.05)")
ax.grid(True, axis="y", alpha=0.28, ls="--")

ax = axes[1]
clean_bb = [m[1][1] for m in models]
noisy_bb = [m[2][1] for m in models]
b1 = ax.bar(x - 0.18, clean_bb, 0.34, color="#93C5FD", edgecolor="#1E3A8A", lw=0.7, label="Clean (σ=0.00)")
b2 = ax.bar(x + 0.18, noisy_bb, 0.34, color="#1D4ED8", edgecolor="#0F172A", lw=0.7, label="Heavy noise (σ=0.05)")
for rect, val in zip(b1, clean_bb):
    ax.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.2f}", ha="center", va="bottom", fontsize=6.2)
for rect, val in zip(b2, noisy_bb):
    ax.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
ax.annotate("1.79× higher\ndenoiser routing", xy=(3.18, 0.471), xytext=(3.85, 0.495),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
            fontsize=6.5, fontweight="bold", color="#DC2626", ha="center")
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in models], fontsize=7.0)
ax.set_ylim(0, 0.58)
ax.set_ylabel("Stage-2 Backbone Mass (ws_mean)")
ax.set_title("(b) CNN Denoiser Absorption Explains Reversal")
ax.grid(True, axis="y", alpha=0.28, ls="--")

handles0, labels0 = axes[0].get_legend_handles_labels()
axes[0].legend(handles0, labels0, loc="lower center", bbox_to_anchor=(0.5, 1.13), fontsize=6.3, frameon=True, framealpha=0.95, ncol=3)
axes[1].legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.95)
fig.subplots_adjust(left=0.075, right=0.99, top=0.77, bottom=0.20, wspace=0.23)
fig.savefig("paper_figures/focused/fig_hmir_noise_shift.png", dpi=260, facecolor="white")
plt.close(fig)

# ---- FIG B: LOL-v2 Synthetic Published Context (GT-mean bars + Std vs GMACs) ----
syn = json.load(open("Results/lolv2syn_multiseed_1x_audit.json", encoding="utf-8"))
se = json.load(open("Results/lolv2syn_3seed_soup_ensemble.json", encoding="utf-8"))
ema_p = float(np.mean([syn["models_1x"][k]["standard"]["psnr"] for k in syn["seeds"]]))
ema_gp = float(np.mean([syn["models_1x"][k]["gt_mean"]["psnr"] for k in syn["seeds"]]))

fig, axes = plt.subplots(1, 2, figsize=(10.2, 2.75), constrained_layout=False)

# (a) GT-mean PSNR bars (strictly labeled single-model vs soup/TTA/ens vs pub)
gt_entries = [
    ("GSAD\n'23", 28.67, "#94A3B8"),
    ("Retinexf.\n'23 (1×)", 29.03, "#94A3B8"),
    ("LYT-Net\n'25", 29.38, "#94A3B8"),
    ("CIDNet\n'25", 29.56, "#64748B"),
    ("L_RST\n1× (3s)", ema_gp, "#2563EB"),
    ("Soup\n8× TTA", se["soup_3seed_ema"]["8x_gt"]["psnr"], "#1D4ED8"),
    ("Ens3\n8× TTA", se["ens3_ema_8x"]["gt"]["psnr"], "#0F294A"),
    ("KAN-T\n'24", 29.77, "#CBD5E1"),
    ("GLARE\n'24", 29.84, "#CBD5E1"),
    ("DPEC\n'25", 29.95, "#CBD5E1"),
]
ax = axes[0]
xs = np.arange(len(gt_entries))
bars = ax.bar(xs, [e[1] for e in gt_entries], color=[e[2] for e in gt_entries], edgecolor="#0F172A", lw=0.6, width=0.72)
for r, e in zip(bars, gt_entries):
    ax.text(r.get_x() + r.get_width() / 2, e[1] + 0.03, f"{e[1]:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold" if e[0].startswith(("L_RST","Soup","Ens3")) else "normal")
ax.set_xticks(xs); ax.set_xticklabels([e[0] for e in gt_entries], fontsize=5.9, rotation=0)
ax.set_ylim(28.3, 30.22)
ax.set_ylabel("GT-Mean PSNR [dB] ↑")
ax.set_title("(a) LOL-v2 Synthetic GT-Mean Context (n=100)")
ax.grid(True, axis="y", alpha=0.28, ls="--")

# (b) Standard 1x PSNR vs GMACs@256^2 (honest efficiency gap!)
ax = axes[1]
pts = [
    ("DarkIR-m\n(CVPR'25)", 7.25, 25.54, "#64748B", "o", (8, -14)),
    ("HVI-CIDNet\n(CVPR'25)", 7.57, 25.71, "#64748B", "o", (8, 5)),
    ("Retinexformer\n(ICCV'23, 1×)", 15.57, 25.67, "#475569", "s", (0, -24)),
    ("SNR-Net\n(CVPR'22)", 26.35, 24.14, "#94A3B8", "^", (-20, 8)),
    ("L_RST EMA\n(3s, 1×)*", 42.75, ema_p, "#2563EB", "D", (-60, -21)),
    ("L_RST Soup\n(2.89M, 1×)*", 42.75, se["soup_3seed_ema"]["1x_std"]["psnr"], "#0F294A", "*", (-68, 7)),
]
for lbl, g, p, c, mk, off in pts:
    ax.scatter([g], [p], s=85 if mk == "*" else (58 if "L_RST" in lbl else 46), color=c, marker=mk, edgecolor="#0F172A", lw=0.6, zorder=4)
    ax.annotate(lbl, (g, p), xytext=off, textcoords="offset points", fontsize=6.1, fontweight="bold" if "L_RST" in lbl else "normal",
                color=c if "L_RST" in lbl else "#1E293B")
ax.set_xscale("log")
ax.set_xticks([7, 10, 15, 25, 45])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(5.8, 56); ax.set_ylim(23.85, 26.62)
ax.set_xlabel("Compute @ 256×256 [GMACs] (log scale, lower is better)")
ax.set_ylabel("Standard 1× PSNR [dB] ↑")
ax.set_title("(b) Standard Accuracy vs. Compute (2.7–5.9× Gap)")
ax.grid(True, which="both", alpha=0.25, ls="--")

fig.subplots_adjust(left=0.06, right=0.985, top=0.87, bottom=0.22, wspace=0.22)
fig.savefig("paper_figures/focused/fig_lolv2syn_frontier.png", dpi=260, facecolor="white")
plt.close(fig)
print("Generated fig_hmir_noise_shift.png and fig_lolv2syn_frontier.png!")
