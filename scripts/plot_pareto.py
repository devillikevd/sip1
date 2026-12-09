"""Phase 3 Pareto Plots: PSNR vs Params (M) and PSNR vs GMACs (600x400).

Combines our measured variants (from results/) with published reference baselines
(Retinexformer, SNR-Net, Restormer, MIRNet, Zero-DCE, RetinexNet, EnlightenGAN).
"""

import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PUBLISHED_BASELINES = [
    {"name": "Zero-DCE (CVPR'20)", "params_m": 0.079, "gmacs": 19.0, "psnr": 14.86, "source": "paper"},
    {"name": "RetinexNet (BMVC'18)", "params_m": 0.84, "gmacs": 136.0, "psnr": 16.77, "source": "paper"},
    {"name": "EnlightenGAN (TIP'21)", "params_m": 8.64, "gmacs": 61.0, "psnr": 17.48, "source": "paper"},
    {"name": "MIRNet (ECCV'20, paper)", "params_m": 31.79, "gmacs": 785.0, "psnr": 24.14, "source": "paper"},
    {"name": "SNR-Net (CVPR'22, paper)", "params_m": 4.01, "gmacs": 26.35, "psnr": 24.61, "source": "paper"},
    {"name": "Retinexformer (ICCV'23, paper)", "params_m": 1.61, "gmacs": 15.57, "psnr": 25.16, "source": "paper"},
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours_json", default="results/phase3_pareto_points.json")
    parser.add_argument("--out_png", default="results/phase3_pareto.png")
    args = parser.parse_args()

    ours_path = os.path.join(ROOT, args.ours_json)
    ours = []
    if os.path.isfile(ours_path):
        with open(ours_path, "r", encoding="utf-8") as f:
            ours = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, x_key, x_label in [
        (axes[0], "params_m", "Parameters (Millions, log scale)"),
        (axes[1], "gmacs", "GMACs @ 600x400 (log scale)"),
    ]:
        for b in PUBLISHED_BASELINES:
            ax.scatter(b[x_key], b["psnr"], marker="s", s=70, color="#64748b", alpha=0.85)
            ax.annotate(b["name"], (b[x_key], b["psnr"]), xytext=(5, 4), textcoords="offset points", fontsize=8)

        for o in ours:
            ax.scatter(o[x_key], o["psnr"], marker="*", s=160, color="#dc2626", zorder=5)
            ax.annotate(
                o["name"],
                (o[x_key], o["psnr"]),
                xytext=(6, -4),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#991b1b",
            )

        ax.set_xscale("log")
        ax.set_xlabel(x_label)
        ax.set_ylabel("LOL eval15 PSNR (dB) ↑")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set_title("Accuracy vs Parameters (Pareto Tradeoff)")
    axes[1].set_title("Accuracy vs Compute (GMACs)")
    plt.tight_layout()
    out_p = os.path.join(ROOT, args.out_png)
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    plt.savefig(out_p, dpi=150)
    plt.close(fig)
    print(f"Saved Pareto plot to {out_p}")


if __name__ == "__main__":
    main()

