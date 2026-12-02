"""Generate IEEE-grade qualitative, illumination, and real-world visual figures
using the final promoted HybridMIRNet (Config D, 130 epochs) checkpoint.
"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from models.hybrid_mirnet import HybridMIRNet
from models.illumination_curve import IlluminationCurveEstimator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def run_tta(model: torch.nn.Module, img_np: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray | None]:
    t = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    preds = []
    illum_map = None
    with torch.no_grad():
        out_dict = model(t, return_dict=True)
        if isinstance(out_dict, dict) and "illumination_map" in out_dict:
            illum_map = out_dict["illumination_map"].squeeze().cpu().numpy()
        for hf in (False, True):
            for vf in (False, True):
                x = torch.flip(t, [3]) if hf else t
                x = torch.flip(x, [2]) if vf else x
                y = model(x)
                y = torch.flip(y, [2]) if vf else y
                y = torch.flip(y, [3]) if hf else y
                preds.append(y)
    merged = torch.stack(preds, dim=0).mean(dim=0).squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0)
    return merged, illum_map


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Generating IEEE visual figures on {device}...")

    model_d = HybridMIRNet().to(device).eval()
    ck_d = torch.load(os.path.join(ROOT, "experiments/config_D/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_d.load_state_dict(ck_d["model_state_dict"] if "model_state_dict" in ck_d else ck_d)

    model_a = IlluminationCurveEstimator().to(device).eval()
    ck_a = torch.load(os.path.join(ROOT, "experiments/config_A/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_a.load_state_dict(ck_a["model_state_dict"] if "model_state_dict" in ck_a else ck_a, strict=False)

    # ── Figure 4: LOL eval15 Qualitative Comparison (3 scenes x 4 columns) ──
    scenes = ["22.png", "23.png", "146.png"]
    fig, axes = plt.subplots(len(scenes), 4, figsize=(10.5, 6.2))
    col_titles = ["(a) Low-Light Input", "(b) Curve Only (Config A)", "(c) HybridMIRNet (Ours)", "(d) Normal-Light GT"]

    illum_samples = []
    for r, fname in enumerate(scenes):
        low = load_rgb(os.path.join(ROOT, "data/LOL/eval15/low", fname))
        gt = load_rgb(os.path.join(ROOT, "data/LOL/eval15/high", fname))

        with torch.no_grad():
            t_in = torch.from_numpy(low.transpose(2, 0, 1)).unsqueeze(0).to(device)
            out_a = model_a(t_in).squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0)
        out_d, imap = run_tta(model_d, low, device)
        illum_samples.append((fname, low, out_d, gt, imap))

        p_a = psnr_fn(gt, out_a, data_range=1.0)
        s_a = ssim_fn(gt, out_a, data_range=1.0, channel_axis=2)
        p_d = psnr_fn(gt, out_d, data_range=1.0)
        s_d = ssim_fn(gt, out_d, data_range=1.0, channel_axis=2)

        panels = [
            (low, f"Scene {fname[:-4]}"),
            (out_a, f"{p_a:.2f} dB / {s_a:.3f}"),
            (out_d, f"{p_d:.2f} dB / {s_d:.3f}"),
            (gt, "Reference"),
        ]
        for c, (img, sub) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9, fontfamily="serif", fontweight="bold")
            ax.set_xlabel(sub, fontsize=7.5, fontfamily="serif", labelpad=2)

    plt.tight_layout(pad=0.6)
    fig.savefig(os.path.join(OUT_DIR, "fig4_lol_visuals.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ Figure 4 saved (fig4_lol_visuals.png)")

    # ── Figure 5: Illumination Heatmap & Luminance Histogram Analysis ──
    fname, low, out_d, gt, imap = illum_samples[1]  # 23.png (challenging dark scene)
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.5))
    axes[0].imshow(low)
    axes[0].set_title("(a) Low-Light Input", fontsize=8.5, fontfamily="serif", fontweight="bold")
    axes[0].axis("off")

    hm = axes[1].imshow(imap, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title("(b) Predicted Illum. L(x)", fontsize=8.5, fontfamily="serif", fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(hm, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(out_d)
    axes[2].set_title("(c) HybridMIRNet Output", fontsize=8.5, fontfamily="serif", fontweight="bold")
    axes[2].axis("off")

    lum_in = (0.299 * low[:, :, 0] + 0.587 * low[:, :, 1] + 0.114 * low[:, :, 2]).ravel() * 255.0
    lum_out = (0.299 * out_d[:, :, 0] + 0.587 * out_d[:, :, 1] + 0.114 * out_d[:, :, 2]).ravel() * 255.0
    lum_gt = (0.299 * gt[:, :, 0] + 0.587 * gt[:, :, 1] + 0.114 * gt[:, :, 2]).ravel() * 255.0
    axes[3].hist(lum_in, bins=48, range=(0, 255), alpha=0.45, color="#5C6BC0", label="Input", density=True)
    axes[3].hist(lum_out, bins=48, range=(0, 255), alpha=0.60, color="#E53935", label="Ours", density=True)
    axes[3].hist(lum_gt, bins=48, range=(0, 255), histtype="step", linewidth=1.4, color="#2E7D32", label="GT", density=True)
    axes[3].set_title("(d) Luminance Distribution", fontsize=8.5, fontfamily="serif", fontweight="bold")
    axes[3].set_xlabel("Intensity (0–255)", fontsize=7.5)
    axes[3].legend(fontsize=6.5, loc="upper right")
    axes[3].tick_params(labelsize=6.5)
    axes[3].grid(alpha=0.25)

    plt.tight_layout(pad=0.6)
    fig.savefig(os.path.join(OUT_DIR, "fig5_illumination_analysis.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ Figure 5 saved (fig5_illumination_analysis.png)")

    # ── Figure 6: Real-World No-Reference Benchmarks (LIME & DICM) ──
    rw_paths = []
    for folder, tag in [("data/benchmarks/LIME", "LIME"), ("data/benchmarks/DICM", "DICM")]:
        full_dir = os.path.join(ROOT, folder)
        if os.path.isdir(full_dir):
            imgs = sorted([f for f in os.listdir(full_dir) if f.lower().endswith((".png", ".jpg", ".bmp"))])
            if imgs:
                rw_paths.append((tag, os.path.join(full_dir, imgs[0])))
                if len(imgs) > 1:
                    rw_paths.append((tag, os.path.join(full_dir, imgs[1])))
    rw_paths = rw_paths[:3]

    if rw_paths:
        fig, axes = plt.subplots(2, len(rw_paths), figsize=(10.5, 4.4))
        if len(rw_paths) == 1:
            axes = axes[:, None]
        for c, (tag, p) in enumerate(rw_paths):
            img = load_rgb(p)
            h, w = img.shape[:2]
            if max(h, w) > 640:
                scale = 640.0 / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            enh, _ = run_tta(model_d, img, device)
            axes[0, c].imshow(img)
            axes[0, c].set_title(f"{tag}: {os.path.basename(p)}", fontsize=8, fontfamily="serif", fontweight="bold")
            axes[0, c].set_xticks([]); axes[0, c].set_yticks([])
            if c == 0:
                axes[0, c].set_ylabel("Low-Light", fontsize=8, fontfamily="serif", fontweight="bold")

            axes[1, c].imshow(enh)
            axes[1, c].set_xticks([]); axes[1, c].set_yticks([])
            if c == 0:
                axes[1, c].set_ylabel("HybridMIRNet", fontsize=8, fontfamily="serif", fontweight="bold")

        plt.tight_layout(pad=0.6)
        fig.savefig(os.path.join(OUT_DIR, "fig6_realworld_benchmarks.png"), dpi=250, bbox_inches="tight")
        plt.close(fig)
        print("  ✓ Figure 6 saved (fig6_realworld_benchmarks.png)")


if __name__ == "__main__":
    main()

