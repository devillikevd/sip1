"""
generate_qualitative.py
-----------------------
Generate side-by-side qualitative comparison images for the paper.
Saves a panel: [Low Input | Config A Output | Config D Output | Ground Truth]
for a subset of eval15 images.

Usage:
    python scripts/generate_qualitative.py
"""

import sys
import os
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ── Utility functions ─────────────────────────────────────────────────────────

def load_rgb(path):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def infer(model, img_np, device):
    h, w = img_np.shape[:2]
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4
    t = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    if pad_h > 0 or pad_w > 0:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode='reflect')
    with torch.no_grad():
        try:
            out = model(t)
        except Exception as e:
            print(f"  Inference error: {e}")
            return img_np
    out = out[:, :, :h, :w]
    return np.clip(out.squeeze(0).cpu().float().numpy().transpose(1, 2, 0), 0, 1)


def psnr(pred, gt):
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return 10 * np.log10(1.0 / mse)


# ── Load models ───────────────────────────────────────────────────────────────

def load_models(device):
    models = {}

    # Config A
    try:
        from models.illumination_curve import IlluminationCurveEstimator
        m = IlluminationCurveEstimator()
        ckpt = torch.load("experiments/config_A/checkpoints/best_model.pth",
                          map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        m.load_state_dict(ckpt, strict=False)
        m.to(device).eval()
        models['Config A\n(Illum. Only)'] = m
        print("  Config A loaded.")
    except Exception as e:
        print(f"  Config A load failed: {e}")

    # Config D
    try:
        from models.hybrid_mirnet import HybridMIRNet
        m = HybridMIRNet()
        ckpt = torch.load("experiments/config_D/checkpoints/best_model.pth",
                          map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        m.load_state_dict(ckpt, strict=False)
        m.to(device).eval()
        models['Config D\n(HybridMIRNet)'] = m
        print("  Config D loaded.")
    except Exception as e:
        print(f"  Config D load failed: {e}")

    return models


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs("paper_figures", exist_ok=True)
    os.makedirs("Results/comparisons", exist_ok=True)

    low_dir = "data/LOL/eval15/low"
    high_dir = "data/LOL/eval15/high"
    if not os.path.exists(low_dir):
        print("ERROR: eval15 not found.")
        return

    low_files = sorted([f for f in os.listdir(low_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    print(f"Found {len(low_files)} eval15 images. Loading models...")
    models = load_models(device)

    if not models:
        print("No models loaded. Cannot generate qualitative comparisons.")
        return

    # Pick up to 4 representative images
    n_show = min(4, len(low_files))
    # Try to pick diverse indices
    if len(low_files) >= 4:
        indices = [0, len(low_files)//3, 2*len(low_files)//3, len(low_files)-1]
    else:
        indices = list(range(len(low_files)))

    selected = [low_files[i] for i in indices[:n_show]]
    print(f"Selected images for qualitative figure: {selected}")

    # ── Build figure ──────────────────────────────────────────────────────────
    model_names = list(models.keys())
    n_cols = 2 + len(model_names)  # Low | Model(s) | GT
    n_rows = len(selected)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.2, n_rows * 2.8),
                              dpi=150)
    if n_rows == 1:
        axes = [axes]

    col_titles = ['Low Input'] + model_names + ['Ground Truth']

    for row_i, fname in enumerate(selected):
        low_path = os.path.join(low_dir, fname)
        high_path = os.path.join(high_dir, fname)
        # Try alternate extension for GT
        if not os.path.exists(high_path):
            base = os.path.splitext(fname)[0]
            for ext in ['.png', '.jpg']:
                c = os.path.join(high_dir, base + ext)
                if os.path.exists(c):
                    high_path = c
                    break

        low_rgb = load_rgb(low_path)
        high_rgb = load_rgb(high_path) if os.path.exists(high_path) else None

        images = [low_rgb]
        psnr_labels = ['']

        for mname, model in models.items():
            if low_rgb is not None:
                pred = infer(model, low_rgb, device)
                images.append(pred)
                if high_rgb is not None:
                    p = psnr(pred, high_rgb if pred.shape == high_rgb.shape else
                             cv2.resize(high_rgb, (pred.shape[1], pred.shape[0]),
                                        interpolation=cv2.INTER_LANCZOS4).astype(np.float32))
                    psnr_labels.append(f'PSNR: {p:.2f} dB')
                else:
                    psnr_labels.append('')
            else:
                images.append(np.zeros((64, 64, 3), dtype=np.float32))
                psnr_labels.append('')

        images.append(high_rgb if high_rgb is not None else np.zeros((64, 64, 3)))
        psnr_labels.append('Reference')

        for col_j, (img, plabel) in enumerate(zip(images, psnr_labels)):
            ax = axes[row_i][col_j]
            if img is not None:
                ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])

            # Column title on first row
            if row_i == 0:
                ax.set_title(col_titles[col_j], fontsize=9, fontweight='bold', pad=4)

            # PSNR label below
            if plabel:
                ax.set_xlabel(plabel, fontsize=7.5, labelpad=2)

            # Row image name on first column
            if col_j == 0:
                ax.set_ylabel(fname, fontsize=7, rotation=0, ha='right', va='center',
                               labelpad=60)

        # Save individual row comparison
        fig_row, ax_row = plt.subplots(1, n_cols, figsize=(n_cols * 3.5, 3.0), dpi=120)
        for col_j, (img, plabel) in enumerate(zip(images, psnr_labels)):
            ax_row[col_j].imshow(np.clip(img, 0, 1) if img is not None else np.zeros((64,64,3)))
            ax_row[col_j].set_xticks([])
            ax_row[col_j].set_yticks([])
            ax_row[col_j].set_title(col_titles[col_j], fontsize=9, fontweight='bold')
            if plabel:
                ax_row[col_j].set_xlabel(plabel, fontsize=8)
        fig_row.suptitle(f'Sample: {fname}', fontsize=10)
        fig_row.tight_layout()
        base_name = os.path.splitext(fname)[0]
        fig_row.savefig(f"Results/comparisons/comparison_{base_name}.png", bbox_inches='tight', dpi=150)
        plt.close(fig_row)

    fig.suptitle('SecureVision — Qualitative Comparison on LOL eval15',
                 fontsize=11, fontweight='bold', y=1.01)
    fig.tight_layout()
    out_png = "paper_figures/fig4_qualitative.png"
    out_pdf = "paper_figures/fig4_qualitative.pdf"
    fig.savefig(out_png, bbox_inches='tight', dpi=150)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f"\nQualitative comparison saved:")
    print(f"  {out_png}")
    print(f"  {out_pdf}")
    print(f"  Individual comparisons in Results/comparisons/")


if __name__ == "__main__":
    main()

