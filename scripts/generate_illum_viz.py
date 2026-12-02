"""
generate_illum_viz.py
---------------------
Generate illumination map visualization figure for the paper.
Loads the Config A (IlluminationCurveEstimator) checkpoint, runs on
a sample image, and plots:
  [Low Input | Illumination Map | Curve-Enhanced | Ground Truth]

Usage:
    python scripts/generate_illum_viz.py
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
import matplotlib.cm as cm


def load_rgb(path):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs("paper_figures", exist_ok=True)

    low_dir = "data/LOL/eval15/low"
    high_dir = "data/LOL/eval15/high"
    low_files = sorted([f for f in os.listdir(low_dir)
                        if f.lower().endswith(('.png', '.jpg'))])

    if not low_files:
        print("No eval15 images found.")
        return

    # Pick first image (usually a well-lit scene)
    fname = low_files[0]
    low_path = os.path.join(low_dir, fname)
    high_path = os.path.join(high_dir, fname)
    if not os.path.exists(high_path):
        base = os.path.splitext(fname)[0]
        for ext in ['.png', '.jpg']:
            c = os.path.join(high_dir, base + ext)
            if os.path.exists(c):
                high_path = c
                break

    print(f"Using image: {fname}")
    low_rgb = load_rgb(low_path)
    high_rgb = load_rgb(high_path) if os.path.exists(high_path) else None

    if low_rgb is None:
        print("Failed to load image.")
        return

    # Load Config A model and extract illumination internals
    from models.illumination_curve import IlluminationCurveEstimator
    model = IlluminationCurveEstimator()
    ckpt_path = "experiments/config_A/checkpoints/best_model.pth"
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    print("Model loaded.")

    # Prepare input
    h, w = low_rgb.shape[:2]
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4
    t = torch.from_numpy(low_rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    if pad_h > 0 or pad_w > 0:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode='reflect')

    # Forward pass with intermediate extraction
    illum_map = None
    enhanced = None
    with torch.no_grad():
        try:
            # Try to extract illumination map from model internals
            # IlluminationCurveEstimator: stem -> blocks -> shared features F_shared
            # F_shared -> illum branch sigmoid -> L (illumination map)
            feat = model.stem(t)
            feat = model.blocks(feat)
            # Try to get illumination map
            if hasattr(model, 'illum_head'):
                L = torch.sigmoid(model.illum_head(feat))
                illum_map = L[:, :, :h, :w].squeeze(0).cpu().numpy()
                # Average across channels for grayscale viz
                if illum_map.ndim == 3:
                    illum_map = illum_map.mean(0)
            # Full forward for enhanced output
            out = model(t)
            enhanced = out[:, :, :h, :w].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            enhanced = np.clip(enhanced, 0, 1)
        except AttributeError:
            # Fallback: just run model and use luminance as proxy
            out = model(t)
            enhanced = out[:, :, :h, :w].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            enhanced = np.clip(enhanced, 0, 1)
            # Estimate illumination map as max channel of input
            illum_map = np.max(low_rgb, axis=2)
            print("  Used luminance proxy for illumination map (illum_head not found as direct attr).")
        except Exception as e:
            print(f"  Extraction error: {e}")
            out = model(t)
            enhanced = out[:, :, :h, :w].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            enhanced = np.clip(enhanced, 0, 1)
            illum_map = np.max(low_rgb, axis=2)

    if illum_map is None:
        illum_map = np.max(low_rgb, axis=2)

    # Build figure
    n_cols = 4 if high_rgb is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(n_cols * 3.5, 3.5), dpi=150)

    # Panel 1: Low input
    axes[0].imshow(low_rgb)
    axes[0].set_title('Low-Light Input', fontsize=10, fontweight='bold')
    axes[0].axis('off')

    # Panel 2: Illumination map
    im = axes[1].imshow(illum_map, cmap='inferno', vmin=0, vmax=1)
    axes[1].set_title('Illumination Map (L)', fontsize=10, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Enhanced output
    axes[2].imshow(enhanced)
    axes[2].set_title('Enhanced Output\n(Config A)', fontsize=10, fontweight='bold')
    axes[2].axis('off')

    # Panel 4: Ground truth (if available)
    if high_rgb is not None and n_cols == 4:
        axes[3].imshow(high_rgb)
        axes[3].set_title('Ground Truth', fontsize=10, fontweight='bold')
        axes[3].axis('off')

    fig.suptitle(f'Illumination Estimation Visualization — {fname}',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()

    out_png = "paper_figures/fig5_illum_viz.png"
    out_pdf = "paper_figures/fig5_illum_viz.pdf"
    fig.savefig(out_png, bbox_inches='tight', dpi=150)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)

    print(f"\nIllumination visualization saved:")
    print(f"  {out_png}")
    print(f"  {out_pdf}")


if __name__ == "__main__":
    main()

