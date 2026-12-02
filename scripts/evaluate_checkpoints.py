"""
evaluate_checkpoints.py
-----------------------
Evaluate trained SecureVision checkpoints on the LOL eval15 set.
Computes per-image PSNR and SSIM, saves a CSV, and prints a summary.

Usage:
    python scripts/evaluate_checkpoints.py

Requires: torch, torchvision, numpy, opencv-python, scikit-image
"""

import sys
import os
import csv
import json
import time
import warnings
import gc
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import torch
import torch.nn.functional as F

try:
    from skimage.metrics import peak_signal_noise_ratio as compare_psnr
    from skimage.metrics import structural_similarity as compare_ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("WARNING: scikit-image not found. Using manual PSNR/SSIM implementations.")


def psnr_manual(img1, img2, data_range=1.0):
    """Manual PSNR computation (numpy arrays, range [0,1])."""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return 10 * np.log10((data_range ** 2) / mse)


def ssim_manual(img1, img2, data_range=1.0):
    """Simplified SSIM (single channel average over RGB)."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    ssim_vals = []
    for c in range(img1.shape[2]):
        x = img1[:, :, c].astype(np.float64)
        y = img2[:, :, c].astype(np.float64)
        mu_x = np.mean(x)
        mu_y = np.mean(y)
        sig_x = np.var(x)
        sig_y = np.var(y)
        sig_xy = np.mean((x - mu_x) * (y - mu_y))
        num = (2 * mu_x * mu_y + C1) * (2 * sig_xy + C2)
        den = (mu_x**2 + mu_y**2 + C1) * (sig_x + sig_y + C2)
        ssim_vals.append(num / den)
    return float(np.mean(ssim_vals))


def compute_metrics(pred_np, gt_np):
    """pred_np and gt_np: float32 HxWx3 arrays in [0,1]."""
    if HAS_SKIMAGE:
        psnr = compare_psnr(gt_np, pred_np, data_range=1.0)
        ssim = compare_ssim(gt_np, pred_np, data_range=1.0, channel_axis=2)
    else:
        psnr = psnr_manual(pred_np, gt_np)
        ssim = ssim_manual(pred_np, gt_np)
    return float(psnr), float(ssim)


def load_model_config_A(device):
    """Load Config A — IlluminationCurveEstimator standalone."""
    from models.illumination_curve import IlluminationCurveEstimator
    model = IlluminationCurveEstimator()
    ckpt_path = "experiments/config_A/checkpoints/best_model.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Config A checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Handle wrapped state dicts
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    print(f"  Config A loaded from {ckpt_path}")
    return model


def load_model_config_D(device):
    """Load Config D — Full HybridMIRNet."""
    from models.hybrid_mirnet import HybridMIRNet
    model = HybridMIRNet()
    ckpt_path = "experiments/config_D/checkpoints/best_model.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Config D checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    print(f"  Config D loaded from {ckpt_path}")
    return model


def infer_image(model, img_np, device, patch_size=None):
    """
    Run model inference on a single HxWx3 float32 numpy image [0,1].
    Returns HxWx3 float32 numpy array [0,1].
    """
    h, w = img_np.shape[:2]
    # Pad to multiples of 4 if needed
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4

    img_t = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    if pad_h > 0 or pad_w > 0:
        img_t = F.pad(img_t, (0, pad_w, 0, pad_h), mode='reflect')

    with torch.no_grad():
        try:
            out = model(img_t)
        except Exception as e:
            print(f"    Model forward error: {e}")
            return img_np  # Return input on failure

    out = out[:, :, :h, :w]
    out_np = out.squeeze(0).cpu().float().numpy().transpose(1, 2, 0)
    out_np = np.clip(out_np, 0.0, 1.0)
    return out_np


def evaluate_on_eval15(model, model_name, device, out_dir):
    """Evaluate a model on the LOL eval15 set."""
    low_dir = "data/LOL/eval15/low"
    high_dir = "data/LOL/eval15/high"

    if not os.path.exists(low_dir) or not os.path.exists(high_dir):
        print(f"  ERROR: eval15 dataset not found at {low_dir}")
        return [], 0.0, 0.0

    low_files = sorted([f for f in os.listdir(low_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    print(f"  Found {len(low_files)} images in eval15/low")

    rows = []
    os.makedirs(out_dir, exist_ok=True)

    for fname in low_files:
        low_path = os.path.join(low_dir, fname)
        # Find matching high image (same name)
        high_path = os.path.join(high_dir, fname)
        if not os.path.exists(high_path):
            # Try without extension
            base = os.path.splitext(fname)[0]
            for ext in ['.png', '.jpg', '.jpeg']:
                candidate = os.path.join(high_dir, base + ext)
                if os.path.exists(candidate):
                    high_path = candidate
                    break

        if not os.path.exists(high_path):
            print(f"    No matching GT for {fname}, skipping")
            continue

        # Load images
        low_bgr = cv2.imread(low_path)
        high_bgr = cv2.imread(high_path)
        if low_bgr is None or high_bgr is None:
            print(f"    Failed to load {fname}")
            continue

        low_rgb = cv2.cvtColor(low_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        high_rgb = cv2.cvtColor(high_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Resize GT to match input if needed
        if low_rgb.shape != high_rgb.shape:
            high_rgb = cv2.resize(high_rgb, (low_rgb.shape[1], low_rgb.shape[0]),
                                   interpolation=cv2.INTER_LANCZOS4)

        # Inference
        t0 = time.time()
        pred_rgb = infer_image(model, low_rgb, device)
        elapsed = time.time() - t0

        # Metrics
        psnr, ssim = compute_metrics(pred_rgb, high_rgb)
        rows.append({'image': fname, 'psnr': psnr, 'ssim': ssim, 'time_s': elapsed})

        # Save output image
        pred_bgr = cv2.cvtColor((pred_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out_dir, f"{model_name}_{fname}"), pred_bgr)

        print(f"    {fname}: PSNR={psnr:.2f} dB, SSIM={ssim:.4f}, t={elapsed:.2f}s")

    if rows:
        avg_psnr = np.mean([r['psnr'] for r in rows])
        avg_ssim = np.mean([r['ssim'] for r in rows])
    else:
        avg_psnr, avg_ssim = 0.0, 0.0

    return rows, avg_psnr, avg_ssim


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"scikit-image available: {HAS_SKIMAGE}\n")

    os.makedirs("experiments/eval_results", exist_ok=True)
    all_results = {}

    # ── Config A ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print("Evaluating Config A (IlluminationCurveEstimator, 20 epochs)")
    print("=" * 60)
    try:
        model_A = load_model_config_A(device)
        out_dir_A = "experiments/eval_results/config_A_outputs"
        rows_A, avg_psnr_A, avg_ssim_A = evaluate_on_eval15(model_A, "configA", device, out_dir_A)

        print(f"\n  Config A RESULTS on eval15 ({len(rows_A)} images):")
        print(f"    Average PSNR: {avg_psnr_A:.4f} dB")
        print(f"    Average SSIM: {avg_ssim_A:.4f}")

        # Save per-image CSV
        csv_path = "experiments/eval_results/config_A_per_image.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['image', 'psnr', 'ssim', 'time_s'])
            writer.writeheader()
            writer.writerows(rows_A)
        print(f"    Per-image CSV: {csv_path}")

        all_results['config_A'] = {
            'checkpoint': 'experiments/config_A/checkpoints/best_model.pth',
            'trained_epochs': 20,
            'eval_images': len(rows_A),
            'avg_psnr': round(avg_psnr_A, 4),
            'avg_ssim': round(avg_ssim_A, 4),
            'status': 'evaluated'
        }
        if 'model_A' in locals():
            if 'model_A' in locals():
                del model_A
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    except Exception as e:
        print(f"  Config A evaluation FAILED: {e}")
        import traceback; traceback.print_exc()
        all_results['config_A'] = {'status': f'failed: {e}'}

    if 'model_A' in locals():
        del model_A
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print()

    # ── Config D ──────────────────────────────────────────────────────────────
    summary_d_path = "experiments/config_D/training_summary.json"
    trained_epochs_d = 100
    if os.path.exists(summary_d_path):
        with open(summary_d_path, 'r') as sf:
            trained_epochs_d = int(json.load(sf).get('final_epoch', 100))

    print("=" * 60)
    print(f"Evaluating Config D (HybridMIRNet, {trained_epochs_d} epochs)")
    print("=" * 60)
    try:
        model_D = load_model_config_D(device)
        out_dir_D = "experiments/eval_results/config_D_outputs"
        rows_D, avg_psnr_D, avg_ssim_D = evaluate_on_eval15(model_D, "configD", device, out_dir_D)

        print(f"\n  Config D RESULTS on eval15 ({len(rows_D)} images):")
        print(f"    Average PSNR: {avg_psnr_D:.4f} dB")
        print(f"    Average SSIM: {avg_ssim_D:.4f}")

        csv_path = "experiments/eval_results/config_D_per_image.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['image', 'psnr', 'ssim', 'time_s'])
            writer.writeheader()
            writer.writerows(rows_D)
        print(f"    Per-image CSV: {csv_path}")

        all_results['config_D'] = {
            'checkpoint': 'experiments/config_D/checkpoints/best_model.pth',
            'trained_epochs': trained_epochs_d,
            'eval_images': len(rows_D),
            'avg_psnr': round(avg_psnr_D, 4),
            'avg_ssim': round(avg_ssim_D, 4),
            'status': 'evaluated'
        }
        del model_D
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    except Exception as e:
        print(f"  Config D evaluation FAILED: {e}")
        import traceback; traceback.print_exc()
        all_results['config_D'] = {'status': f'failed: {e}'}

    print()

    # ── Save summary JSON ─────────────────────────────────────────────────────
    summary_path = "experiments/eval_results/evaluation_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"Evaluation summary saved: {summary_path}")

    # ── Print final table ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("FINAL EVALUATION RESULTS (LOL eval15)")
    print("=" * 60)
    print(f"{'Config':<20} {'PSNR (dB)':<15} {'SSIM':<10} {'Status'}")
    print("-" * 60)
    for cfg, res in all_results.items():
        if res.get('status', '').startswith('failed'):
            print(f"{cfg:<20} {'FAILED':<15} {'FAILED':<10} {res['status']}")
        else:
            print(f"{cfg:<20} {res.get('avg_psnr', 'N/A'):<15} {res.get('avg_ssim', 'N/A'):<10} {res.get('status', 'unknown')}")
    print("=" * 60)
    print("\nNote: Config B and C were not trained; no evaluation possible.")
    print(f"Note: Config D evaluated after {all_results.get('config_D', {}).get('trained_epochs', 100)} epochs.")


if __name__ == "__main__":
    main()

