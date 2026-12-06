"""Comprehensive evaluation across LOL val35, LOL eval15, LOL-v2 Real, and LOL-v2 Synthetic.

Evaluates saved checkpoints cleanly without modifying or leaking test splits,
computing PSNR, scikit-image RGB SSIM, PIQ SSIM, AlexNet LPIPS, CIELAB dE76,
MS-SSIM, FSIM, VIF, GMSD, internal map statistics (L, Ws, Wc), and Wilcoxon tests.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import lpips
import numpy as np
import piq
import torch
from PIL import Image
from scipy.stats import wilcoxon
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from torchvision.transforms.functional import to_tensor

from dataset import _list_image_files
from models.hybrid_mirnet import build_ablation_model


def load_rgb_np(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def verify_pair_names(low_files: list[str], high_files: list[str], strip_r: bool = False):
    assert len(low_files) == len(high_files) and len(low_files) > 0
    for lp, hp in zip(low_files, high_files):
        lb = os.path.basename(lp)
        hb = os.path.basename(hp)
        if strip_r and lb.startswith("r"):
            lb = lb[1:]
        assert lb == hb, f"Pair mismatch: {lp} vs {hp}"


def evaluate_model_on_split(
    cfg: str,
    ckpt_path: str,
    low_dir: str,
    high_dir: str,
    device: torch.device,
    lpips_fn,
    strip_r: bool = False,
    extended_fr: bool = False,
) -> dict:
    low_files = _list_image_files(low_dir)
    high_files = _list_image_files(high_dir)
    verify_pair_names(low_files, high_files, strip_r=strip_r)

    model = build_ablation_model(cfg).to(device).eval()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    model.load_state_dict(state)

    per_image = []
    l_means, l_mins, l_maxs = [], [], []
    ws_means, wc_means = [], []

    with torch.no_grad():
        for lp, hp in zip(low_files, high_files):
            low_np = load_rgb_np(lp)
            gt_np = load_rgb_np(hp)
            x = torch.from_numpy(low_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            y = torch.from_numpy(gt_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

            out_dict = model(x, return_dict=True)
            pred_t = out_dict["enhanced"].clamp(0.0, 1.0)
            pred_np = pred_t.squeeze(0).permute(1, 2, 0).cpu().numpy()

            psnr_v = float(compare_psnr(gt_np, pred_np, data_range=1.0))
            ssim_v = float(compare_ssim(gt_np, pred_np, data_range=1.0, channel_axis=2))
            piq_ssim_v = float(piq.ssim(pred_t, y, data_range=1.0).item())
            lpips_v = float(lpips_fn(pred_t * 2.0 - 1.0, y * 2.0 - 1.0).item())
            de76_v = float(np.sqrt(np.sum((rgb2lab(pred_np) - rgb2lab(gt_np)) ** 2, axis=-1)).mean())

            row = {
                "image": os.path.basename(lp),
                "psnr": psnr_v,
                "ssim": ssim_v,
                "piq_ssim": piq_ssim_v,
                "lpips": lpips_v,
                "de76": de76_v,
            }
            if extended_fr:
                row["ms_ssim"] = float(piq.multi_scale_ssim(pred_t, y, data_range=1.0).item())
                row["fsim"] = float(piq.fsim(pred_t, y, data_range=1.0).item())
                row["vif"] = float(piq.vif_p(pred_t, y, data_range=1.0).item())
                row["gmsd"] = float(piq.gmsd(pred_t, y, data_range=1.0).item())
            per_image.append(row)

            if "illumination_map" in out_dict:
                lm = out_dict["illumination_map"].detach().cpu()
                l_means.append(float(lm.mean().item()))
                l_mins.append(float(lm.min().item()))
                l_maxs.append(float(lm.max().item()))
            if "fusion_weights" in out_dict and out_dict["fusion_weights"]:
                fw = out_dict["fusion_weights"]
                if "spatial_weights" in fw:
                    ws_means.append(fw["spatial_weights"].squeeze(0).mean(dim=(1, 2)).cpu().numpy())
                if "channel_weights" in fw:
                    wc_means.append(fw["channel_weights"].squeeze(0).mean(dim=(1, 2, 3)).cpu().numpy())

    keys = [k for k in per_image[0] if k != "image"]
    summary = {k: float(np.mean([r[k] for r in per_image])) for k in keys}
    summary["num_images"] = len(per_image)
    if l_means:
        summary["L_mean"] = float(np.mean(l_means))
        summary["L_min"] = float(np.min(l_mins))
        summary["L_max"] = float(np.max(l_maxs))
    if ws_means:
        summary["Ws_mean"] = [float(v) for v in np.mean(ws_means, axis=0)]
    if wc_means:
        summary["Wc_mean"] = [float(v) for v in np.mean(wc_means, axis=0)]
    if hasattr(model, "illumination") and hasattr(model.illumination, "gain_scale"):
        summary["gamma"] = float(model.illumination.gain_scale.item())

    return {"summary": summary, "per_image": per_image}


def default_splits() -> dict[str, tuple[str, str, bool]]:
    splits = {
        "val35": (
            os.path.join(ROOT, "data/LOL_split/val/low"),
            os.path.join(ROOT, "data/LOL_split/val/high"),
            False,
        ),
        "eval15": (
            os.path.join(ROOT, "data/LOL/eval15/low"),
            os.path.join(ROOT, "data/LOL/eval15/high"),
            False,
        ),
        "lolv2_real": (
            os.path.join(ROOT, "data/LOLv2/Real_captured/Test/Input"),
            os.path.join(ROOT, "data/LOLv2/Real_captured/Test/GT"),
            False,
        ),
        "lolv2_syn": (
            os.path.join(ROOT, "data/LOLv2/Synthetic/Test/Input"),
            os.path.join(ROOT, "data/LOLv2/Synthetic/Test/GT"),
            True,
        ),
    }
    return {k: v for k, v in splits.items() if os.path.isdir(v[0]) and os.path.isdir(v[1])}


def discover_checkpoints() -> list[tuple[str, str, str]]:
    candidates = [
        ("A_20ep", "A", "experiments/config_A/checkpoints/best_model.pth"),
        ("B_15ep_s42", "B", "experiments/ablation_B_15ep/checkpoints/best_model.pth"),
        ("B_15ep_s123", "B", "experiments/ablation_B_15ep_seed123/checkpoints/best_model.pth"),
        ("B_15ep_s456", "B", "experiments/ablation_B_15ep_seed456/checkpoints/best_model.pth"),
        ("C_15ep_s42", "C", "experiments/ablation_C_15ep/checkpoints/best_model.pth"),
        ("C_15ep_s123", "C", "experiments/ablation_C_15ep_seed123/checkpoints/best_model.pth"),
        ("C_15ep_s456", "C", "experiments/ablation_C_15ep_seed456/checkpoints/best_model.pth"),
        ("D_15ep_s42", "D", "experiments/ablation_D_15ep/checkpoints/best_model.pth"),
        ("D_15ep_s123", "D", "experiments/ablation_D_15ep_seed123/checkpoints/best_model.pth"),
        ("D_15ep_s456", "D", "experiments/ablation_D_15ep_seed456/checkpoints/best_model.pth"),
        ("E_15ep_s42", "E", "experiments/ablation_E_15ep/checkpoints/best_model.pth"),
        ("E_15ep_s123", "E", "experiments/ablation_E_15ep_seed123/checkpoints/best_model.pth"),
        ("E_15ep_s456", "E", "experiments/ablation_E_15ep_seed456/checkpoints/best_model.pth"),
        ("F_15ep_s42", "F", "experiments/ablation_F_15ep/checkpoints/best_model.pth"),
        ("F_15ep_s123", "F", "experiments/ablation_F_15ep_seed123/checkpoints/best_model.pth"),
        ("F_15ep_s456", "F", "experiments/ablation_F_15ep_seed456/checkpoints/best_model.pth"),
        ("G_15ep_s42", "G", "experiments/ablation_G_15ep/checkpoints/best_model.pth"),
        ("G_15ep_s123", "G", "experiments/ablation_G_15ep_seed123/checkpoints/best_model.pth"),
        ("G_15ep_s456", "G", "experiments/ablation_G_15ep_seed456/checkpoints/best_model.pth"),
        ("D_130ep_legacy", "D", "experiments/config_D/checkpoints/best_model.pth"),
        ("B_130ep_clean", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth"),
        ("D_130ep_clean", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth"),
    ]
    out = []
    for tag, cfg, rel in candidates:
        full = os.path.join(ROOT, rel)
        if os.path.isfile(full):
            out.append((tag, cfg, full))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "experiments/eval_results/comprehensive_eval.json"))
    parser.add_argument("--splits", nargs="*", default=None)
    parser.add_argument("--tags", nargs="*", default=None)
    parser.add_argument("--extended_fr", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    splits = default_splits()
    if args.splits:
        splits = {k: v for k, v in splits.items() if k in args.splits}
    ckpts = discover_checkpoints()
    if args.tags:
        ckpts = [c for c in ckpts if c[0] in args.tags]

    results = {}
    if os.path.isfile(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            results = json.load(f)

    for tag, cfg, ck_path in ckpts:
        results.setdefault(tag, {"config": cfg, "checkpoint": os.path.relpath(ck_path, ROOT), "splits": {}})
        for sname, (ldir, hdir, strip_r) in splits.items():
            print(f"[{tag} | {sname}] Evaluating...")
            res = evaluate_model_on_split(
                cfg, ck_path, ldir, hdir, device, lpips_fn, strip_r=strip_r, extended_fr=args.extended_fr
            )
            results[tag]["splits"][sname] = res
            sm = res["summary"]
            print(
                f"  -> PSNR={sm['psnr']:.3f}, SSIM={sm['ssim']:.4f}, "
                f"LPIPS={sm['lpips']:.4f}, dE76={sm['de76']:.2f}"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved comprehensive evaluation to {args.out}")


if __name__ == "__main__":
    main()

