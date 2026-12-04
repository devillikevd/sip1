"""Compute verified deep diagnostics, GMACs, VRAM, perceptual metrics, and 35-val Wilcoxon tests."""
import glob
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import piq
import lpips
from PIL import Image
from scipy.stats import wilcoxon
from torchvision.transforms.functional import to_tensor

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)

from models.hybrid_mirnet import HybridMIRNet, build_ablation_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_rgb_tensor(path: str) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    return to_tensor(im).unsqueeze(0).to(device)


def measure_macs(model: nn.Module, inp: torch.Tensor) -> dict[str, float]:
    macs_by_stage = {"stage1_curve": 0.0, "stage2_mirnet": 0.0, "stage3_aff": 0.0, "stage4_refine": 0.0, "other": 0.0}
    hooks = []

    def make_hook(name: str):
        if name.startswith("illumination"):
            bucket = "stage1_curve"
        elif name.startswith("mirnet"):
            bucket = "stage2_mirnet"
        elif name.startswith("fusion"):
            bucket = "stage3_aff"
        elif name.startswith("refinement"):
            bucket = "stage4_refine"
        else:
            bucket = "other"

        def hook(mod, inputs, output):
            if isinstance(mod, nn.Conv2d) and isinstance(output, torch.Tensor):
                out_h, out_w = output.shape[2], output.shape[3]
                k_h, k_w = mod.kernel_size
                cin_per_g = mod.in_channels // mod.groups
                m = out_h * out_w * mod.out_channels * cin_per_g * k_h * k_w
                macs_by_stage[bucket] += float(m)
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        _ = model(inp)
    for h in hooks:
        h.remove()
    return {k: v / 1e9 for k, v in macs_by_stage.items()}  # GMACs


def main():
    model_d = HybridMIRNet().to(device).eval()
    ck_d = torch.load(os.path.join(ROOT, "experiments/config_D/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_d.load_state_dict(ck_d["model_state_dict"] if "model_state_dict" in ck_d else ck_d)

    # 1. GMACs & Peak VRAM at 600x400
    x_dummy = torch.rand(1, 3, 400, 600, device=device)
    gmacs = measure_macs(model_d, x_dummy)
    total_gmacs = sum(gmacs.values())
    print("=== 1. GMACs (600x400) ===")
    for k, v in gmacs.items():
        print(f"  {k}: {v:.3f} GMACs ({v/total_gmacs*100:.2f}%)")
    print(f"  TOTAL: {total_gmacs:.3f} GMACs")

    for amp_mode in [False, True]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            if amp_mode:
                with torch.amp.autocast("cuda"):
                    _ = model_d(x_dummy)
            else:
                _ = model_d(x_dummy)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"  Peak VRAM (600x400, FP16={amp_mode}): {peak_mb:.1f} MB")

    # 2. Learned parameters & AFF weight diagnostics on eval15
    print("\n=== 2. Learned Curve & AFF Diagnostics (eval15) ===")
    print(f"  Learned gamma (gain_scale): {model_d.illumination.gain_scale.item():.4f}")
    w_cp_vals, ws_means, wc_means = [], [], []
    eval_lows = sorted(glob.glob(os.path.join(ROOT, "data/LOL/eval15/low/*.png")))
    with torch.no_grad():
        for lp in eval_lows:
            x = load_rgb_tensor(lp)
            out_dict = model_d(x, return_dict=True)
            if not w_cp_vals:
                print("  return_dict keys:", list(out_dict.keys()))
            ws = out_dict["fusion_weights"]["spatial_weights"].squeeze(0).mean(dim=(1, 2)).cpu().numpy()
            wc = out_dict["fusion_weights"]["channel_weights"].squeeze(0).mean(dim=(1, 2, 3)).cpu().numpy()
            ws_means.append(ws)
            wc_means.append(wc)
            c_out = model_d.illumination(x, return_dict=True)
            if "w_cp" in c_out:
                w_cp_vals.append(c_out["w_cp"].mean().item())
    print(f"  Mean AFF Spatial Weights [Orig, MIRNet, Illum]: {np.mean(ws_means, axis=0).round(4)} +/- {np.std(ws_means, axis=0).round(4)}")
    print(f"  Mean AFF Channel Weights [Orig, MIRNet, Illum]: {np.mean(wc_means, axis=0).round(4)} +/- {np.std(wc_means, axis=0).round(4)}")
    if w_cp_vals:
        print(f"  Mean w_cp across eval15: {np.mean(w_cp_vals):.4f} +/- {np.std(w_cp_vals):.4f}")

    # 3. Full-Reference Perceptual Metrics on eval15 (Raw, Config A, Config D)
    model_a = build_ablation_model("A").to(device).eval()
    ck_a = torch.load(os.path.join(ROOT, "experiments/config_A/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_a.load_state_dict(ck_a["model_state_dict"])

    print("\n=== 3. Richer Full-Reference Metrics on eval15 ===")
    fr = {m: {k: [] for k in ["ms_ssim", "fsim", "vif", "gmsd"]} for m in ["Raw", "ConfigA", "ConfigD"]}
    with torch.no_grad():
        for lp in eval_lows:
            name = os.path.basename(lp)
            gp = os.path.join(ROOT, "data/LOL/eval15/high", name)
            x = load_rgb_tensor(lp)
            y = load_rgb_tensor(gp)
            oa = model_a(x).clamp(0, 1)
            od = model_d(x).clamp(0, 1)
            for tag, pred in [("Raw", x), ("ConfigA", oa), ("ConfigD", od)]:
                fr[tag]["ms_ssim"].append(piq.multi_scale_ssim(pred, y, data_range=1.0).item())
                fr[tag]["fsim"].append(piq.fsim(pred, y, data_range=1.0).item())
                fr[tag]["vif"].append(piq.vif_p(pred, y, data_range=1.0).item())
                fr[tag]["gmsd"].append(piq.gmsd(pred, y, data_range=1.0).item())
    for tag in ["Raw", "ConfigA", "ConfigD"]:
        print(f"  {tag}: MS-SSIM={np.mean(fr[tag]['ms_ssim']):.4f}, FSIM={np.mean(fr[tag]['fsim']):.4f}, VIF={np.mean(fr[tag]['vif']):.4f}, GMSD={np.mean(fr[tag]['gmsd']):.4f}")
    for metric in ["ms_ssim", "fsim", "vif", "gmsd"]:
        alt = "less" if metric == "gmsd" else "greater"
        w_stat, p_val = wilcoxon(fr["ConfigD"][metric], fr["ConfigA"][metric], alternative=alt)
        print(f"  Wilcoxon D vs A ({metric}): W={w_stat}, p={p_val:.3e}")

    # 4. Controlled 35-image held-out validation (B vs C vs D) per-image + Wilcoxon
    print("\n=== 4. Controlled 35-Image Held-Out Validation (B vs C vs D) ===")
    lpips_alex = lpips.LPIPS(net="alex").to(device).eval()
    val_lows = sorted(glob.glob(os.path.join(ROOT, "data/LOL_split/val/low/*.png")))
    print(f"  Val images count: {len(val_lows)}")
    models_bcd = {}
    for cfg, ck_rel in [
        ("B", "experiments/ablation_B_15ep/checkpoints/best_model.pth"),
        ("C", "experiments/ablation_C_15ep/checkpoints/best_model.pth"),
        ("D_s42", "experiments/ablation_D_15ep/checkpoints/best_model.pth"),
        ("D_s123", "experiments/ablation_D_15ep_seed123/checkpoints/best_model.pth"),
        ("D_s456", "experiments/ablation_D_15ep_seed456/checkpoints/best_model.pth"),
    ]:
        m_cfg = build_ablation_model(cfg[0]).to(device).eval()
        ck = torch.load(os.path.join(ROOT, ck_rel), map_location=device, weights_only=False)
        m_cfg.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
        models_bcd[cfg] = m_cfg

    val_res = {k: {"psnr": [], "ssim": [], "lpips": []} for k in models_bcd}
    with torch.no_grad():
        for lp in val_lows:
            name = os.path.basename(lp)
            gp = os.path.join(ROOT, "data/LOL_split/val/high", name)
            x = load_rgb_tensor(lp)
            y = load_rgb_tensor(gp)
            for k, m_cfg in models_bcd.items():
                pred = m_cfg(x).clamp(0, 1)
                val_res[k]["psnr"].append(piq.psnr(pred, y, data_range=1.0).item())
                val_res[k]["ssim"].append(piq.ssim(pred, y, data_range=1.0).item())
                val_res[k]["lpips"].append(lpips_alex(pred * 2 - 1, y * 2 - 1).item())

    for k in models_bcd:
        print(f"  {k}: PSNR={np.mean(val_res[k]['psnr']):.2f}, SSIM={np.mean(val_res[k]['ssim']):.4f}, LPIPS={np.mean(val_res[k]['lpips']):.4f}")
    for metric, alt in [("psnr", "two-sided"), ("ssim", "greater"), ("lpips", "less")]:
        # Average across 3 seeds per image for Config D, or compare seed 42 vs B/C
        d_mean_per_img = np.mean([val_res["D_s42"][metric], val_res["D_s123"][metric], val_res["D_s456"][metric]], axis=0)
        wb, pb = wilcoxon(d_mean_per_img, val_res["B"][metric], alternative=alt)
        wc, pc = wilcoxon(d_mean_per_img, val_res["C"][metric], alternative=alt)
        print(f"  35-val Wilcoxon ({metric}, {alt}): D_3seed vs B -> W={wb}, p={pb:.4e} | D_3seed vs C -> W={wc}, p={pc:.4e}")

    # 5. CLIP-IQA on LIME & DICM (if clip downloads/works)
    print("\n=== 5. CLIP-IQA on LIME & DICM ===")
    try:
        clipiqa = piq.CLIPIQA().to(device).eval()
        for bname in ["LIME", "DICM"]:
            bfiles = sorted(glob.glob(os.path.join(ROOT, f"data/benchmarks/{bname}/*.*")))
            c_res = {"Raw": [], "ConfigA": [], "ConfigD": []}
            with torch.no_grad():
                for fp in bfiles:
                    try:
                        x = load_rgb_tensor(fp)
                    except Exception:
                        continue
                    _, _, h, w = x.shape
                    if max(h, w) > 960:
                        s = 960.0 / max(h, w)
                        x = torch.nn.functional.interpolate(x, size=(int(h * s), int(w * s)), mode="bilinear", align_corners=False)
                    oa = model_a(x).clamp(0, 1)
                    od = model_d(x).clamp(0, 1)
                    c_res["Raw"].append(clipiqa(x).item())
                    c_res["ConfigA"].append(clipiqa(oa).item())
                    c_res["ConfigD"].append(clipiqa(od).item())
            print(f"  {bname} ({len(c_res['Raw'])} imgs) CLIP-IQA (higher=better):")
            for k, v in c_res.items():
                print(f"    {k}: {np.mean(v):.4f} +/- {np.std(v):.4f}")
    except Exception as exc:
        print("  CLIP-IQA skipped:", exc)


if __name__ == "__main__":
    main()

