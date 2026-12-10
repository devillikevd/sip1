"""Phase 5 Unified Ablation Table across identical 40ep (128x128) and full-schedule runs."""

import csv
import json
import os
import sys

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import lpips
import torch

from scripts.evaluate_unified import build_datasets, evaluate_pairs, load_model_from_spec


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    datasets = build_datasets(exclude_our485_md5=True)
    splits = ["val35", "eval15"]

    specs = [
        # 15-epoch identical recipe (seed 42) isolating structural modules
        ("15ep_B_Baseline_MIRNet", "B", "experiments/ablation_B_15ep/checkpoints/best_model.pth", False, 32.21, 1755.7),
        ("15ep_C_Plus_CurveOnly", "C", "experiments/ablation_C_15ep/checkpoints/best_model.pth", False, 32.28, 1789.8),
        ("15ep_E_Plus_FusionOnly", "E", "experiments/ablation_E_15ep/checkpoints/best_model.pth", False, 32.47, 1799.2),
        ("15ep_D_Curve_Plus_Fusion", "D", "experiments/ablation_D_15ep/checkpoints/best_model.pth", False, 32.55, 1834.3),
        # 40-epoch identical recipe (128x128, seed 42) isolating Phase 2 & Phase 3
        ("40ep_D_BaselineRecipe", "D", "experiments/p1_ablation_a_s42/checkpoints/best_model.pth", False, 32.55, 1834.3),
        ("40ep_E_FusionOnly_P2", "E", "experiments/p2_configE_40ep/checkpoints/best_model.pth", False, 32.47, 1799.2),
        ("40ep_D_Full_P2_sRGB", "D", "experiments/p2_full_srgb_40ep/checkpoints/best_model.pth", False, 32.62, 1836.0),
        ("40ep_D_Full_P2_HVI", "D", "experiments/p2_full_hvi_40ep/checkpoints/best_model.pth", False, 32.62, 1836.0),
        ("40ep_L_MIR_Distilled", "L_MIR", "experiments/p3_lmir_40ep/checkpoints/best_model.pth", False, 5.48, 326.8),
        ("40ep_L_RST_Distilled", "L_RST", "experiments/p3_lrst_40ep/checkpoints/best_model.pth", False, 2.89, 156.6),
        # Full schedule models
        ("130ep_Clean_B_MIRNet", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth", False, 32.21, 1755.7),
        ("130ep_Clean_D_Hybrid", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False, 32.55, 1834.3),
        ("120ep_L_MIR_EMA", "L_MIR", "experiments/p3_lmir_s2_256/checkpoints/best_ema_model.pth", True, 5.48, 326.8),
    ]

    all_485_ckpt = "experiments/p5_lmir_all485_s2/checkpoints/latest_checkpoint.pth"
    if os.path.isfile(all_485_ckpt):
        specs.append(("60ep_L_MIR_All485_EMA", "L_MIR", all_485_ckpt, True, 5.48, 326.8))

    rows = []
    full = {}
    for label, cfg, ckpt, use_ema, params_m, gmacs in specs:
        if not os.path.isfile(ckpt):
            print(f"[SKIP] missing {ckpt}")
            continue
        model = load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)
        full[label] = {"params_m": params_m, "gmacs": gmacs}
        for sname in splits:
            res = evaluate_pairs(model, datasets[sname], device, lpips_fn, use_tta=False)
            full[label][sname] = res
            std_m = res["standard"]
            gtm_m = res["gt_mean"]
            rows.append({
                "model": label,
                "params_m": params_m,
                "gmacs": gmacs,
                "split": sname,
                "psnr": round(std_m["psnr"], 4),
                "ssim": round(std_m["ssim"], 4),
                "lpips": round(std_m["lpips"], 4),
                "de76": round(std_m["de76"], 4),
                "gtm_psnr": round(gtm_m["psnr"], 4),
                "gtm_ssim": round(gtm_m["ssim"], 4),
            })
            print(
                f"[{label:26s} | {sname:6s}] PSNR={std_m['psnr']:.2f}  SSIM={std_m['ssim']:.4f}  "
                f"LPIPS={std_m['lpips']:.4f}  dE76={std_m['de76']:.2f}  GTM={gtm_m['psnr']:.2f}",
                flush=True,
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase5_ablation_table.json"), "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    with open(os.path.join(ROOT, "results", "phase5_ablation_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(ROOT, "results", "phase5_ablation_table.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 5 Unified Ablation Table\n\n")
        f.write("| Model | Params (M) | GMACs | Split | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔE76 ↓ | GT-Mean PSNR ↑ |\n")
        f.write("|---|---:|---:|---|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['model']} | {r['params_m']:.2f} | {r['gmacs']:.1f} | {r['split']} | "
                f"{r['psnr']:.2f} | {r['ssim']:.4f} | {r['lpips']:.4f} | {r['de76']:.2f} | {r['gtm_psnr']:.2f} |\n"
            )
    print("\nSaved results/phase5_ablation_table.{json,csv,md}")


if __name__ == "__main__":
    main()
