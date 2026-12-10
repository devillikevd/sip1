"""Phase 4 Statistical Analysis: 3-seed mean +/- std, bootstrap 95% CI, paired Wilcoxon tests."""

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
import numpy as np
import torch
from scipy.stats import wilcoxon

from scripts.evaluate_unified import build_datasets, evaluate_pairs, load_model_from_spec


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    datasets = build_datasets(exclude_our485_md5=True)
    splits = ["val35", "eval15"]

    seed_groups = {
        "Config_B_15ep": [
            ("B", "experiments/ablation_B_15ep/checkpoints/best_model.pth", False),
            ("B", "experiments/ablation_B_15ep_seed123/checkpoints/best_model.pth", False),
            ("B", "experiments/ablation_B_15ep_seed456/checkpoints/best_model.pth", False),
        ],
        "Config_D_15ep": [
            ("D", "experiments/ablation_D_15ep/checkpoints/best_model.pth", False),
            ("D", "experiments/ablation_D_15ep_seed123/checkpoints/best_model.pth", False),
            ("D", "experiments/ablation_D_15ep_seed456/checkpoints/best_model.pth", False),
        ],
        "L_MIR_40ep": [
            ("L_MIR", "experiments/p3_lmir_40ep/checkpoints/best_model.pth", False),
            ("L_MIR", "experiments/p3_lmir_40ep_s123/checkpoints/best_model.pth", False),
            ("L_MIR", "experiments/p3_lmir_40ep_s456/checkpoints/best_model.pth", False),
        ],
    }

    seed_summary = {}
    seed_rows = []
    for gname, members in seed_groups.items():
        seed_summary[gname] = {}
        for sname in splits:
            psnrs, ssims, lpipss, de76s, gtm_psnrs = [], [], [], [], []
            for cfg, ckpt, use_ema in members:
                model = load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)
                res = evaluate_pairs(model, datasets[sname], device, lpips_fn, use_tta=False)
                psnrs.append(res["standard"]["psnr"])
                ssims.append(res["standard"]["ssim"])
                lpipss.append(res["standard"]["lpips"])
                de76s.append(res["standard"]["de76"])
                gtm_psnrs.append(res["gt_mean"]["psnr"])
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            stats_dict = {
                "psnr_mean": float(np.mean(psnrs)), "psnr_std": float(np.std(psnrs, ddof=1)),
                "ssim_mean": float(np.mean(ssims)), "ssim_std": float(np.std(ssims, ddof=1)),
                "lpips_mean": float(np.mean(lpipss)), "lpips_std": float(np.std(lpipss, ddof=1)),
                "de76_mean": float(np.mean(de76s)), "de76_std": float(np.std(de76s, ddof=1)),
                "gtm_psnr_mean": float(np.mean(gtm_psnrs)), "gtm_psnr_std": float(np.std(gtm_psnrs, ddof=1)),
                "per_seed_psnr": psnrs,
            }
            seed_summary[gname][sname] = stats_dict
            seed_rows.append({"group": gname, "split": sname, **stats_dict})
            print(
                f"[{gname} | {sname}] PSNR={stats_dict['psnr_mean']:.2f}±{stats_dict['psnr_std']:.2f} | "
                f"SSIM={stats_dict['ssim_mean']:.4f}±{stats_dict['ssim_std']:.4f} | "
                f"LPIPS={stats_dict['lpips_mean']:.4f}±{stats_dict['lpips_std']:.4f}",
                flush=True,
            )

    # Paired bootstrap 95% CI & Wilcoxon on per-image metrics for final models
    final_specs = [
        ("Clean_B_130ep", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth", False),
        ("Clean_D_130ep", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False),
        ("L_MIR_120ep_EMA", "L_MIR", "experiments/p3_lmir_s2_256/checkpoints/best_ema_model.pth", True),
    ]
    per_img_cache = {}
    ci_rows = []
    for label, cfg, ckpt, use_ema in final_specs:
        model = load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)
        per_img_cache[label] = {}
        for sname in splits:
            res = evaluate_pairs(model, datasets[sname], device, lpips_fn, use_tta=False)
            rows = res["per_image_standard"]
            per_img_cache[label][sname] = rows
            psnr_arr = np.array([r["psnr"] for r in rows])
            ssim_arr = np.array([r["ssim"] for r in rows])
            lpips_arr = np.array([r["lpips"] for r in rows])
            pm, plo, phi = bootstrap_ci(psnr_arr)
            sm, slo, shi = bootstrap_ci(ssim_arr)
            lm, llo, lhi = bootstrap_ci(lpips_arr)
            ci_rows.append({
                "model": label, "split": sname, "n": len(rows),
                "psnr_mean": pm, "psnr_ci95_lo": plo, "psnr_ci95_hi": phi,
                "ssim_mean": sm, "ssim_ci95_lo": slo, "ssim_ci95_hi": shi,
                "lpips_mean": lm, "lpips_ci95_lo": llo, "lpips_ci95_hi": lhi,
            })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    paired_tests = []
    pairs_to_test = [
        ("L_MIR_120ep_EMA", "Clean_B_130ep"),
        ("L_MIR_120ep_EMA", "Clean_D_130ep"),
        ("Clean_D_130ep", "Clean_B_130ep"),
    ]
    for a, b in pairs_to_test:
        for sname in splits:
            for metric in ("psnr", "ssim", "lpips"):
                va = np.array([r[metric] for r in per_img_cache[a][sname]])
                vb = np.array([r[metric] for r in per_img_cache[b][sname]])
                diff = float(np.mean(va - vb))
                try:
                    stat, pval = wilcoxon(va, vb)
                except ValueError:
                    stat, pval = 0.0, 1.0
                paired_tests.append({
                    "model_a": a, "model_b": b, "split": sname, "metric": metric,
                    "mean_diff": diff, "wilcoxon_stat": float(stat), "p_value": float(pval),
                })

    out = {"three_seed": seed_summary, "bootstrap_ci95": ci_rows, "wilcoxon_paired": paired_tests}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase4_3seed_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(ROOT, "results", "phase4_3seed_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)
    with open(os.path.join(ROOT, "results", "phase4_3seed_stats.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 4 Statistical Summary (3-Seed Mean ± Std, 95% Bootstrap CI, Wilcoxon)\n\n")
        f.write("## 1. 3-Seed Reproducibility (Seeds 42, 123, 456)\n\n")
        f.write("| Model | Split | PSNR (dB) | SSIM | LPIPS | ΔE76 | GT-Mean PSNR |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|\n")
        for r in seed_rows:
            f.write(
                f"| {r['group']} | {r['split']} | {r['psnr_mean']:.2f} ± {r['psnr_std']:.2f} | "
                f"{r['ssim_mean']:.4f} ± {r['ssim_std']:.4f} | {r['lpips_mean']:.4f} ± {r['lpips_std']:.4f} | "
                f"{r['de76_mean']:.2f} ± {r['de76_std']:.2f} | {r['gtm_psnr_mean']:.2f} ± {r['gtm_psnr_std']:.2f} |\n"
            )
        f.write("\n## 2. Bootstrap 95% Confidence Intervals (2,000 resamples)\n\n")
        f.write("| Model | Split (N) | PSNR [95% CI] | SSIM [95% CI] | LPIPS [95% CI] |\n")
        f.write("|---|---|---|---|---|\n")
        for r in ci_rows:
            f.write(
                f"| {r['model']} | {r['split']} ({r['n']}) | "
                f"{r['psnr_mean']:.2f} [{r['psnr_ci95_lo']:.2f}, {r['psnr_ci95_hi']:.2f}] | "
                f"{r['ssim_mean']:.4f} [{r['ssim_ci95_lo']:.4f}, {r['ssim_ci95_hi']:.4f}] | "
                f"{r['lpips_mean']:.4f} [{r['lpips_ci95_lo']:.4f}, {r['lpips_ci95_hi']:.4f}] |\n"
            )
        f.write("\n## 3. Paired Wilcoxon Signed-Rank Tests\n\n")
        f.write("| Comparison (A vs B) | Split | Metric | Mean Diff (A - B) | p-value |\n")
        f.write("|---|---|---|---:|---:|\n")
        for r in paired_tests:
            f.write(f"| {r['model_a']} vs {r['model_b']} | {r['split']} | {r['metric']} | {r['mean_diff']:+.4f} | {r['p_value']:.4g} |\n")
    print("\nSaved results/phase4_3seed_stats.{json,csv,md}")


if __name__ == "__main__":
    main()

