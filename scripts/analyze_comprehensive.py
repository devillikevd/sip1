"""Summarize comprehensive_eval.json with 3-seed statistics, Wilcoxon tests, and LOL-v2 overlap check."""
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_JSON = os.path.join(ROOT, "experiments/eval_results/comprehensive_eval.json")


def md5_dir(path: str) -> dict[str, str]:
    out = {}
    if not os.path.isdir(path):
        return out
    for fn in sorted(os.listdir(path)):
        if fn.lower().endswith((".png", ".jpg")):
            with open(os.path.join(path, fn), "rb") as f:
                out[hashlib.md5(f.read()).hexdigest()] = fn
    return out


def check_lolv2_overlap():
    train_gt = md5_dir(os.path.join(ROOT, "data/LOL/our485/high"))
    v1_eval_gt = md5_dir(os.path.join(ROOT, "data/LOL/eval15/high"))
    v2_real_gt = md5_dir(os.path.join(ROOT, "data/LOLv2/Real_captured/Test/GT"))
    v2_syn_gt = md5_dir(os.path.join(ROOT, "data/LOLv2/Synthetic/Test/GT"))

    ov_real_train = set(train_gt) & set(v2_real_gt)
    ov_real_eval = set(v1_eval_gt) & set(v2_real_gt)
    ov_syn_train = set(train_gt) & set(v2_syn_gt)
    print("=== MD5 File Overlap Check ===")
    print(f"  LOLv2 Real Test ({len(v2_real_gt)}) vs LOLv1 our485 ({len(train_gt)}): {len(ov_real_train)} exact matches")
    print(f"  LOLv2 Real Test ({len(v2_real_gt)}) vs LOLv1 eval15 ({len(v1_eval_gt)}): {len(ov_real_eval)} exact matches")
    print(f"  LOLv2 Syn  Test ({len(v2_syn_gt)}) vs LOLv1 our485 ({len(train_gt)}): {len(ov_syn_train)} exact matches")


def main():
    check_lolv2_overlap()
    with open(EVAL_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("\n=== Single-Model Summaries ===")
    for tag, entry in data.items():
        for sname, sres in entry["splits"].items():
            sm = sres["summary"]
            extras = []
            if "L_mean" in sm:
                extras.append(f"L={sm['L_mean']:.4f}[{sm['L_min']:.4f},{sm['L_max']:.4f}]")
            if "Ws_mean" in sm:
                extras.append("Ws=" + "/".join(f"{v:.3f}" for v in sm["Ws_mean"]))
            if "Wc_mean" in sm:
                extras.append("Wc=" + "/".join(f"{v:.3f}" for v in sm["Wc_mean"]))
            if "gamma" in sm:
                extras.append(f"gamma={sm['gamma']:.4f}")
            ex_str = (" | " + " ".join(extras)) if extras else ""
            print(
                f"  {tag:16s} | {sname:10s} | PSNR={sm['psnr']:6.3f} SSIM={sm['ssim']:.4f} "
                f"PIQ_SSIM={sm['piq_ssim']:.4f} LPIPS={sm['lpips']:.4f} dE76={sm['de76']:5.2f}{ex_str}"
            )

    print("\n=== 3-Seed Aggregations (Seeds 42, 123, 456) ===")
    avail_ms = []
    for cfg in ("B", "C", "D", "E", "F", "G"):
        tags = [f"{cfg}_15ep_s42", f"{cfg}_15ep_s123", f"{cfg}_15ep_s456"]
        if not all(t in data for t in tags):
            continue
        avail_ms.append(cfg)
        for sname in ("val35", "eval15"):
            vals = {m: [data[t]["splits"][sname]["summary"][m] for t in tags] for m in ("psnr", "ssim", "lpips", "de76")}
            print(
                f"  Config {cfg} (3s) | {sname:6s} | "
                f"PSNR={np.mean(vals['psnr']):.2f}+/-{np.std(vals['psnr'], ddof=1):.2f} | "
                f"SSIM={np.mean(vals['ssim']):.4f}+/-{np.std(vals['ssim'], ddof=1):.4f} | "
                f"LPIPS={np.mean(vals['lpips']):.4f}+/-{np.std(vals['lpips'], ddof=1):.4f} | "
                f"dE76={np.mean(vals['de76']):.2f}+/-{np.std(vals['de76'], ddof=1):.2f}"
            )

    print("\n=== 3-Seed Mean Paired Wilcoxon Tests (D vs B, C, E, F, G) ===")
    for sname in ("val35", "eval15"):
        for metric, alt in [("psnr", "two-sided"), ("ssim", "greater"), ("lpips", "less")]:
            vec = {}
            for cfg in avail_ms:
                tags = [f"{cfg}_15ep_s42", f"{cfg}_15ep_s123", f"{cfg}_15ep_s456"]
                per_seed = [
                    [r[metric] for r in data[t]["splits"][sname]["per_image"]]
                    for t in tags
                ]
                vec[cfg] = np.mean(per_seed, axis=0)
            parts = []
            for base in [c for c in avail_ms if c != "D"]:
                w, p = wilcoxon(vec["D"], vec[base], alternative=alt)
                parts.append(f"D vs {base} W={w}, p={p:.3e}")
            print(f"  {sname:6s} {metric:5s} ({alt:9s}): " + " | ".join(parts))

    if "B_130ep_clean" in data and "D_130ep_clean" in data:
        print("\n=== Clean 130-Epoch Paired Wilcoxon (D_130ep_clean vs B_130ep_clean) ===")
        for sname in ("val35", "eval15", "lolv2_real", "lolv2_syn"):
            sb = data["B_130ep_clean"]["splits"][sname]["summary"]
            sd = data["D_130ep_clean"]["splits"][sname]["summary"]
            fr_keys = [k for k in ("ms_ssim", "fsim", "vif", "gmsd") if k in sb and k in sd]
            fr_str = " | " + ", ".join(f"{k}:{sd[k]:.3f}/{sb[k]:.3f}" for k in fr_keys) if fr_keys else ""
            print(f"  [{sname}]{fr_str}")
            for metric, alt in [("psnr", "two-sided"), ("ssim", "greater"), ("lpips", "less"), ("de76", "less")]:
                vd = [r[metric] for r in data["D_130ep_clean"]["splits"][sname]["per_image"]]
                vb = [r[metric] for r in data["B_130ep_clean"]["splits"][sname]["per_image"]]
                w, p = wilcoxon(vd, vb, alternative=alt)
                print(f"    {metric:5s} ({alt:9s}): D={np.mean(vd):.4f} vs B={np.mean(vb):.4f}, W={w}, p={p:.3e}")


if __name__ == "__main__":
    main()

