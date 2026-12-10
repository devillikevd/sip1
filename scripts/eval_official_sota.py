"""Evaluate official Retinexformer (HuggingFace weights) under our exact unified protocol."""

import csv
import json
import os
import sys

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RETINEX_ROOT = os.path.join(ROOT, "external", "Retinexformer")
if RETINEX_ROOT not in sys.path:
    sys.path.insert(0, RETINEX_ROOT)

import importlib.util
import lpips
import torch
from huggingface_hub import hf_hub_download

_rf_spec = importlib.util.spec_from_file_location(
    "Retinexformer_arch",
    os.path.join(RETINEX_ROOT, "basicsr", "models", "archs", "Retinexformer_arch.py"),
)
_rf_mod = importlib.util.module_from_spec(_rf_spec)
_rf_spec.loader.exec_module(_rf_mod)
RetinexFormer = _rf_mod.RetinexFormer
from scripts.evaluate_unified import build_datasets, evaluate_pairs


def load_retinexformer(hf_filename: str, device: torch.device) -> torch.nn.Module:
    ckpt_path = hf_hub_download(
        repo_id="CaiYuanhao/Retinexformer",
        filename=hf_filename,
        local_dir=os.path.join(ROOT, "pretrained_models", "retinexformer"),
    )
    model = RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2]).to(device).eval()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
    model.load_state_dict(sd, strict=True)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    datasets = build_datasets(exclude_our485_md5=True)

    specs = [
        ("Retinexformer_LOLv1_Official", "LOL_v1.pth", ["eval15", "lolv2_real_gt_dedup", "lolv2_real_strict_dedup"]),
        ("Retinexformer_LOLv2Real_Official", "LOL_v2_real.pth", ["lolv2_real_gt_dedup", "lolv2_real_strict_dedup"]),
        ("Retinexformer_LOLv2Syn_Official", "LOL_v2_synthetic.pth", ["lolv2_syn"]),
    ]

    results = {}
    csv_rows = []
    for label, fn, splits in specs:
        print(f"\n=== Evaluating {label} ({fn}) ===", flush=True)
        model = load_retinexformer(fn, device)
        results[label] = {}
        for sname in splits:
            res = evaluate_pairs(model, datasets[sname], device, lpips_fn, use_tta=False)
            results[label][sname] = res
            for proto in ("standard", "gt_mean"):
                m = res[proto]
                print(
                    f"  [{sname} ({res['n_images']}) | {proto:8s}] "
                    f"PSNR={m['psnr']:.2f}  SSIM={m['ssim']:.4f}  LPIPS={m['lpips']:.4f}  "
                    f"dE76={m['de76']:.2f}  bErr={m['bright_err']:+.4f}",
                    flush=True,
                )
                csv_rows.append({
                    "model": label,
                    "split": sname,
                    "n_images": res["n_images"],
                    "protocol": proto,
                    "psnr": round(m["psnr"], 4),
                    "ssim": round(m["ssim"], 4),
                    "lpips": round(m["lpips"], 4),
                    "de76": round(m["de76"], 4),
                    "bright_err": round(m["bright_err"], 5),
                })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase4_official_retinexformer.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ROOT, "results", "phase4_official_retinexformer.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "split", "n_images", "protocol", "psnr", "ssim", "lpips", "de76", "bright_err"])
        w.writeheader()
        w.writerows(csv_rows)
    with open(os.path.join(ROOT, "results", "phase4_official_retinexformer.md"), "w", encoding="utf-8") as f:
        f.write("# Official Retinexformer Evaluation (Same Splits & Unified Metrics)\n\n")
        f.write("| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔE76 ↓ | BrightErr |\n")
        f.write("|---|---|---|---:|---:|---:|---:|---:|\n")
        for r in csv_rows:
            f.write(
                f"| {r['model']} | {r['split']} ({r['n_images']}) | {r['protocol']} | "
                f"{r['psnr']:.2f} | {r['ssim']:.4f} | {r['lpips']:.4f} | {r['de76']:.2f} | {r['bright_err']:+.4f} |\n"
            )
    print("\nSaved results/phase4_official_retinexformer.{json,csv,md}")


if __name__ == "__main__":
    main()
