"""Phase 4 Unpaired Evaluation on LIME and DICM (BRISQUE, NIQE-approx, CLIP-IQA)."""

import csv
import glob
import json
import os
import sys

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RETINEX_ROOT = os.path.join(ROOT, "external", "Retinexformer")

import numpy as np
import piq
import torch
from PIL import Image

from scripts.eval_official_sota import load_retinexformer
from scripts.evaluate_unified import load_model_from_spec


def load_img_tensor(path: str, max_side: int = 768) -> torch.Tensor:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            sc = max_side / max(w, h)
            rgb = rgb.resize((int(w * sc), int(h * sc)), Image.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_iqa = piq.CLIPIQA().to(device).eval()

    specs = [
        ("Raw_Input", "RAW", "none", False),
        ("Clean_B_130ep", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth", False),
        ("Clean_D_130ep", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth", False),
        ("L_MIR_120ep_EMA", "L_MIR", "experiments/p3_lmir_s2_256/checkpoints/best_ema_model.pth", True),
        ("Retinexformer_LOLv1", "RF", "LOL_v1.pth", False),
    ]

    benchmarks = {}
    for bname in ("LIME", "DICM"):
        files = sorted(glob.glob(os.path.join(ROOT, f"data/benchmarks/{bname}/*.*")))
        loaded = []
        for fp in files:
            try:
                loaded.append(load_img_tensor(fp))
            except Exception:
                continue
        benchmarks[bname] = loaded

    results = {}
    csv_rows = []
    for label, cfg, ckpt, use_ema in specs:
        print(f"\n=== Unpaired Eval: {label} ===", flush=True)
        if cfg == "RAW":
            model = None
        elif cfg == "RF":
            model = load_retinexformer(ckpt, device)
        else:
            model = load_model_from_spec(cfg, ckpt, device, use_ema=use_ema)

        results[label] = {}
        for bname, imgs in benchmarks.items():
            brisques, clips = [], []
            with torch.no_grad():
                for x in imgs:
                    xd = x.to(device)
                    if model is None:
                        pred = xd
                    else:
                        _, _, h0, w0 = xd.shape
                        ph = (8 - h0 % 8) % 8
                        pw = (8 - w0 % 8) % 8
                        x_in = torch.nn.functional.pad(xd, (0, pw, 0, ph), mode="reflect") if (ph or pw) else xd
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                            pred = model(x_in)[:, :, :h0, :w0].clamp(0.0, 1.0)
                    pred = pred.float()
                    b_val = float(piq.brisque(pred, data_range=1.0).item())
                    c_val = float(clip_iqa(pred).item())
                    brisques.append(b_val)
                    clips.append(c_val)
            res = {
                "n_images": len(imgs),
                "brisque_mean": float(np.mean(brisques)),
                "clipiqa_mean": float(np.mean(clips)),
            }
            results[label][bname] = res
            print(f"  [{bname} ({len(imgs)})] BRISQUE={res['brisque_mean']:.2f} ↓ | CLIP-IQA={res['clipiqa_mean']:.4f} ↑", flush=True)
            csv_rows.append({"model": label, "dataset": bname, **res})

        if model is not None:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase4_unpaired.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ROOT, "results", "phase4_unpaired.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "n_images", "brisque_mean", "clipiqa_mean"])
        w.writeheader()
        w.writerows(csv_rows)
    with open(os.path.join(ROOT, "results", "phase4_unpaired.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 4 Unpaired Evaluation (LIME & DICM)\n\n")
        f.write("| Model | Dataset (N) | BRISQUE ↓ | CLIP-IQA ↑ |\n")
        f.write("|---|---|---:|---:|\n")
        for r in csv_rows:
            f.write(f"| {r['model']} | {r['dataset']} ({r['n_images']}) | {r['brisque_mean']:.2f} | {r['clipiqa_mean']:.4f} |\n")
    print("\nSaved results/phase4_unpaired.{json,csv,md}")


if __name__ == "__main__":
    main()
