"""Compute LPIPS (LOL eval15) and BRISQUE (LIME, DICM) for Raw, Config A, and Config D."""
import os
import sys

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import glob
import numpy as np
import torch
import lpips
import piq
from PIL import Image
from torchvision.transforms.functional import to_tensor

from models.hybrid_mirnet import build_ablation_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_img(path: str) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    return to_tensor(im).unsqueeze(0).to(device)


def tta_forward(model, x):
    preds = []
    for k in range(4):
        if k == 0:
            xt = x
        elif k == 1:
            xt = torch.flip(x, dims=[3])
        elif k == 2:
            xt = torch.flip(x, dims=[2])
        else:
            xt = torch.flip(x, dims=[2, 3])
        out = model(xt).clamp(0, 1)
        if k == 1:
            out = torch.flip(out, dims=[3])
        elif k == 2:
            out = torch.flip(out, dims=[2])
        elif k == 3:
            out = torch.flip(out, dims=[2, 3])
        preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)


def main():
    lpips_alex = lpips.LPIPS(net="alex").to(device).eval()

    model_a = build_ablation_model("A").to(device).eval()
    ckpt_a = torch.load(os.path.join(ROOT, "experiments/config_A/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_a.load_state_dict(ckpt_a["model_state_dict"])

    model_d = build_ablation_model("D").to(device).eval()
    ckpt_d = torch.load(os.path.join(ROOT, "experiments/config_D/checkpoints/best_model.pth"), map_location=device, weights_only=False)
    model_d.load_state_dict(ckpt_d["model_state_dict"])

    # 1. LOL eval15 LPIPS
    low_files = sorted(glob.glob(os.path.join(ROOT, "data/LOL/eval15/low/*.png")))
    res = {"raw": [], "A": [], "D_single": [], "D_tta": []}
    with torch.no_grad():
        for lp in low_files:
            name = os.path.basename(lp)
            gp = os.path.join(ROOT, "data/LOL/eval15/high", name)
            x = load_img(lp)
            y = load_img(gp)
            y_n = y * 2.0 - 1.0

            res["raw"].append(lpips_alex(x * 2 - 1, y_n).item())
            oa = model_a(x).clamp(0, 1)
            res["A"].append(lpips_alex(oa * 2 - 1, y_n).item())
            od = model_d(x).clamp(0, 1)
            res["D_single"].append(lpips_alex(od * 2 - 1, y_n).item())
            od_tta = tta_forward(model_d, x)
            res["D_tta"].append(lpips_alex(od_tta * 2 - 1, y_n).item())

    print("=== LOL eval15 LPIPS (AlexNet, lower is better) ===")
    for k, vals in res.items():
        print(f"  {k}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    # 2. No-reference BRISQUE on LIME & DICM
    for bname in ["LIME", "DICM"]:
        bfiles = sorted(glob.glob(os.path.join(ROOT, f"data/benchmarks/{bname}/*.*")))
        b_res = {"raw": [], "A": [], "D": []}
        valid_count = 0
        with torch.no_grad():
            for fp in bfiles:
                try:
                    x = load_img(fp)
                except Exception:
                    continue
                valid_count += 1
                # Resize huge images (>1200px) to max 960px on long side to fit 6GB VRAM cleanly
                _, _, h, w = x.shape
                if max(h, w) > 960:
                    scale = 960.0 / max(h, w)
                    x = torch.nn.functional.interpolate(x, size=(int(h * scale), int(w * scale)), mode="bilinear", align_corners=False)
                b_res["raw"].append(piq.brisque(x, data_range=1.0).item())
                oa = model_a(x).clamp(0, 1)
                b_res["A"].append(piq.brisque(oa, data_range=1.0).item())
                od = model_d(x).clamp(0, 1)
                b_res["D"].append(piq.brisque(od, data_range=1.0).item())
        print(f"=== {bname} ({valid_count} imgs) BRISQUE (lower is better) ===")
        for k, vals in b_res.items():
            print(f"  {k}: {np.mean(vals):.2f} +/- {np.std(vals):.2f}")


if __name__ == "__main__":
    main()
