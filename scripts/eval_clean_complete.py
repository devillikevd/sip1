"""Evaluate clean val35-selected 130-epoch B & D across stages, 4x TTA, eval15 per-image, and LIME/DICM cleanly (low VRAM)."""
import glob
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

from dataset import _list_image_files
from models.hybrid_mirnet import build_ablation_model


def load_rgb_np(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def tta_forward(model, x: torch.Tensor) -> torch.Tensor:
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
        out = model(xt).clamp(0.0, 1.0)
        if k == 1:
            out = torch.flip(out, dims=[3])
        elif k == 2:
            out = torch.flip(out, dims=[2])
        elif k == 3:
            out = torch.flip(out, dims=[2, 3])
        preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)


def load_model(cfg: str, ckpt_rel: str, device: torch.device):
    m = build_ablation_model(cfg).to(device).eval()
    ck = torch.load(os.path.join(ROOT, ckpt_rel), map_location=device, weights_only=False)
    state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    m.load_state_dict(state)
    return m


def eval_split_basic(model, low_dir: str, high_dir: str, device: torch.device, lpips_fn, use_tta: bool = False) -> dict:
    lows = _list_image_files(low_dir)
    highs = _list_image_files(high_dir)
    rows = []
    with torch.no_grad():
        for lp, hp in zip(lows, highs):
            low_np = load_rgb_np(lp)
            gt_np = load_rgb_np(hp)
            x = torch.from_numpy(low_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            y = torch.from_numpy(gt_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            pred_t = tta_forward(model, x) if use_tta else model(x).clamp(0.0, 1.0)
            pred_np = pred_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
            rows.append({
                "image": os.path.basename(lp),
                "psnr": float(compare_psnr(gt_np, pred_np, data_range=1.0)),
                "ssim": float(compare_ssim(gt_np, pred_np, data_range=1.0, channel_axis=2)),
                "lpips": float(lpips_fn(pred_t * 2.0 - 1.0, y * 2.0 - 1.0).item()),
                "de76": float(np.sqrt(np.sum((rgb2lab(pred_np) - rgb2lab(gt_np)) ** 2, axis=-1)).mean()),
            })
    keys = [k for k in rows[0] if k != "image"]
    return {"summary": {k: float(np.mean([r[k] for r in rows])) for k in keys}, "per_image": rows}


def eval_raw_eval15(device: torch.device, lpips_fn) -> dict:
    lows = _list_image_files(os.path.join(ROOT, "data/LOL/eval15/low"))
    highs = _list_image_files(os.path.join(ROOT, "data/LOL/eval15/high"))
    rows = []
    with torch.no_grad():
        for lp, hp in zip(lows, highs):
            low_np = load_rgb_np(lp)
            gt_np = load_rgb_np(hp)
            x = torch.from_numpy(low_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            y = torch.from_numpy(gt_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
            rows.append({
                "image": os.path.basename(lp),
                "psnr": float(compare_psnr(gt_np, low_np, data_range=1.0)),
                "ssim": float(compare_ssim(gt_np, low_np, data_range=1.0, channel_axis=2)),
                "lpips": float(lpips_fn(x * 2.0 - 1.0, y * 2.0 - 1.0).item()),
                "de76": float(np.sqrt(np.sum((rgb2lab(low_np) - rgb2lab(gt_np)) ** 2, axis=-1)).mean()),
            })
    keys = [k for k in rows[0] if k != "image"]
    return {"summary": {k: float(np.mean([r[k] for r in rows])) for k in keys}, "per_image": rows}


def eval_unpaired_sequential(model_specs: list[tuple[str, str, str]], device: torch.device) -> dict:
    """Load ONE model at a time to cache CPU tensors, then score BRISQUE + CLIPIQA without VRAM pressure."""
    benchmarks = {}
    for bname in ("LIME", "DICM"):
        inputs = []
        for fp in sorted(glob.glob(os.path.join(ROOT, f"data/benchmarks/{bname}/*.*"))):
            try:
                rgb = load_rgb_np(fp)
            except Exception:
                continue
            x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
            _, _, h, w = x.shape
            if max(h, w) > 960:
                sc = 960.0 / max(h, w)
                x = torch.nn.functional.interpolate(x, size=(int(h * sc), int(w * sc)), mode="bilinear", align_corners=False)
            inputs.append(x)
        benchmarks[bname] = inputs

    preds_cpu: dict[str, dict[str, list[torch.Tensor]]] = {
        b: {"Raw": list(imgs)} for b, imgs in benchmarks.items()
    }
    for name, cfg, ck_rel in model_specs:
        print(f"  Unpaired forward: {name}...")
        m = load_model(cfg, ck_rel, device)
        for bname, imgs in benchmarks.items():
            lst = []
            with torch.no_grad():
                for x in imgs:
                    lst.append(m(x.to(device)).clamp(0.0, 1.0).cpu())
            preds_cpu[bname][name] = lst
        del m
        torch.cuda.empty_cache()

    print("  Scoring BRISQUE & CLIPIQA...")
    clipiqa = piq.CLIPIQA().to(device).eval()
    out = {}
    for bname, model_preds in preds_cpu.items():
        summary = {}
        for mname, tensors in model_preds.items():
            br, ci = [], []
            with torch.no_grad():
                for t in tensors:
                    td = t.to(device)
                    br.append(float(piq.brisque(td, data_range=1.0).item()))
                    ci.append(float(clipiqa(td).item()))
            summary[mname] = {
                "brisque_mean": float(np.mean(br)),
                "brisque_std": float(np.std(br, ddof=1)),
                "clipiqa_mean": float(np.mean(ci)),
                "clipiqa_std": float(np.std(ci, ddof=1)),
            }
        out[bname] = {"n": len(benchmarks[bname]), "summary": summary}
    del clipiqa
    torch.cuda.empty_cache()
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    val_low = os.path.join(ROOT, "data/LOL_split/val/low")
    val_high = os.path.join(ROOT, "data/LOL_split/val/high")
    eval_low = os.path.join(ROOT, "data/LOL/eval15/low")
    eval_high = os.path.join(ROOT, "data/LOL/eval15/high")

    with open(os.path.join(ROOT, "experiments/eval_results/comprehensive_eval.json"), "r", encoding="utf-8") as f:
        comp = json.load(f)

    out: dict = {
        "stages": {
            "B_stg3": {s: comp["B_130ep_clean"]["splits"][s]["summary"] for s in ("val35", "eval15")},
            "D_stg3": {s: comp["D_130ep_clean"]["splits"][s]["summary"] for s in ("val35", "eval15")},
        },
        "raw_eval15": eval_raw_eval15(device, lpips_fn),
    }

    for tag, cfg, rel in [
        ("B_stg1", "B", "experiments/clean_B_130ep_stage1/checkpoints/best_model.pth"),
        ("B_stg2", "B", "experiments/clean_B_130ep_stage2/checkpoints/best_model.pth"),
        ("D_stg1", "D", "experiments/clean_D_130ep_stage1/checkpoints/best_model.pth"),
        ("D_stg2", "D", "experiments/clean_D_130ep_stage2/checkpoints/best_model.pth"),
    ]:
        print(f"Evaluating stage {tag}...")
        m = load_model(cfg, rel, device)
        out["stages"][tag] = {
            "val35": eval_split_basic(m, val_low, val_high, device, lpips_fn, False)["summary"],
            "eval15": eval_split_basic(m, eval_low, eval_high, device, lpips_fn, False)["summary"],
        }
        del m
        torch.cuda.empty_cache()

    print("Evaluating Clean B & Clean D + 4x TTA...")
    for key, cfg, rel in [
        ("B_clean_tta_eval15", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth"),
        ("D_clean_tta_eval15", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth"),
    ]:
        m = load_model(cfg, rel, device)
        out[key] = eval_split_basic(m, eval_low, eval_high, device, lpips_fn, True)["summary"]
        del m
        torch.cuda.empty_cache()

    del lpips_fn
    torch.cuda.empty_cache()

    out["unpaired"] = eval_unpaired_sequential([
        ("A", "A", "experiments/config_A/checkpoints/best_model.pth"),
        ("B_clean", "B", "experiments/clean_B_130ep/checkpoints/best_model.pth"),
        ("D_clean", "D", "experiments/clean_D_130ep/checkpoints/best_model.pth"),
        ("D_legacy", "D", "experiments/config_D/checkpoints/best_model.pth"),
    ], device)

    b_rows = comp["B_130ep_clean"]["splits"]["eval15"]["per_image"]
    d_rows = comp["D_130ep_clean"]["splits"]["eval15"]["per_image"]
    w_res = {}
    for metric, alt in [("psnr", "two-sided"), ("ssim", "greater"), ("ms_ssim", "greater"),
                        ("fsim", "greater"), ("vif", "greater"), ("gmsd", "less"),
                        ("lpips", "less"), ("de76", "less")]:
        vb = [r[metric] for r in b_rows]
        vd = [r[metric] for r in d_rows]
        w, p = wilcoxon(vd, vb, alternative=alt)
        w_res[metric] = {"D_mean": float(np.mean(vd)), "B_mean": float(np.mean(vb)), "W": float(w), "p": float(p)}
    out["eval15_clean_wilcoxon"] = w_res

    save_p = os.path.join(ROOT, "experiments/eval_results/clean_paper_stats.json")
    with open(save_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {save_p}")
    for tag, sd in sorted(out["stages"].items()):
        print(f"  {tag:8s} | val35={sd['val35']['psnr']:.2f}/{sd['val35']['ssim']:.3f}/{sd['val35']['lpips']:.3f} | eval15={sd['eval15']['psnr']:.2f}/{sd['eval15']['ssim']:.3f}/{sd['eval15']['lpips']:.3f}")
    print("  D_clean+TTA eval15:", {k: round(v, 4) for k, v in out["D_clean_tta_eval15"].items()})
    for bname, bd in out["unpaired"].items():
        print(f"  {bname} (n={bd['n']}):", {k: (round(v['brisque_mean'], 2), round(v['clipiqa_mean'], 3)) for k, v in bd["summary"].items()})


if __name__ == "__main__":
    main()
