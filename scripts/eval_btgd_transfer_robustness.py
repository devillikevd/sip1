"""Item #7: Test whether bounded gate diversity (L_btgd / L_btgd_px) delivers REAL
cross-dataset transfer or corruption-robustness gains over IsupOnly and Unbounded L_gdiv.

Evaluates ALL 15 saved 30ep L_RST checkpoints (5 arms x 3 seeds: 42, 123, 456) on:
  1. strict-14 (LOL-v2 Real zero-overlap transfer)
  2. LOL-v2 Syn (100 zero-overlap synthetic transfer)
  3. Noise robustness: eval15 + deterministic Gaussian sigma=0.05 (fixed seed 2026)
  4. Darkness robustness: eval15 input scaled by 0.5x
"""
import json, os, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, numpy as np, torch, torch.nn.functional as F
from evaluate_unified import build_datasets, compute_metrics, load_model_from_spec, load_rgb_np


def eval_transformed(model, pairs, lp, dev, mode="clean"):
    rows = []
    rng = np.random.default_rng(2026)
    with torch.inference_mode():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            if mode == "gauss005":
                inp = np.clip(inp + rng.normal(0.0, 0.05, inp.shape).astype(np.float32), 0.0, 1.0)
            elif mode == "dark05":
                inp = np.clip(inp * 0.5, 0.0, 1.0)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            _, _, h0, w0 = x.shape
            ph = (8 - h0 % 8) % 8
            pw = (8 - w0 % 8) % 8
            xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                pred_t = model(xp)[:, :, :h0, :w0].float().clamp(0.0, 1.0)
            p = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            rows.append(compute_metrics(p, gt, lp, dev))
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("psnr", "ssim", "lpips", "de76")}


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    e15, s14, syn = ds["eval15"], ds["lolv2_real_strict_dedup"], ds["lolv2_syn"]
    base = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\btgd_ablation"

    arms = {
        "IsupOnly": ["BTGD_0_IsupOnly", "BTGD_0_IsupOnly_s123", "BTGD_0_IsupOnly_s456"],
        "Unbounded": ["BTGD_1_Unbounded", "BTGD_1_Unbounded_s123", "BTGD_1_Unbounded_s456"],
        "Bounded055": ["BTGD_2_Bounded055", "BTGD_2_Bounded055_s123", "BTGD_2_Bounded055_s456"],
        "Bounded080_ep30s456": [
            ("BTGD_3_Bounded080_s42", "best_model.pth"),
            ("BTGD_3_Bounded080_s123", "best_model.pth"),
            ("BTGD_3_Bounded080_s456", "latest_checkpoint.pth"),
        ],
        "PerPixel055": ["BTGD_PerPixel055_s42", "BTGD_PerPixel055_s123", "BTGD_PerPixel055_s456"],
    }

    out = {"per_seed": {}, "summary_3seed": {}}
    for arm, entries in arms.items():
        arm_res = []
        for ent in entries:
            dname, ckname = ent if isinstance(ent, tuple) else (ent, "best_model.pth")
            ck = os.path.join(base, dname, "checkpoints", ckname)
            m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
            r = {
                "strict14": eval_transformed(m, s14, lp, dev, "clean"),
                "lolv2_syn": eval_transformed(m, syn, lp, dev, "clean"),
                "eval15_gauss005": eval_transformed(m, e15, lp, dev, "gauss005"),
                "eval15_dark05": eval_transformed(m, e15, lp, dev, "dark05"),
            }
            out["per_seed"][f"{arm}:{dname}"] = r
            arm_res.append(r)
            del m; torch.cuda.empty_cache()

        agg = {}
        for split in ("strict14", "lolv2_syn", "eval15_gauss005", "eval15_dark05"):
            agg[split] = {
                k: {
                    "mean": round(float(np.mean([x[split][k] for x in arm_res])), 4),
                    "std": round(float(np.std([x[split][k] for x in arm_res], ddof=1)), 4),
                }
                for k in ("psnr", "ssim", "lpips", "de76")
            }
        out["summary_3seed"][arm] = agg
        print(
            f"[{arm:20s}] s14={agg['strict14']['psnr']['mean']:.2f}/{agg['strict14']['ssim']['mean']:.4f}/{agg['strict14']['lpips']['mean']:.4f} "
            f"| syn={agg['lolv2_syn']['psnr']['mean']:.2f}/{agg['lolv2_syn']['ssim']['mean']:.4f} "
            f"| g05={agg['eval15_gauss005']['psnr']['mean']:.2f}/{agg['eval15_gauss005']['ssim']['mean']:.4f}/{agg['eval15_gauss005']['lpips']['mean']:.4f} "
            f"| d05={agg['eval15_dark05']['psnr']['mean']:.2f}/{agg['eval15_dark05']['ssim']['mean']:.4f}",
            flush=True,
        )

    with open("Results/btgd_transfer_robustness_3seed.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved Results/btgd_transfer_robustness_3seed.json", flush=True)


if __name__ == "__main__":
    main()

