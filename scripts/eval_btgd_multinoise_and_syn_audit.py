"""Post-task-5144 GPU audit script (run ONLY when GPU is free!):

1. Multi-sigma Gaussian noise robustness (sigma in {0.01, 0.02, 0.03, 0.05, 0.08}) on
   BOTH val35 + eval15 (n=50 images!) across ALL 15 L_RST gate-ablation checkpoints, with
   paired two-sided Wilcoxon signed-rank tests + Holm-Bonferroni correction (p_H).
2. Gate-entropy audit of LOL-v2 Syn s42 & s123 checkpoints (which used w_gdiv=0.005).
3. Causal branch-knockout ablation (zeroing Raw / Backbone / Illum branch) on val35 (s42).

Saves Results/btgd_multinoise_n50_wilcoxon.json.
"""
import json
import os
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips
import numpy as np
from scipy.stats import wilcoxon
import torch

from evaluate_unified import build_datasets, compute_metrics, load_model_from_spec, load_rgb_np


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, ps[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj.tolist()


def eval_per_image(m, pairs, lp, dev, sigma=0.0):
    rng = np.random.RandomState(2026)
    res = []
    with torch.no_grad():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            if sigma > 0:
                inp = np.clip(inp + rng.normal(0.0, sigma, inp.shape).astype(np.float32), 0.0, 1.0)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            pred = m(x, return_dict=True)["enhanced"].float().clamp(0, 1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            res.append(compute_metrics(pred, gt, lp, dev))
    return res


def gate_audit(ckpt, pairs, dev, use_ema=False):
    m = load_model_from_spec("L_RST", ckpt, dev, use_ema=use_ema)
    ws_list, ls_list, ent_list = [], [], []
    with torch.no_grad():
        for lp_p, _ in pairs:
            inp = load_rgb_np(lp_p)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            out = m(x, return_dict=True)
            fw = out.get("fusion_weights")
            if isinstance(fw, dict) and fw.get("spatial_weights") is not None:
                w = fw["spatial_weights"].float().clamp(1e-6, 1.0)
                ws_list.append(w.cpu().numpy())
                ent_list.append(float(-(w * torch.log(w)).sum(dim=1).mean().item()))
            if out.get("illumination_map") is not None:
                ls_list.append(out["illumination_map"].float().cpu().numpy())
    del m; torch.cuda.empty_cache()
    wa = np.concatenate([a.reshape(3, -1) for a in ws_list], axis=1)
    mu = wa.mean(axis=1)
    la = np.concatenate([a.ravel() for a in ls_list])
    return {
        "pixel_ent": round(float(np.mean(ent_list)), 4),
        "mean_branch_ent": round(float(-(np.clip(mu, 1e-6, 1.0) * np.log(np.clip(mu, 1e-6, 1.0))).sum()), 4),
        "pct_max_gt_095": round(100.0 * float((wa.max(axis=0) > 0.95).mean()), 2),
        "ws_mean": [round(float(x), 3) for x in mu],
        "ws_std": [round(float(wa[i].std()), 4) for i in range(3)],
        "L_std": round(float(la.std()), 4),
    }


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    pairs_50 = list(ds["val35"]) + list(ds["eval15"])
    syn_pairs = list(ds["lolv2_syn"])
    base = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\btgd_ablation"

    arms = {
        "IsupOnly": ["BTGD_0_IsupOnly", "BTGD_0_IsupOnly_s123", "BTGD_0_IsupOnly_s456"],
        "Unbounded": ["BTGD_1_Unbounded", "BTGD_1_Unbounded_s123", "BTGD_1_Unbounded_s456"],
        "Bounded055": ["BTGD_2_Bounded055", "BTGD_2_Bounded055_s123", "BTGD_2_Bounded055_s456"],
        "Bounded080": [
            ("BTGD_3_Bounded080_s42", "best_model.pth"),
            ("BTGD_3_Bounded080_s123", "best_model.pth"),
            ("BTGD_3_Bounded080_s456", "latest_checkpoint.pth"),
        ],
        "PerPixel055": ["BTGD_PerPixel055_s42", "BTGD_PerPixel055_s123", "BTGD_PerPixel055_s456"],
    }
    sigmas = [0.01, 0.02, 0.03, 0.05, 0.08]
    per_arm = {a: {str(s): [] for s in sigmas} for a in arms}
    per_img_psnr = {a: {str(s): [] for s in sigmas} for a in arms}
    per_img_ssim = {a: {str(s): [] for s in sigmas} for a in arms}

    for arm, items in arms.items():
        for it in items:
            folder, ck_name = it if isinstance(it, tuple) else (it, "best_model.pth")
            ck = os.path.join(base, folder, "checkpoints", ck_name)
            m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
            for s in sigmas:
                rows = eval_per_image(m, pairs_50, lp, dev, sigma=s)
                per_arm[arm][str(s)].append({k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
                per_img_psnr[arm][str(s)].append([r["psnr"] for r in rows])
                per_img_ssim[arm][str(s)].append([r["ssim"] for r in rows])
            del m; torch.cuda.empty_cache()
        print(f"Done noise sweep for {arm}", flush=True)

    summary = {}
    for arm in arms:
        summary[arm] = {}
        for s in sigmas:
            ss = str(s)
            summary[arm][ss] = {
                k: {"mean": round(float(np.mean([r[k] for r in per_arm[arm][ss]])), 4),
                    "std": round(float(np.std([r[k] for r in per_arm[arm][ss]], ddof=1)), 4)}
                for k in ("psnr", "ssim", "lpips", "de76")
            }

    tests = []
    for ref in ("Unbounded", "IsupOnly"):
        for s in sigmas:
            ss = str(s)
            a_p = np.mean(per_img_psnr["Bounded080"][ss], axis=0)
            b_p = np.mean(per_img_psnr[ref][ss], axis=0)
            stat_p = wilcoxon(a_p - b_p, alternative="two-sided")
            a_s = np.mean(per_img_ssim["Bounded080"][ss], axis=0)
            b_s = np.mean(per_img_ssim[ref][ss], axis=0)
            stat_s = wilcoxon(a_s - b_s, alternative="two-sided")
            tests.append({"test": f"B080 vs {ref} s={ss} PSNR", "diff": round(float(np.mean(a_p - b_p)), 4),
                          "wins": f"{int((a_p > b_p).sum())}/50", "p_two": float(stat_p.pvalue)})
            tests.append({"test": f"B080 vs {ref} s={ss} SSIM", "diff": round(float(np.mean(a_s - b_s)), 4),
                          "wins": f"{int((a_s > b_s).sum())}/50", "p_two": float(stat_s.pvalue)})
    adj = holm([t["p_two"] for t in tests])
    for t, pa in zip(tests, adj):
        t["p_holm"] = pa
        t["sig_005"] = bool(pa < 0.05)

    syn_aud = {}
    for tag, ck, ema in [
        ("s42_ema", "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth", True),
        ("s123_ema", "experiments/kaggle_outputs_lrst_syn384_s123/outputs/checkpoints/best_ema_model.pth", True),
    ]:
        if os.path.isfile(ck):
            syn_aud[tag] = gate_audit(ck, syn_pairs, dev, use_ema=ema)
            print(f"Syn audit {tag}: {syn_aud[tag]}", flush=True)

    out_p = "Results/btgd_multinoise_n50_wilcoxon.json"
    # 3. Causal branch-knockout ablation on val35 (s42: IsupOnly vs Unbounded vs Bounded080)
    knockout = {}
    val35 = list(ds["val35"])
    for tag, ck in [
        ("IsupOnly_s42", os.path.join(base, "BTGD_0_IsupOnly", "checkpoints", "best_model.pth")),
        ("Unbounded_s42", os.path.join(base, "BTGD_1_Unbounded", "checkpoints", "best_model.pth")),
        ("Bounded080_s42", os.path.join(base, "BTGD_3_Bounded080_s42", "checkpoints", "best_model.pth")),
    ]:
        m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
        base_psnr = float(np.mean([r["psnr"] for r in eval_per_image(m, val35, lp, dev, sigma=0.0)]))
        drops = {}
        orig_fwd = m.fusion.forward
        for bi, bname in enumerate(("raw", "backbone", "illum")):
            def _make_hook(drop_idx, f0):
                def _hook(inp, f_m, f_i, return_weights=False, illumination_map=None, snr_map=None):
                    if drop_idx == 0:
                        inp = torch.zeros_like(inp)
                    elif drop_idx == 1:
                        f_m = torch.zeros_like(f_m)
                    else:
                        f_i = torch.zeros_like(f_i)
                    return f0(inp, f_m, f_i, return_weights=return_weights, illumination_map=illumination_map, snr_map=snr_map)
                return _hook
            m.fusion.forward = _make_hook(bi, orig_fwd)
            p_drop = float(np.mean([r["psnr"] for r in eval_per_image(m, val35, lp, dev, sigma=0.0)]))
            drops[bname] = round(p_drop - base_psnr, 4)
        m.fusion.forward = orig_fwd
        del m; torch.cuda.empty_cache()
        knockout[tag] = {"base_psnr": round(base_psnr, 4), "delta_psnr": drops}
        print(f"Knockout {tag}: {knockout[tag]}", flush=True)

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({
            "n_images": 50,
            "sigmas": sigmas,
            "summary": summary,
            "wilcoxon_holm": tests,
            "lolv2_syn_gate_audit": syn_aud,
            "branch_knockout_val35_s42": knockout,
        }, f, indent=2)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

