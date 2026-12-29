"""Uniform Final-Epoch (Epoch 30) & Selection-Free eval15-Only Noise Audit.

Directly resolves peer-review items #5 and #6:
1. Evaluates ALL 15 L_RST gate-ablation checkpoints at the EXACT same final epoch
   (latest_checkpoint.pth, ep=29 / Epoch 30) on val35, eval15, gate metrics, AND
   multi-sigma Gaussian noise sigma in {0.01, 0.02, 0.03, 0.05, 0.08} for BOTH:
     - eval15-only (n=15, completely untouched by val35 checkpoint selection)
     - pooled val35 + eval15 (n=50)
   Runs 20-test joint Holm-Bonferroni Wilcoxon signed-rank tests (Mean 0.80 vs
   Unbounded and vs IsupOnly) separately on eval15 (n=15) and n=50.
2. Evaluates all 3 HybridMIRNet 32.56M checkpoints (best & ep20 check) on eval15-only
   (n=15) across sigma in {0.0, 0.01, 0.03, 0.05} with 24-test Holm-Bonferroni.

Fast design: computes full PSNR/SSIM/LPIPS/dE76 on clean val35, clean eval15, and
sigma=0.05; computes PSNR/SSIM at sigma in {0.01, 0.02, 0.03, 0.08}.
Saves Results/uniform_ep30_and_eval15_noise.json.
"""
import json
import os
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips
import numpy as np
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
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


def eval_fast(m, pairs, lp, dev, sigma=0.0, full=False, collect_gates=False):
    rng = np.random.RandomState(2026)
    rows = []
    ws_list, ls_list, ent_list = [], [], []
    with torch.no_grad():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            if sigma > 0:
                inp = np.clip(inp + rng.normal(0.0, sigma, inp.shape).astype(np.float32), 0.0, 1.0)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            out = m(x, return_dict=True)
            pred = out["enhanced"].float().clamp(0, 1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            if full:
                rows.append(compute_metrics(pred, gt, lp, dev))
            else:
                p = float(peak_signal_noise_ratio(gt, pred, data_range=1.0))
                s = float(structural_similarity(gt, pred, channel_axis=2, data_range=1.0))
                rows.append({"psnr": p, "ssim": s})
            if collect_gates:
                w = out["fusion_weights"]["spatial_weights"].float().clamp(1e-6, 1.0)
                ws_list.append(w.cpu().numpy())
                ent_list.append(float(-(w * torch.log(w)).sum(dim=1).mean().item()))
                if out.get("illumination_map") is not None:
                    ls_list.append(out["illumination_map"].float().cpu().numpy())
    if not collect_gates:
        return rows, None
    wa = np.concatenate([a.reshape(3, -1) for a in ws_list], axis=1)
    mu = wa.mean(axis=1)
    la = np.concatenate([a.ravel() for a in ls_list])
    g = {
        "pixel_ent": round(float(np.mean(ent_list)), 4),
        "mean_branch_ent": round(float(-(np.clip(mu, 1e-6, 1.0) * np.log(np.clip(mu, 1e-6, 1.0))).sum()), 4),
        "pct_max_gt_095": round(100.0 * float((wa.max(axis=0) > 0.95).mean()), 2),
        "ws_mean": [round(float(x), 3) for x in mu],
        "ws_std": [round(float(wa[i].std()), 4) for i in range(3)],
        "L_std": round(float(la.std()), 4),
    }
    return rows, g


def run_wilcoxon_20(img_psnr, img_ssim, sigmas, n_lbl):
    tests = []
    for ref in ("Unbounded", "IsupOnly"):
        for s in sigmas:
            ss = str(s)
            ap = np.mean(img_psnr["Bounded080"][ss], axis=0)
            bp = np.mean(img_psnr[ref][ss], axis=0)
            as_ = np.mean(img_ssim["Bounded080"][ss], axis=0)
            bs = np.mean(img_ssim[ref][ss], axis=0)
            for mk, x, y in (("PSNR", ap, bp), ("SSIM", as_, bs)):
                pv = float(wilcoxon(x - y, alternative="two-sided").pvalue)
                wins = int((x > y).sum())
                tests.append({
                    "test": f"B080 vs {ref} s={ss} {mk}",
                    "diff": round(float(np.mean(x - y)), 4),
                    "wins": f"{wins}/{n_lbl}",
                    "p_two": pv,
                })
    adj = holm([t["p_two"] for t in tests])
    for t, pa in zip(tests, adj):
        t["p_holm"] = pa
        t["sig_005"] = bool(pa < 0.05)
    return tests


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    val35 = list(ds["val35"])
    eval15 = list(ds["eval15"])
    scratch = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch"

    arms = {
        "IsupOnly": [("BTGD_0_IsupOnly", 42), ("BTGD_0_IsupOnly_s123", 123), ("BTGD_0_IsupOnly_s456", 456)],
        "Unbounded": [("BTGD_1_Unbounded", 42), ("BTGD_1_Unbounded_s123", 123), ("BTGD_1_Unbounded_s456", 456)],
        "Bounded055": [("BTGD_2_Bounded055", 42), ("BTGD_2_Bounded055_s123", 123), ("BTGD_2_Bounded055_s456", 456)],
        "Bounded080": [("BTGD_3_Bounded080_s42", 42), ("BTGD_3_Bounded080_s123", 123), ("BTGD_3_Bounded080_s456", 456)],
        "PerPixel055": [("BTGD_PerPixel055_s42", 42), ("BTGD_PerPixel055_s123", 123), ("BTGD_PerPixel055_s456", 456)],
    }
    sigmas = [0.01, 0.02, 0.03, 0.05, 0.08]
    out_p = os.path.join(ROOT, "Results", "uniform_ep30_and_eval15_noise.json")

    lrst_clean = {a: {"per_seed": []} for a in arms}
    e15_p = {a: {str(s): [] for s in sigmas} for a in arms}
    e15_s = {a: {str(s): [] for s in sigmas} for a in arms}
    n50_p = {a: {str(s): [] for s in sigmas} for a in arms}
    n50_s = {a: {str(s): [] for s in sigmas} for a in arms}
    n15_s05_full = {a: [] for a in arms}
    n50_s05_full = {a: [] for a in arms}

    for arm, items in arms.items():
        for folder, seed in items:
            ck = os.path.join(scratch, "btgd_ablation", folder, "checkpoints", "latest_checkpoint.pth")
            m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
            rv, gv = eval_fast(m, val35, lp, dev, sigma=0.0, full=True, collect_gates=True)
            re_, ge = eval_fast(m, eval15, lp, dev, sigma=0.0, full=True, collect_gates=True)
            rec = {
                "seed": seed,
                "folder": folder,
                "val35": {**{k: round(float(np.mean([r[k] for r in rv])), 4) for k in ("psnr", "ssim", "lpips", "de76")}, **gv},
                "eval15": {**{k: round(float(np.mean([r[k] for r in re_])), 4) for k in ("psnr", "ssim", "lpips", "de76")}, **ge},
            }
            lrst_clean[arm]["per_seed"].append(rec)
            for s in sigmas:
                ss = str(s)
                is_full = (s == 0.05)
                rows_e, _ = eval_fast(m, eval15, lp, dev, sigma=s, full=is_full)
                rows_v, _ = eval_fast(m, val35, lp, dev, sigma=s, full=is_full)
                e15_p[arm][ss].append([r["psnr"] for r in rows_e])
                e15_s[arm][ss].append([r["ssim"] for r in rows_e])
                n50_p[arm][ss].append([r["psnr"] for r in rows_v] + [r["psnr"] for r in rows_e])
                n50_s[arm][ss].append([r["ssim"] for r in rows_v] + [r["ssim"] for r in rows_e])
                if is_full:
                    n15_s05_full[arm].append({k: round(float(np.mean([r[k] for r in rows_e])), 4) for k in ("psnr", "ssim", "lpips", "de76")})
                    n50_s05_full[arm].append({k: round(float(np.mean([r[k] for r in (rows_v + rows_e)])), 4) for k in ("psnr", "ssim", "lpips", "de76")})
            del m; torch.cuda.empty_cache()
            print(f"[EP30] {arm} s{seed}: v35={rec['val35']['psnr']:.2f}/{rec['val35']['ssim']:.4f} H={rec['val35']['pixel_ent']:.3f} sat={rec['val35']['pct_max_gt_095']}% | e15={rec['eval15']['psnr']:.2f}/{rec['eval15']['ssim']:.4f} | e15_s05={n15_s05_full[arm][-1]['psnr']:.2f}", flush=True)

        # Arm summary across 3 seeds
        ps = lrst_clean[arm]["per_seed"]
        for sp in ("val35", "eval15"):
            lrst_clean[arm][sp + "_mean"] = {
                k: round(float(np.mean([r[sp][k] for r in ps])), 4)
                for k in ("psnr", "ssim", "lpips", "de76", "pixel_ent", "mean_branch_ent", "pct_max_gt_095", "L_std")
            }
            lrst_clean[arm][sp + "_mean"]["ws_std_mean"] = round(float(np.mean([np.mean(r[sp]["ws_std"]) for r in ps])), 4)

    def summarize_noise(pd, sd, full05):
        sm = {}
        for arm in arms:
            sm[arm] = {}
            for s in sigmas:
                ss = str(s)
                p_means = [float(np.mean(x)) for x in pd[arm][ss]]
                s_means = [float(np.mean(x)) for x in sd[arm][ss]]
                sm[arm][ss] = {
                    "psnr": {"mean": round(float(np.mean(p_means)), 4), "std": round(float(np.std(p_means, ddof=1)), 4), "seeds": [round(v, 2) for v in p_means]},
                    "ssim": {"mean": round(float(np.mean(s_means)), 4), "std": round(float(np.std(s_means, ddof=1)), 4)},
                }
                if s == 0.05:
                    for k in ("lpips", "de76"):
                        vs = [r[k] for r in full05[arm]]
                        sm[arm][ss][k] = {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs, ddof=1)), 4)}
        return sm

    # HMIR eval15-only multi-sigma audit (best_model.pth, same as Table V)
    hm_sigmas = [0.0, 0.01, 0.03, 0.05]
    hm_arms = ["HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"]
    hm_e15_raw = {a: {} for a in hm_arms}
    hm_e15_sum = {a: {} for a in hm_arms}
    for a in hm_arms:
        ck = os.path.join(scratch, "hmir_btgd", a, "checkpoints", "best_model.pth")
        m = load_model_from_spec("D", ck, dev, use_ema=False)
        for s in hm_sigmas:
            rows, _ = eval_fast(m, eval15, lp, dev, sigma=s, full=True)
            hm_e15_raw[a][str(s)] = rows
            hm_e15_sum[a][str(s)] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("psnr", "ssim", "lpips", "de76")}
        del m; torch.cuda.empty_cache()
        print(f"[HMIR e15] {a}: {hm_e15_sum[a]}", flush=True)

    hm_tests = []
    for ref in ("HMIR_Unbounded", "HMIR_IsupOnly"):
        for s in hm_sigmas:
            ss = str(s)
            for mk, hi in (("psnr", True), ("ssim", True), ("lpips", False)):
                x = np.array([r[mk] for r in hm_e15_raw["HMIR_Bounded080"][ss]])
                y = np.array([r[mk] for r in hm_e15_raw[ref][ss]])
                pv = float(wilcoxon(x - y, alternative="two-sided").pvalue)
                wins = int((x > y).sum()) if hi else int((x < y).sum())
                hm_tests.append({"test": f"B080 vs {ref} s={ss} {mk.upper()}", "diff": round(float(np.mean(x - y)), 4), "wins": f"{wins}/15", "p_two": pv})
    for t, pa in zip(hm_tests, holm([t["p_two"] for t in hm_tests])):
        t["p_holm"] = pa
        t["sig_005"] = bool(pa < 0.05)

    out = {
        "note": "ALL 15 L_RST models evaluated at uniform final Epoch 30 (latest_checkpoint.pth, ep=29).",
        "lrst_ep30_clean": lrst_clean,
        "lrst_ep30_eval15_noise": {
            "n_images": 15,
            "summary": summarize_noise(e15_p, e15_s, n15_s05_full),
            "wilcoxon_holm_20": run_wilcoxon_20(e15_p, e15_s, sigmas, 15),
        },
        "lrst_ep30_n50_noise": {
            "n_images": 50,
            "summary": summarize_noise(n50_p, n50_s, n50_s05_full),
            "wilcoxon_holm_20": run_wilcoxon_20(n50_p, n50_s, sigmas, 50),
        },
        "hmir_eval15_noise": {
            "n_images": 15,
            "summary": hm_e15_sum,
            "wilcoxon_holm_24": hm_tests,
        },
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()

