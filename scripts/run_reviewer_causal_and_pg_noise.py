"""Causal Gate-Routing Intervention & Realistic Poisson-Gaussian Noise Evaluation.

Directly addresses two major peer-review experiments requested on the 8-page draft:
1. Causal Intervention Test (eval15, sigma in {0.00, 0.05}):
   Overrides AdaptiveFeatureFusion.spatial_gate via a non-invasive forward hook
   to force spatial weights W_s onto:
     - natural (unmodified learned W_s)
     - raw     (1, 0, 0)
     - backbone(0, 1, 0)
     - illum   (0, 0, 1)
     - uniform (1/3, 1/3, 1/3)
     - half_bb (0.25, 0.50, 0.25)
   Tests whether routing mass to the Stage-2 denoiser CAUSALLY explains HMIR's
   heavy-noise reversal (or if the gap is baked into backbone weights).
2. Realistic Heteroscedastic Poisson-Gaussian (Shot + Read) Noise Evaluation:
   y = clip(Poisson(x / a) * a + N(0, b^2), 0, 1)
   across 3 calibrated regimes:
     - PG_low  (a=0.002, b=0.008)
     - PG_med  (a=0.008, b=0.015)
     - PG_high (a=0.020, b=0.025)
   Evaluates ALL 15 uniform Ep30 L_RST checkpoints (3 seeds x 5 arms) and ALL 3
   HybridMIRNet 32.56M Ep20 (s42) checkpoints on untouched eval15 (n=15),
   with two-sided Holm-Bonferroni Wilcoxon signed-rank tests.

Saves Results/causal_gate_and_pg_noise.json.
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

from evaluate_unified import build_datasets, load_model_from_spec, load_rgb_np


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


def add_pg_noise(img, a, b, rng):
    shot = rng.poisson(np.clip(img, 0.0, 1.0) / a).astype(np.float32) * a
    read = rng.normal(0.0, b, img.shape).astype(np.float32)
    return np.clip(shot + read, 0.0, 1.0)


def find_spatial_gate(model):
    for name, mod in model.named_modules():
        if name.endswith("spatial_gate"):
            return mod
    raise RuntimeError("spatial_gate module not found")


def eval_pairs(model, pairs, dev, lp=None, noise_fn=None, force_probs=None):
    hook = None
    if force_probs is not None:
        gate = find_spatial_gate(model)
        log_p = torch.log(torch.clamp(torch.tensor(force_probs, dtype=torch.float32, device=dev), min=1e-12))

        def _hook(_mod, _inp, out):
            return log_p.view(1, 3, 1, 1).expand(out.shape[0], 3, out.shape[2], out.shape[3]).to(out.dtype)

        hook = gate.register_forward_hook(_hook)

    rng = np.random.RandomState(2026)
    ps, ss, lps = [], [], []
    ws_means = []
    try:
        with torch.no_grad():
            for lp_p, hp_p in pairs:
                inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
                if noise_fn is not None:
                    inp = noise_fn(inp, rng)
                x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
                out = model(x, return_dict=True)
                pred = out["enhanced"].float().clamp(0, 1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
                ps.append(float(peak_signal_noise_ratio(gt, pred, data_range=1.0)))
                ss.append(float(structural_similarity(gt, pred, channel_axis=2, data_range=1.0)))
                if lp is not None:
                    pt = torch.from_numpy(pred.transpose(2, 0, 1)).unsqueeze(0).to(dev) * 2 - 1
                    gt_t = torch.from_numpy(gt.transpose(2, 0, 1)).unsqueeze(0).to(dev) * 2 - 1
                    lps.append(float(lp(pt, gt_t).item()))
                if force_probs is None:
                    w = out["fusion_weights"]["spatial_weights"].float().mean(dim=(0, 2, 3)).cpu().numpy()
                    ws_means.append(w)
    finally:
        if hook is not None:
            hook.remove()

    res = {
        "psnr_img": [round(v, 4) for v in ps],
        "ssim_img": [round(v, 4) for v in ss],
        "psnr": round(float(np.mean(ps)), 4),
        "ssim": round(float(np.mean(ss)), 4),
    }
    if lp is not None:
        res["lpips"] = round(float(np.mean(lps)), 4)
        res["lpips_img"] = [round(v, 4) for v in lps]
    if ws_means:
        res["ws_mean"] = [round(float(x), 4) for x in np.mean(ws_means, axis=0)]
    return res


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    eval15 = list(ds["eval15"])
    scratch = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch"

    # ---- PART 1: Causal Gate-Routing Intervention (eval15, sigma=0.00 & 0.05) ----
    modes = {
        "natural": None,
        "force_raw": (1.0, 0.0, 0.0),
        "force_backbone": (0.0, 1.0, 0.0),
        "force_illum": (0.0, 0.0, 1.0),
        "force_uniform": (1/3, 1/3, 1/3),
        "force_half_bb": (0.25, 0.50, 0.25),
    }
    gauss05 = lambda img, rng: np.clip(img + rng.normal(0.0, 0.05, img.shape).astype(np.float32), 0.0, 1.0)

    intervention = {"hmir_ep20_s42": {}, "lrst_ep30_s42": {}}
    for arm in ("HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"):
        ck = os.path.join(scratch, "hmir_btgd", arm, "checkpoints", "best_model.pth")
        m = load_model_from_spec("D", ck, dev, use_ema=False)
        intervention["hmir_ep20_s42"][arm] = {}
        for sig_lbl, nfn in (("clean", None), ("gauss_0.05", gauss05)):
            intervention["hmir_ep20_s42"][arm][sig_lbl] = {}
            for mn, fp in modes.items():
                r = eval_pairs(m, eval15, dev, lp=None, noise_fn=nfn, force_probs=fp)
                intervention["hmir_ep20_s42"][arm][sig_lbl][mn] = {k: v for k, v in r.items() if not k.endswith("_img")}
            print(f"[INTV HMIR] {arm} {sig_lbl}: " + " | ".join(
                f"{mn}={intervention['hmir_ep20_s42'][arm][sig_lbl][mn]['psnr']:.2f}" for mn in modes
            ), flush=True)
        del m; torch.cuda.empty_cache()

    for arm, folder in [
        ("IsupOnly", "BTGD_0_IsupOnly"),
        ("Unbounded", "BTGD_1_Unbounded"),
        ("Bounded080", "BTGD_3_Bounded080_s42"),
    ]:
        ck = os.path.join(scratch, "btgd_ablation", folder, "checkpoints", "latest_checkpoint.pth")
        m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
        intervention["lrst_ep30_s42"][arm] = {}
        for sig_lbl, nfn in (("clean", None), ("gauss_0.05", gauss05)):
            intervention["lrst_ep30_s42"][arm][sig_lbl] = {}
            for mn, fp in modes.items():
                r = eval_pairs(m, eval15, dev, lp=None, noise_fn=nfn, force_probs=fp)
                intervention["lrst_ep30_s42"][arm][sig_lbl][mn] = {k: v for k, v in r.items() if not k.endswith("_img")}
            print(f"[INTV LRST] {arm} {sig_lbl}: " + " | ".join(
                f"{mn}={intervention['lrst_ep30_s42'][arm][sig_lbl][mn]['psnr']:.2f}" for mn in modes
            ), flush=True)
        del m; torch.cuda.empty_cache()

    # ---- PART 2: Realistic Poisson-Gaussian (Shot + Read) Noise on eval15 (n=15) ----
    pg_regimes = {
        "PG_low": (0.002, 0.008),
        "PG_med": (0.008, 0.015),
        "PG_high": (0.020, 0.025),
    }
    lrst_arms = {
        "IsupOnly": [("BTGD_0_IsupOnly", 42), ("BTGD_0_IsupOnly_s123", 123), ("BTGD_0_IsupOnly_s456", 456)],
        "Unbounded": [("BTGD_1_Unbounded", 42), ("BTGD_1_Unbounded_s123", 123), ("BTGD_1_Unbounded_s456", 456)],
        "Bounded055": [("BTGD_2_Bounded055", 42), ("BTGD_2_Bounded055_s123", 123), ("BTGD_2_Bounded055_s456", 456)],
        "Bounded080": [("BTGD_3_Bounded080_s42", 42), ("BTGD_3_Bounded080_s123", 123), ("BTGD_3_Bounded080_s456", 456)],
        "PerPixel055": [("BTGD_PerPixel055_s42", 42), ("BTGD_PerPixel055_s123", 123), ("BTGD_PerPixel055_s456", 456)],
    }
    lrst_pg_img = {a: {rk: {"psnr": [], "ssim": [], "lpips": []} for rk in pg_regimes} for a in lrst_arms}
    lrst_pg_sum = {a: {} for a in lrst_arms}

    for arm, items in lrst_arms.items():
        for folder, seed in items:
            ck = os.path.join(scratch, "btgd_ablation", folder, "checkpoints", "latest_checkpoint.pth")
            m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
            for rk, (pa, pb) in pg_regimes.items():
                r = eval_pairs(m, eval15, dev, lp=lp, noise_fn=lambda img, rng, a=pa, b=pb: add_pg_noise(img, a, b, rng))
                lrst_pg_img[arm][rk]["psnr"].append(r["psnr_img"])
                lrst_pg_img[arm][rk]["ssim"].append(r["ssim_img"])
                lrst_pg_img[arm][rk]["lpips"].append(r["lpips_img"])
            del m; torch.cuda.empty_cache()
            print(f"[PG LRST] {arm} s{seed}: " + " | ".join(
                f"{rk}={np.mean(lrst_pg_img[arm][rk]['psnr'][-1]):.2f}/{np.mean(lrst_pg_img[arm][rk]['ssim'][-1]):.3f}" for rk in pg_regimes
            ), flush=True)
        for rk in pg_regimes:
            ps_s = [float(np.mean(x)) for x in lrst_pg_img[arm][rk]["psnr"]]
            ss_s = [float(np.mean(x)) for x in lrst_pg_img[arm][rk]["ssim"]]
            lp_s = [float(np.mean(x)) for x in lrst_pg_img[arm][rk]["lpips"]]
            lrst_pg_sum[arm][rk] = {
                "psnr": round(float(np.mean(ps_s)), 4),
                "psnr_std": round(float(np.std(ps_s, ddof=1)), 4),
                "psnr_seeds": [round(v, 2) for v in ps_s],
                "ssim": round(float(np.mean(ss_s)), 4),
                "lpips": round(float(np.mean(lp_s)), 4),
            }

    # 18-test Holm-Bonferroni Wilcoxon (B080 vs Unbounded & IsupOnly across 3 PG regimes x PSNR/SSIM/LPIPS)
    lrst_pg_tests = []
    for ref in ("Unbounded", "IsupOnly"):
        for rk in pg_regimes:
            for mk, hi in (("psnr", True), ("ssim", True), ("lpips", False)):
                x = np.mean(lrst_pg_img["Bounded080"][rk][mk], axis=0)
                y = np.mean(lrst_pg_img[ref][rk][mk], axis=0)
                pv = float(wilcoxon(x - y, alternative="two-sided").pvalue)
                wins = int((x > y).sum()) if hi else int((x < y).sum())
                lrst_pg_tests.append({"test": f"B080 vs {ref} {rk} {mk.upper()}", "diff": round(float(np.mean(x - y)), 4), "wins": f"{wins}/15", "p_two": pv})
    for t, pa in zip(lrst_pg_tests, holm([t["p_two"] for t in lrst_pg_tests])):
        t["p_holm"] = pa
        t["sig_005"] = bool(pa < 0.05)

    # HMIR PG noise (s42, eval15)
    hm_pg_img = {}
    hm_pg_sum = {}
    for arm in ("HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"):
        ck = os.path.join(scratch, "hmir_btgd", arm, "checkpoints", "best_model.pth")
        m = load_model_from_spec("D", ck, dev, use_ema=False)
        hm_pg_img[arm] = {}
        hm_pg_sum[arm] = {}
        for rk, (pa, pb) in pg_regimes.items():
            r = eval_pairs(m, eval15, dev, lp=lp, noise_fn=lambda img, rng, a=pa, b=pb: add_pg_noise(img, a, b, rng))
            hm_pg_img[arm][rk] = {"psnr": r["psnr_img"], "ssim": r["ssim_img"], "lpips": r["lpips_img"]}
            hm_pg_sum[arm][rk] = {"psnr": r["psnr"], "ssim": r["ssim"], "lpips": r["lpips"], "ws_mean": r.get("ws_mean")}
        del m; torch.cuda.empty_cache()
        print(f"[PG HMIR] {arm}: {hm_pg_sum[arm]}", flush=True)

    hm_pg_tests = []
    for ref in ("HMIR_Unbounded", "HMIR_IsupOnly"):
        for rk in pg_regimes:
            for mk, hi in (("psnr", True), ("ssim", True), ("lpips", False)):
                x = np.array(hm_pg_img["HMIR_Bounded080"][rk][mk])
                y = np.array(hm_pg_img[ref][rk][mk])
                pv = float(wilcoxon(x - y, alternative="two-sided").pvalue)
                wins = int((x > y).sum()) if hi else int((x < y).sum())
                hm_pg_tests.append({"test": f"B080 vs {ref} {rk} {mk.upper()}", "diff": round(float(np.mean(x - y)), 4), "wins": f"{wins}/15", "p_two": pv})
    for t, pa in zip(hm_pg_tests, holm([t["p_two"] for t in hm_pg_tests])):
        t["p_holm"] = pa
        t["sig_005"] = bool(pa < 0.05)

    out_p = os.path.join(ROOT, "Results", "causal_gate_and_pg_noise.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({
            "pg_regimes": {k: {"shot_scale_a": v[0], "read_std_b": v[1]} for k, v in pg_regimes.items()},
            "intervention_eval15": intervention,
            "lrst_ep30_pg_eval15": {"summary": lrst_pg_sum, "wilcoxon_holm_18": lrst_pg_tests},
            "hmir_ep20_pg_eval15": {"summary": hm_pg_sum, "wilcoxon_holm_18": hm_pg_tests},
        }, f, indent=2)
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()

