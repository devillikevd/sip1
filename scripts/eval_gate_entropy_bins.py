"""Fast diagnostic script measuring:
1. Exact empirical pixel-entropy histogram bins on val35 across ALL 15 L_RST runs
   (testing Proposition 1(iii)'s exact {0, ln 2} assumption vs continuous softmax pixels)
   and the 3 HybridMIRNet 32.56M runs.
2. Clean (sigma=0.0) vs heavy-noise (sigma=0.05) branch weight shifts (ws_mean) on BOTH
   L_RST (s42) and HybridMIRNet (32.56M, s42) to quantitatively verify the heavy-noise
   CNN reversal mechanism.

Saves Results/gate_bimodal_entropy_bins.json.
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

import numpy as np
import torch

from evaluate_unified import build_datasets, load_model_from_spec, load_rgb_np


def measure_model(spec, ckpt, pairs, dev, sigma=0.0):
    rng = np.random.RandomState(2026)
    m = load_model_from_spec(spec, ckpt, dev, use_ema=False)
    ws_chunks = []
    with torch.no_grad():
        for lp_p, _ in pairs:
            inp = load_rgb_np(lp_p)
            if sigma > 0:
                inp = np.clip(inp + rng.normal(0.0, sigma, inp.shape).astype(np.float32), 0.0, 1.0)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            out = m(x, return_dict=True)
            w = out["fusion_weights"]["spatial_weights"].float().clamp(1e-6, 1.0)
            ws_chunks.append(w.squeeze(0).reshape(3, -1).cpu().numpy())
    del m
    torch.cuda.empty_cache()
    wa = np.concatenate(ws_chunks, axis=1)
    h = -(wa * np.log(wa)).sum(axis=0)
    mx = wa.max(axis=0)
    mu = wa.mean(axis=1)
    return {
        "n_pixels": int(h.size),
        "H_mean": round(float(h.mean()), 4),
        "H_mu": round(float(-(np.clip(mu, 1e-6, 1.0) * np.log(np.clip(mu, 1e-6, 1.0))).sum()), 4),
        "ws_mean": [round(float(x), 4) for x in mu],
        "ws_std": [round(float(wa[i].std()), 4) for i in range(3)],
        "pct_max_gt_095": round(100.0 * float((mx > 0.95).mean()), 2),
        "pct_max_gt_098": round(100.0 * float((mx > 0.98).mean()), 2),
        "pct_H_lt_005": round(100.0 * float((h < 0.05).mean()), 2),
        "pct_H_lt_023": round(100.0 * float((h < 0.23).mean()), 2),
        "pct_H_023_055": round(100.0 * float(((h >= 0.23) & (h < 0.55)).mean()), 2),
        "pct_H_055_080": round(100.0 * float(((h >= 0.55) & (h < 0.80)).mean()), 2),
        "pct_H_080_100": round(100.0 * float(((h >= 0.80) & (h < 1.00)).mean()), 2),
        "pct_H_ge_100": round(100.0 * float((h >= 1.00).mean()), 2),
    }


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_datasets(exclude_our485_md5=True)
    val35 = list(ds["val35"])
    scratch = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch"

    lrst_arms = {
        "IsupOnly": ["BTGD_0_IsupOnly", "BTGD_0_IsupOnly_s123", "BTGD_0_IsupOnly_s456"],
        "Unbounded": ["BTGD_1_Unbounded", "BTGD_1_Unbounded_s123", "BTGD_1_Unbounded_s456"],
        "Mean055": ["BTGD_2_Bounded055", "BTGD_2_Bounded055_s123", "BTGD_2_Bounded055_s456"],
        "Mean080": [
            ("BTGD_3_Bounded080_s42", "best_model.pth"),
            ("BTGD_3_Bounded080_s123", "best_model.pth"),
            ("BTGD_3_Bounded080_s456", "latest_checkpoint.pth"),
        ],
        "PerPixel055": ["BTGD_PerPixel055_s42", "BTGD_PerPixel055_s123", "BTGD_PerPixel055_s456"],
    }
    out = {"lrst_val35_3seed": {}, "lrst_s42_noise005_shift": {}, "hmir_val35_s42": {}, "hmir_s42_noise005_shift": {}}

    for arm, items in lrst_arms.items():
        recs = []
        for idx, it in enumerate(items):
            folder, ckn = it if isinstance(it, tuple) else (it, "best_model.pth")
            ck = os.path.join(scratch, "btgd_ablation", folder, "checkpoints", ckn)
            r = measure_model("L_RST", ck, val35, dev, sigma=0.0)
            recs.append(r)
            if idx == 0 and arm in ("IsupOnly", "Unbounded", "Mean080"):
                out["lrst_s42_noise005_shift"][arm] = measure_model("L_RST", ck, val35, dev, sigma=0.05)
        keys = [k for k in recs[0] if k not in ("n_pixels", "ws_mean", "ws_std")]
        avg = {k: round(float(np.mean([x[k] for x in recs])), 2) for k in keys}
        avg["ws_mean"] = [round(float(np.mean([x["ws_mean"][i] for x in recs])), 4) for i in range(3)]
        avg["ws_std"] = [round(float(np.mean([x["ws_std"][i] for x in recs])), 4) for i in range(3)]
        out["lrst_val35_3seed"][arm] = avg
        print(f"L_RST {arm}: {avg}", flush=True)

    for arm in ("HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"):
        ck = os.path.join(scratch, "hmir_btgd", arm, "checkpoints", "best_model.pth")
        out["hmir_val35_s42"][arm] = measure_model("D", ck, val35, dev, sigma=0.0)
        out["hmir_s42_noise005_shift"][arm] = measure_model("D", ck, val35, dev, sigma=0.05)
        print(f"HMIR {arm} clean={out['hmir_val35_s42'][arm]['ws_mean']} n005={out['hmir_s42_noise005_shift'][arm]['ws_mean']}", flush=True)

    with open(os.path.join(ROOT, "Results", "gate_bimodal_entropy_bins.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved Results/gate_bimodal_entropy_bins.json")


if __name__ == "__main__":
    main()

