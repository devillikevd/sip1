"""Cross-architecture n=50 multi-sigma Gaussian noise + Wilcoxon audit on HybridMIRNet 32.56M."""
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
import torch

from evaluate_unified import build_datasets, load_model_from_spec
from eval_btgd_multinoise_and_syn_audit import eval_per_image, holm


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    pairs_50 = list(ds["val35"]) + list(ds["eval15"])
    base = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\hmir_btgd"
    arms = ["HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"]
    sigmas = [0.0, 0.01, 0.03, 0.05]

    per_img = {a: {str(s): None for s in sigmas} for a in arms}
    summary = {a: {} for a in arms}
    for a in arms:
        ck = os.path.join(base, a, "checkpoints", "best_model.pth")
        m = load_model_from_spec("D", ck, dev, use_ema=False)
        for s in sigmas:
            rows = eval_per_image(m, pairs_50, lp, dev, sigma=s)
            per_img[a][str(s)] = rows
            summary[a][str(s)] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("psnr", "ssim", "lpips", "de76")}
        del m; torch.cuda.empty_cache()
        print(f"Done HMIR noise eval for {a}: {summary[a]}", flush=True)

    tests = []
    for ref in ("HMIR_Unbounded", "HMIR_IsupOnly"):
        for s in sigmas:
            ss = str(s)
            ap = np.array([r["psnr"] for r in per_img["HMIR_Bounded080"][ss]])
            bp = np.array([r["psnr"] for r in per_img[ref][ss]])
            as_ = np.array([r["ssim"] for r in per_img["HMIR_Bounded080"][ss]])
            bs = np.array([r["ssim"] for r in per_img[ref][ss]])
            al = np.array([r["lpips"] for r in per_img["HMIR_Bounded080"][ss]])
            bl = np.array([r["lpips"] for r in per_img[ref][ss]])
            for mk, x, y, hi in (("PSNR", ap, bp, True), ("SSIM", as_, bs, True), ("LPIPS", al, bl, False)):
                pv = float(wilcoxon(x - y, alternative="two-sided").pvalue)
                wins = int((x > y).sum()) if hi else int((x < y).sum())
                tests.append({"test": f"B080 vs {ref} s={ss} {mk}", "diff": round(float(np.mean(x - y)), 4),
                              "wins": f"{wins}/50", "p_two": pv})
    adj = holm([t["p_two"] for t in tests])
    for t, pa in zip(tests, adj):
        t["p_holm"] = pa
        t["sig_005"] = bool(pa < 0.05)

    out_p = "Results/hmir_32m_noise_n50_wilcoxon.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"n_images": 50, "sigmas": sigmas, "summary": summary, "wilcoxon_holm": tests}, f, indent=2)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
