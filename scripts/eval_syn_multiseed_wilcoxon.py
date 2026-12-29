"""Zero-Leakage Multi-Seed LOL-v2 Synthetic Matched 1x/8x Evaluator & Holm-Bonferroni Wilcoxon Test.

Evaluates L_RST s42, s123 (and s456 automatically if downloaded) against official Retinexformer_LOLv2Syn
under exact matched 1x single-pass inference (n=100 scenes), plus optional cross-seed weight soup.
"""
import json, os, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, numpy as np, torch, torch.nn.functional as F
from scipy.stats import wilcoxon
from evaluate_unified import apply_gt_mean, build_datasets, compute_metrics, load_model_from_spec, load_rgb_np
from eval_official_sota import load_retinexformer


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    out = np.empty(m)
    rm = 0.0
    for rank, idx in enumerate(order):
        rm = max(rm, min(1.0, (m - rank) * ps[idx]))
        out[idx] = rm
    return out


def eval_per_image_1x(model, pairs, lp, dev):
    std_rows, gt_rows = [], []
    with torch.inference_mode():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            _, _, h0, w0 = x.shape
            ph = (8 - h0 % 8) % 8
            pw = (8 - w0 % 8) % 8
            xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                pred_t = model(xp)[:, :, :h0, :w0].float().clamp(0.0, 1.0)
            p = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            std_rows.append(compute_metrics(p, gt, lp, dev))
            gt_rows.append(compute_metrics(apply_gt_mean(p, gt), gt, lp, dev))
    agg = lambda rows: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    return {"standard": agg(std_rows), "gt_mean": agg(gt_rows), "per_image_std": std_rows, "per_image_gt": gt_rows}


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    syn = build_datasets(exclude_our485_md5=True)["lolv2_syn"]

    candidates = [
        ("s42_raw", "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_model.pth", False),
        ("s42_ema", "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth", True),
        ("s123_raw", "experiments/kaggle_outputs_lrst_syn384_s123/outputs/checkpoints/best_model.pth", False),
        ("s123_ema", "experiments/kaggle_outputs_lrst_syn384_s123/outputs/checkpoints/best_ema_model.pth", True),
        ("s456_raw", "experiments/kaggle_outputs_lrst_syn384_s456/outputs/checkpoints/best_model.pth", False),
        ("s456_ema", "experiments/kaggle_outputs_lrst_syn384_s456/outputs/checkpoints/best_ema_model.pth", True),
    ]
    res = {}
    for tag, p, use_ema in candidates:
        if not os.path.isfile(p):
            continue
        m = load_model_from_spec("L_RST", p, dev, use_ema=use_ema)
        res[tag] = eval_per_image_1x(m, syn, lp, dev)
        s, g = res[tag]["standard"], res[tag]["gt_mean"]
        print(f"[{tag:10s}] 1x std={s['psnr']:.2f}/{s['ssim']:.4f}/{s['lpips']:.4f}/dE={s['de76']:.2f} | gt={g['psnr']:.2f}/{g['ssim']:.4f}", flush=True)
        del m; torch.cuda.empty_cache()

    # Cross-seed uniform soup (zero-leakage val50-selected checkpoints averaged)
    ema_ckpts = [(p, use_ema) for tag, p, use_ema in candidates if tag.endswith("_ema") and os.path.isfile(p)]
    if len(ema_ckpts) >= 2:
        sds = []
        for p, _ in ema_ckpts:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            sds.append(ck.get("ema_state_dict", ck.get("model_state_dict", ck)))
        soup_sd = {k: (torch.stack([sd[k].float() for sd in sds]).mean(0).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k].clone()) for k in sds[0]}
        m = load_model_from_spec("L_RST", ema_ckpts[0][0], dev, use_ema=True)
        m.load_state_dict(soup_sd, strict=True)
        stag = f"soup_{len(ema_ckpts)}seed_ema"
        res[stag] = eval_per_image_1x(m, syn, lp, dev)
        s, g = res[stag]["standard"], res[stag]["gt_mean"]
        print(f"[{stag:10s}] 1x std={s['psnr']:.2f}/{s['ssim']:.4f}/{s['lpips']:.4f}/dE={s['de76']:.2f} | gt={g['psnr']:.2f}/{g['ssim']:.4f}", flush=True)
        del m; torch.cuda.empty_cache()

    m_rf = load_retinexformer("LOL_v2_synthetic.pth", dev)
    res["RF_LOLv2Syn"] = eval_per_image_1x(m_rf, syn, lp, dev)
    s, g = res["RF_LOLv2Syn"]["standard"], res["RF_LOLv2Syn"]["gt_mean"]
    print(f"[{'RF_LOLv2Syn':10s}] 1x std={s['psnr']:.2f}/{s['ssim']:.4f}/{s['lpips']:.4f}/dE={s['de76']:.2f} | gt={g['psnr']:.2f}/{g['ssim']:.4f}", flush=True)
    del m_rf; torch.cuda.empty_cache()

    # Exact multi-seed paired test (seed-averaged per image n=100 vs official RF!)
    raw_keys = [k for k in ("s42_raw", "s123_raw", "s456_raw") if k in res]
    ema_keys = [k for k in ("s42_ema", "s123_ema", "s456_ema") if k in res]
    print(f"\n=== Multi-Seed Summary (n_seeds={len(ema_keys)}) ===")
    for lbl, ks in [("RAW", raw_keys), ("EMA", ema_keys)]:
        ps = [res[k]["standard"]["psnr"] for k in ks]
        ss = [res[k]["standard"]["ssim"] for k in ks]
        ls = [res[k]["standard"]["lpips"] for k in ks]
        gps = [res[k]["gt_mean"]["psnr"] for k in ks]
        gss = [res[k]["gt_mean"]["ssim"] for k in ks]
        print(f"  {lbl} 1x std: P={np.mean(ps):.2f}±{np.std(ps,ddof=1) if len(ps)>1 else 0:.2f} S={np.mean(ss):.4f} L={np.mean(ls):.4f} | gt: P={np.mean(gps):.2f}±{np.std(gps,ddof=1) if len(gps)>1 else 0:.2f} S={np.mean(gss):.4f}")

    tests = []
    for met, hb, field in [
        ("psnr", True, "per_image_std"),
        ("ssim", True, "per_image_std"),
        ("lpips", False, "per_image_std"),
        ("de76", False, "per_image_std"),
        ("psnr", True, "per_image_gt"),
        ("ssim", True, "per_image_gt"),
    ]:
        ours_img = np.mean([[r[met] for r in res[k][field]] for k in ema_keys], axis=0)
        ref_img = np.array([r[met] for r in res["RF_LOLv2Syn"][field]])
        diff = ours_img - ref_img if hb else ref_img - ours_img
        wins = int((diff > 0).sum())
        p2 = float(wilcoxon(diff[diff != 0], alternative="two-sided").pvalue)
        tests.append({"test": f"EMA_{len(ema_keys)}s_avg vs RF ({field[10:]} {met})", "ours": round(float(ours_img.mean()), 4), "ref": round(float(ref_img.mean()), 4), "wins": f"{wins}/100", "p_two_sided": p2})
    adj = holm([t["p_two_sided"] for t in tests])
    print("\n=== Holm-Bonferroni Two-Sided Wilcoxon (n=100, LOL-v2 Syn 1x) ===")
    for t, ph in zip(tests, adj):
        t["p_holm"] = float(ph)
        print(f"  {t['test']:40s} {t['ours']:.4f} vs {t['ref']:.4f} wins={t['wins']:7s} p_holm={ph:.3e} {'*' if ph<0.05 else 'ns'}")

    compact = {k: {"standard": v["standard"], "gt_mean": v["gt_mean"]} for k, v in res.items()}
    out = {"n_seeds": len(ema_keys), "seeds": ema_keys, "models_1x": compact, "wilcoxon_holm_ema_vs_rf": tests}
    with open("Results/lolv2syn_multiseed_1x_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved Results/lolv2syn_multiseed_1x_audit.json")


if __name__ == "__main__":
    main()

