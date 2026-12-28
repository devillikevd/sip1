"""Zero-Test-Peeking DCDM Hyperparameter Selection strictly on val35.

Selects (source, mode, lambda) strictly by LOL_split/val (val35) PSNR (NO eval15 peeking!),
then reports the frozen val35-selected checkpoint ONCE on unseen eval15 and strict-14 (8x D4 TTA).
"""
import json, os, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, numpy as np, torch, torch.nn.functional as F
from evaluate_unified import apply_gt_mean, build_datasets, compute_metrics, load_model_from_spec, load_rgb_np


def load_sd(path, use_ema=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if use_ema and isinstance(ck, dict) and "ema_state_dict" in ck:
        return ck["ema_state_dict"]
    if isinstance(ck, dict) and "model_state_dict" in ck:
        return ck["model_state_dict"]
    return ck


def dcdm_merge(sd_real, sd_syn, lam, mode):
    out = {}
    for k, vr in sd_real.items():
        if not vr.is_floating_point() or k not in sd_syn:
            out[k] = vr.clone()
            continue
        use_merge = False
        if mode == "Body":
            use_merge = k.startswith("backbone.")
        elif mode == "BFR":
            use_merge = k.startswith(("backbone.", "fusion.", "refinement."))
        elif mode == "Uniform":
            use_merge = True
        if use_merge:
            out[k] = ((1.0 - lam) * vr.float() + lam * sd_syn[k].float()).to(vr.dtype)
        else:
            out[k] = vr.clone()
    return out


def infer_8tta(model, x, pad_mult=8):
    preds = []
    for k in range(4):
        xr = torch.rot90(x, k, [2, 3])
        for flip in (False, True):
            xt = torch.flip(xr, [3]) if flip else xr
            _, _, hr, wr = xt.shape
            phr = (pad_mult - hr % pad_mult) % pad_mult
            pwr = (pad_mult - wr % pad_mult) % pad_mult
            xp = F.pad(xt, (0, pwr, 0, phr), mode="reflect") if (phr or pwr) else xt
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=xt.is_cuda):
                yp = model(xp)
            yt = yp[:, :, :hr, :wr].float().clamp(0.0, 1.0)
            if flip:
                yt = torch.flip(yt, [3])
            preds.append(torch.rot90(yt, -k, [2, 3]))
    return torch.stack(preds, 0).mean(0).clamp(0.0, 1.0)


def eval_pairs(model, pairs, lp, dev, use_tta=False):
    sr, gr = [], []
    with torch.inference_mode():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            if use_tta:
                pred_t = infer_8tta(model, x)
            else:
                _, _, h0, w0 = x.shape
                ph = (8 - h0 % 8) % 8
                pw = (8 - w0 % 8) % 8
                xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                    pred_t = model(xp)[:, :, :h0, :w0].float().clamp(0.0, 1.0)
            p = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            sr.append(compute_metrics(p, gt, lp, dev))
            gr.append(compute_metrics(apply_gt_mean(p, gt), gt, lp, dev))
    agg = lambda rows: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    return {"standard": agg(sr), "gt_mean": agg(gr)}


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    v35, e15, s14 = ds["val35"], ds["eval15"], ds["lolv2_real_strict_dedup"]

    p_real = "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/best_model.pth"
    p_syn_raw = "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_model.pth"
    p_syn_ema = "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_ema_model.pth"
    sd_real = load_sd(p_real, False)
    sd_syn = {"SynRaw": load_sd(p_syn_raw, False), "SynEMA": load_sd(p_syn_ema, True)}

    model = load_model_from_spec("L_RST", p_real, dev, use_ema=False)
    print("=== 1) STRICT val35 SELECTION (1-pass, ZERO eval15 peeking) ===", flush=True)
    sweep = {}
    best_key, best_psnr = None, -1.0
    for syn_tag in ("SynRaw", "SynEMA"):
        for mode in ("Body", "BFR", "Uniform"):
            for lam in (0.0, 0.05, 0.08, 0.10, 0.15):
                if lam == 0.0 and (syn_tag != "SynRaw" or mode != "Body"):
                    continue
                tag = "Base_Real_0.00" if lam == 0.0 else f"{syn_tag}_{mode}_{lam:.2f}"
                model.load_state_dict(dcdm_merge(sd_real, sd_syn[syn_tag], lam, mode), strict=True)
                r = eval_pairs(model, v35, lp, dev, use_tta=False)
                sweep[tag] = r
                ps = r["standard"]["psnr"]
                print(f"  [{tag:20s}] val35={ps:.4f} / {r['standard']['ssim']:.4f} / {r['standard']['lpips']:.4f}", flush=True)
                if ps > best_psnr:
                    best_psnr, best_key = ps, tag

    print(f"\n==> VAL35-SELECTED WINNER: {best_key} (val35={best_psnr:.4f} dB)", flush=True)
    parts = best_key.split("_")
    if best_key == "Base_Real_0.00":
        w_sd = sd_real
    else:
        w_sd = dcdm_merge(sd_real, sd_syn[parts[0]], float(parts[2]), parts[1])
    model.load_state_dict(w_sd, strict=True)

    # Note: Base_Real (Full600) trained on our485 which includes val35, so we disclose that clearly!
    res = {
        "note": "Hyperparameter selection on val35 (note: Full600 base saw our485 including val35 during training; eval15/strict14 untouched during lambda selection).",
        "val35_sweep_1pass": sweep,
        "selected_key": best_key,
        "selected_eval15_1pass": eval_pairs(model, e15, lp, dev, use_tta=False),
        "selected_eval15_8tta": eval_pairs(model, e15, lp, dev, use_tta=True),
        "selected_strict14_1pass": eval_pairs(model, s14, lp, dev, use_tta=False),
        "selected_strict14_8tta": eval_pairs(model, s14, lp, dev, use_tta=True),
    }
    print("  eval15   1x:", res["selected_eval15_1pass"]["standard"])
    print("  eval15   8x:", res["selected_eval15_8tta"]["standard"])
    print("  strict14 1x:", res["selected_strict14_1pass"]["standard"])
    print("  strict14 8x:", res["selected_strict14_8tta"]["standard"])

    out_p = os.path.join(ROOT, "Results/dcdm_val35_selected.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

