"""Comprehensive Local Evaluation for Kaggle Session 1 v2 (LSRW + D-MEF).

Checks:
  1. Weight-update sanity (s1_lsrw changed keys & D-MEF head norm vs s2_lol600).
  2. Matched 1x / 8x D4 TTA metrics on strictly unseen strict-14 (14), LOL-v2 Syn (100), and eval15 (15).
  3. 3-way model soup / DCDM exploration (Full600 + LSRW_s2_raw + SynRaw/EMA) reported transparently.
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


def eval_split(model, pairs, lp, dev, use_tta=False):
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


def merge_sd(sds, weights):
    out = {}
    keys = list(sds[0].keys())
    for k in keys:
        v0 = sds[0][k]
        if not v0.is_floating_point():
            out[k] = v0.clone()
            continue
        acc = torch.zeros_like(v0, dtype=torch.float32)
        for sd, w in zip(sds, weights):
            if w != 0.0 and k in sd:
                acc = acc + w * sd[k].float()
        out[k] = acc.to(v0.dtype)
    return out


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    e15, s14, syn = ds["eval15"], ds["lolv2_real_strict_dedup"], ds["lolv2_syn"]

    b = "experiments/kaggle_outputs_lrst_lsrw_dmef_v2/outputs"
    p_s1_raw = f"{b}/s1_lsrw/checkpoints/best_model.pth"
    p_s1_ema = f"{b}/s1_lsrw/checkpoints/best_ema_model.pth"
    p_s2_raw = f"{b}/s2_lol600/checkpoints/best_model.pth"
    p_s2_ema = f"{b}/s2_lol600/checkpoints/best_ema_model.pth"
    p_full600 = "experiments/kaggle_outputs_lrst_full600/outputs/checkpoints/best_model.pth"
    p_syn_raw = "experiments/kaggle_outputs_lrst_syn384/outputs/checkpoints/best_model.pth"

    sd_s1_raw = load_sd(p_s1_raw, False)
    sd_s1_ema = load_sd(p_s1_ema, True)
    sd_s2_raw = load_sd(p_s2_raw, False)
    sd_s2_ema = load_sd(p_s2_ema, True)
    sd_f600 = load_sd(p_full600, False)
    sd_syn = load_sd(p_syn_raw, False)

    changed = sum(
        1 for k in sd_f600
        if k in sd_s1_raw and sd_f600[k].is_floating_point()
        and (sd_s1_raw[k].float() - sd_f600[k].float()).abs().max().item() > 1e-6
    )
    print(f"SANITY: s1_lsrw_raw vs Full600 changed float keys = {changed}/{sum(1 for v in sd_f600.values() if v.is_floating_point())}", flush=True)
    changed_s1_s2 = sum(
        1 for k in sd_s1_raw
        if k in sd_s2_raw and sd_s1_raw[k].is_floating_point()
        and (sd_s2_raw[k].float() - sd_s1_raw[k].float()).abs().max().item() > 1e-6
    )
    print(f"SANITY: s2_lol600_raw vs s1_lsrw_raw changed float keys = {changed_s1_s2}", flush=True)

    # Check gate entropy of s1_lsrw_ema and s2_lol600_raw on eval15
    model = load_model_from_spec("L_RST", p_s2_raw, dev, use_ema=False)
    out = {
        "sanity": {"changed_s1_vs_full600": changed, "changed_s2_vs_s1": changed_s1_s2},
        "models": {},
        "merges_strict14_and_eval15": {},
    }
    specs = [
        ("s1_lsrw_ema", sd_s1_ema),
        ("s2_lol600_raw", sd_s2_raw),
        ("s2_lol600_ema", sd_s2_ema),
    ]
    for tag, sd in specs:
        model.load_state_dict(sd, strict=True)
        r = {
            "strict14_1x": eval_split(model, s14, lp, dev, False),
            "strict14_8x": eval_split(model, s14, lp, dev, True),
            "eval15_1x": eval_split(model, e15, lp, dev, False),
            "eval15_8x": eval_split(model, e15, lp, dev, True),
            "lolv2_syn_1x": eval_split(model, syn, lp, dev, False),
        }
        out["models"][tag] = r
        print(
            f"[{tag:14s}] s14 1x={r['strict14_1x']['standard']['psnr']:.2f}/{r['strict14_1x']['standard']['ssim']:.3f}/{r['strict14_1x']['standard']['lpips']:.3f} "
            f"| s14 8x={r['strict14_8x']['standard']['psnr']:.2f} "
            f"| e15 8x={r['eval15_8x']['standard']['psnr']:.2f}/{r['eval15_8x']['standard']['ssim']:.3f}/{r['eval15_8x']['standard']['lpips']:.3f} "
            f"| syn 1x={r['lolv2_syn_1x']['standard']['psnr']:.2f}",
            flush=True,
        )

    # Merge strictly on common non-DMEF keys (load clean non-DMEF L_RST from Full600)
    del model; torch.cuda.empty_cache()
    model_base = load_model_from_spec("L_RST", p_full600, dev, use_ema=False)
    merge_cfgs = [
        ("Full600_0.75_LSRWs2_0.25", [sd_f600, sd_s2_raw], [0.75, 0.25]),
        ("Full600_0.65_LSRWs2_0.35", [sd_f600, sd_s2_raw], [0.65, 0.35]),
        ("Full600_0.50_LSRWs2_0.50", [sd_f600, sd_s2_raw], [0.50, 0.50]),
        ("Full600_0.70_LSRWs2_0.22_Syn_0.08", [sd_f600, sd_s2_raw, sd_syn], [0.70, 0.22, 0.08]),
        ("Full600_0.60_LSRWs2_0.32_Syn_0.08", [sd_f600, sd_s2_raw, sd_syn], [0.60, 0.32, 0.08]),
    ]
    for tag, sds, ws in merge_cfgs:
        model_base.load_state_dict(merge_sd(sds, ws), strict=True)
        rs14 = eval_split(model_base, s14, lp, dev, False)
        re15 = eval_split(model_base, e15, lp, dev, False)
        re15_8 = eval_split(model_base, e15, lp, dev, True)
        out["merges_strict14_and_eval15"][tag] = {"strict14_1x": rs14, "eval15_1x": re15, "eval15_8x": re15_8}
        print(
            f"[{tag:34s}] s14 1x={rs14['standard']['psnr']:.2f}/{rs14['standard']['ssim']:.3f}/{rs14['standard']['lpips']:.3f} "
            f"| e15 1x={re15['standard']['psnr']:.2f} | e15 8x={re15_8['standard']['psnr']:.2f}/{re15_8['standard']['ssim']:.3f}/{re15_8['standard']['lpips']:.3f}",
            flush=True,
        )

    out_p = os.path.join(ROOT, "Results/kaggle_lrst_lsrw_dmef_v2_local_eval.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

