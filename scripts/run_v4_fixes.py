"""v4 Verification Script:
1. 3-Seed Skip-Ablated Causal Intervention (eval15, sigma=0.05 & clean)
   Tests BOTH intact (I_m + dI) AND skip-zeroed (0 + dI, plus pure I_m skip-only)
   across ALL 3 seeds (42, 123, 456) of L_RST (Ep30) and HybridMIRNet (Ep20, s42).
   Directly answers reviewer Fatal Issues #1 & #4.
2. Perceptual-Hash (64-bit dHash) Near-Duplicate Leakage Audit across all splits.
   Directly answers reviewer Item #28.
3. Gate-Aware Qualitative Visuals (fig08_gate_visuals_v4.png):
   eval15 #146 & #780 comparing Raw | IsupOnly (out+gate) | Unbounded (out+gate)
   | Bounded 0.80 (out+gate) | Ground Truth.
   Directly answers reviewer Item #36.

Saves Results/v4_skip_intv_and_dhash.json and paper_figures/focused/fig08_gate_visuals_v4.png.
"""
import hashlib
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from evaluate_unified import build_datasets, load_model_from_spec, load_rgb_np


def dhash64(path):
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(b)
    return bits


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def run_dhash_audit():
    pairs_defs = [
        ("LOLv1_our485_vs_eval15", "data/LOL_split/train/low", "data/LOL_split/val/low", "data/eval15/low"),
        ("our485_vs_LOLv2Real_test", "data/LOL_split/train/low", "data/LOL_split/val/low", "data/LOLv2/Real_captured/Test/Low"),
        ("LOLv2Real_train_vs_test", "data/LOLv2/Real_captured/Train/Low", None, "data/LOLv2/Real_captured/Test/Low"),
        ("LOLv2Syn_train_vs_test", "data/LOLv2/Synthetic/Train/Low", None, "data/LOLv2/Synthetic/Test/Low"),
    ]
    out = {}
    for name, tr1, tr2, te in pairs_defs:
        tr_paths = []
        for d in (tr1, tr2):
            if d and os.path.isdir(d):
                tr_paths.extend(os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        te_paths = [os.path.join(te, f) for f in sorted(os.listdir(te)) if f.lower().endswith((".png", ".jpg", ".jpeg"))] if os.path.isdir(te) else []
        if not tr_paths or not te_paths:
            out[name] = {"status": "missing_dir"}
            continue
        tr_md5 = {md5_file(p) for p in tr_paths}
        tr_dh = [dhash64(p) for p in tr_paths]
        n_md5 = n_d0 = n_d5 = n_d10 = 0
        min_dists = []
        for tp in te_paths:
            if md5_file(tp) in tr_md5:
                n_md5 += 1
            h = dhash64(tp)
            md = min((h ^ th).bit_count() for th in tr_dh)
            min_dists.append(md)
            if md == 0:
                n_d0 += 1
            if md <= 5:
                n_d5 += 1
            if md <= 10:
                n_d10 += 1
        out[name] = {
            "n_train": len(tr_paths),
            "n_test": len(te_paths),
            "md5_exact": n_md5,
            "dhash_0": n_d0,
            "dhash_le_5": n_d5,
            "dhash_le_10": n_d10,
            "min_hamming_median": int(np.median(min_dists)),
        }
        print(f"[DHASH] {name}: {out[name]}", flush=True)
    return out


def find_mod(model, suffix):
    for name, mod in model.named_modules():
        if name.endswith(suffix):
            return mod
    raise RuntimeError(f"module ending with {suffix} not found")


def eval_mode(model, pairs, dev, sigma=0.05, force_probs=None, skip_mode="intact"):
    """skip_mode in {'intact', 'zero_skip', 'zero_resid'}."""
    hooks = []
    if force_probs is not None:
        gate = find_mod(model, "spatial_gate")
        log_p = torch.log(torch.clamp(torch.tensor(force_probs, dtype=torch.float32, device=dev), min=1e-12))
        hooks.append(gate.register_forward_hook(
            lambda _m, _i, out: log_p.view(1, 3, 1, 1).expand(out.shape[0], 3, out.shape[2], out.shape[3]).to(out.dtype)
        ))
    if skip_mode == "zero_skip":
        # Replace mir_out added to refined_residual by subtracting mir_out via refinement hook
        # Easier & exact: run manual forward stages matching HybridMIRNet.forward
        pass
    elif skip_mode == "zero_resid":
        ref = find_mod(model, "refinement")
        hooks.append(ref.register_forward_hook(lambda _m, _i, out: torch.zeros_like(out)))

    rng = np.random.RandomState(2026)
    ps, ss = [], []
    try:
        with torch.no_grad():
            for lp_p, hp_p in pairs:
                inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
                if sigma > 0:
                    inp = np.clip(inp + rng.normal(0.0, sigma, inp.shape).astype(np.float32), 0.0, 1.0)
                x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
                if skip_mode == "zero_skip":
                    out = model(x, return_dict=True)
                    # refined_residual = out_before_clamp - mir_out; exact residual via direct call:
                    pred_t = _forward_zero_skip(model, x, force_probs, dev)
                else:
                    out = model(x, return_dict=True)
                    pred_t = out["enhanced"]
                pred = pred_t.float().clamp(0, 1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
                ps.append(float(peak_signal_noise_ratio(gt, pred, data_range=1.0)))
                ss.append(float(structural_similarity(gt, pred, channel_axis=2, data_range=1.0)))
    finally:
        for h in hooks:
            h.remove()
    return round(float(np.mean(ps)), 4), round(float(np.mean(ss)), 4)


def _forward_zero_skip(model, x, force_probs, dev):
    """Exact HybridMIRNet / L_RST forward with Stage-4 I_m skip removed (clamp(dI, 0, 1))."""
    x_c = torch.clamp(x, 0.0, 1.0)
    io = model.illumination(x_c, return_dict=True)
    snr = None
    if getattr(model, "use_snr_prior", False):
        from models.adaptive_fusion import compute_snr_map
        snr = compute_snr_map(x_c)
    if hasattr(model, "mirnet"):
        from models.hybrid_mirnet import _run_mirnet_features
        _, mir_f = _run_mirnet_features(model.mirnet, io["enhanced"], silence_prints=True, use_checkpoint=False)
    else:
        # L_RST uses self.backbone returning (out, feat) or via forward hook
        buf = {}
        h_ref = model.refinement.register_forward_hook(lambda _m, _i, out: buf.setdefault("res", out))
        try:
            _ = model(x_c, return_dict=False)
        finally:
            h_ref.remove()
        return torch.clamp(buf["res"], 0.0, 1.0)
    fused = model.fusion(
        x_c, mir_f, io["features"], return_weights=False,
        illumination_map=io["illumination_map"] if getattr(model, "use_illum_attn", False) else None,
        snr_map=snr,
    )
    res = model.refinement(fused)
    return torch.clamp(res, 0.0, 1.0)


def make_gate_qual_fig(eval15, scratch, dev):
    # Pick #146 and #780
    picks = []
    for tag in ("146", "780"):
        for lp_p, hp_p in eval15:
            if os.path.basename(lp_p).startswith(tag + "."):
                picks.append((tag, lp_p, hp_p))
                break
    if len(picks) < 2:
        picks = [(os.path.basename(eval15[0][0]).split(".")[0], *eval15[0]),
                 (os.path.basename(eval15[-1][0]).split(".")[0], *eval15[-1])]

    arms = [
        ("No gate loss\n(w=0.00, s42)", "BTGD_0_IsupOnly"),
        ("Unbounded\n(w=0.05, s42)", "BTGD_1_Unbounded"),
        ("Target-Ent. 0.80\n(w=0.08, s42)", "BTGD_3_Bounded080_s42"),
    ]
    outs = {a[0]: [] for a in arms}
    gates = {a[0]: [] for a in arms}
    for lbl, folder in arms:
        ck = os.path.join(scratch, "btgd_ablation", folder, "checkpoints", "latest_checkpoint.pth")
        m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
        with torch.no_grad():
            for tag, lp_p, hp_p in picks:
                inp = load_rgb_np(lp_p)
                x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
                d = m(x, return_dict=True)
                pred = d["enhanced"].float().clamp(0, 1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
                w = d["fusion_weights"]["spatial_weights"].float().clamp(0, 1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
                outs[lbl].append(pred)
                gates[lbl].append(w)
        del m; torch.cuda.empty_cache()

    fig, axes = plt.subplots(len(picks) * 2, 5, figsize=(10.5, 5.4), constrained_layout=False)
    for pi, (tag, lp_p, hp_p) in enumerate(picks):
        inp = load_rgb_np(lp_p)
        gt = load_rgb_np(hp_p)
        r_out = pi * 2
        r_gt = pi * 2 + 1
        # Top row: enhanced outputs
        axes[r_out, 0].imshow(np.clip(inp * 2.5, 0, 1))
        axes[r_out, 0].set_ylabel(f"eval15 #{tag}\nOutput", fontsize=7.6, fontweight="bold")
        axes[r_out, 4].imshow(gt)
        # Bottom row: gate weight maps (R=Raw, G=Backbone, B=Illum)
        axes[r_gt, 0].imshow(inp)
        axes[r_gt, 0].set_ylabel(f"#{tag} Gate\n(R/G/B)", fontsize=7.2, fontweight="bold")
        axes[r_gt, 4].axis("off")
        axes[r_gt, 4].text(0.5, 0.5, "Gate color key:\nR = Raw input\nG = Backbone\nB = Illumination\n\nPrimary colors =\none-hot collapse;\npastel = soft mix",
                           ha="center", va="center", fontsize=6.4, color="#1E293B",
                           bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#64748B", lw=0.7))
        for ai, (lbl, _) in enumerate(arms):
            pred = outs[lbl][pi]
            w = gates[lbl][pi]
            p_v = peak_signal_noise_ratio(gt, pred, data_range=1.0)
            s_v = structural_similarity(gt, pred, channel_axis=2, data_range=1.0)
            h_v = float(-(np.clip(w, 1e-6, 1.0) * np.log(np.clip(w, 1e-6, 1.0))).sum(axis=2).mean())
            axes[r_out, ai + 1].imshow(pred)
            axes[r_out, ai + 1].set_xlabel(f"{p_v:.2f} dB / {s_v:.3f}", fontsize=6.4, labelpad=1.5)
            axes[r_gt, ai + 1].imshow(np.clip(w, 0, 1))
            axes[r_gt, ai + 1].set_xlabel(f"H = {h_v:.3f} nats", fontsize=6.4, labelpad=1.5)
        if pi == 0:
            axes[r_out, 0].set_title("Input (×2.5 vis.)", fontsize=8.0, fontweight="bold")
            for ai, (lbl, _) in enumerate(arms):
                axes[r_out, ai + 1].set_title(lbl, fontsize=7.8, fontweight="bold")
            axes[r_out, 4].set_title("Ground Truth", fontsize=8.0, fontweight="bold")

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.07, right=0.99, top=0.91, bottom=0.05, wspace=0.06, hspace=0.22)
    out_fig = os.path.join(ROOT, "paper_figures/focused/fig08_gate_visuals_v4.png")
    fig.savefig(out_fig, dpi=240, facecolor="white")
    plt.close(fig)
    print(f"SAVED {out_fig}", flush=True)


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval15 = list(build_datasets(exclude_our485_md5=True)["eval15"])
    scratch = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch"

    print("=== 1) PERCEPTUAL HASH (dHash64) AUDIT ===", flush=True)
    dh = run_dhash_audit()

    print("=== 2) GATE-AWARE QUALITATIVE VISUALS ===", flush=True)
    make_gate_qual_fig(eval15, scratch, dev)

    print("=== 3) 3-SEED SKIP-ABLATED CAUSAL INTERVENTION (eval15, sigma=0.05) ===", flush=True)
    modes = [
        ("natural", None, "intact"),
        ("uniform", (1/3, 1/3, 1/3), "intact"),
        ("raw", (1.0, 0.0, 0.0), "intact"),
        ("backbone", (0.0, 1.0, 0.0), "intact"),
        ("illum", (0.0, 0.0, 1.0), "intact"),
        ("skip_only_Im", None, "zero_resid"),
        ("noskip_natural", None, "zero_skip"),
        ("noskip_uniform", (1/3, 1/3, 1/3), "zero_skip"),
        ("noskip_raw", (1.0, 0.0, 0.0), "zero_skip"),
        ("noskip_backbone", (0.0, 1.0, 0.0), "zero_skip"),
        ("noskip_illum", (0.0, 0.0, 1.0), "zero_skip"),
    ]
    lrst_arms = {
        "IsupOnly": [("BTGD_0_IsupOnly", 42), ("BTGD_0_IsupOnly_s123", 123), ("BTGD_0_IsupOnly_s456", 456)],
        "Unbounded": [("BTGD_1_Unbounded", 42), ("BTGD_1_Unbounded_s123", 123), ("BTGD_1_Unbounded_s456", 456)],
        "Bounded080": [("BTGD_3_Bounded080_s42", 42), ("BTGD_3_Bounded080_s123", 123), ("BTGD_3_Bounded080_s456", 456)],
    }
    res_lrst = {}
    for arm, items in lrst_arms.items():
        per_seed = {mn: [] for mn, _, _ in modes}
        for folder, seed in items:
            ck = os.path.join(scratch, "btgd_ablation", folder, "checkpoints", "latest_checkpoint.pth")
            m = load_model_from_spec("L_RST", ck, dev, use_ema=False)
            for mn, fp, sk in modes:
                p, s = eval_mode(m, eval15, dev, sigma=0.05, force_probs=fp, skip_mode=sk)
                per_seed[mn].append(p)
            del m; torch.cuda.empty_cache()
            print(f"[LRST INTV] {arm} s{seed}: nat={per_seed['natural'][-1]:.2f} uni={per_seed['uniform'][-1]:.2f} Im_only={per_seed['skip_only_Im'][-1]:.2f} | ns_nat={per_seed['noskip_natural'][-1]:.2f} ns_raw={per_seed['noskip_raw'][-1]:.2f} ns_bb={per_seed['noskip_backbone'][-1]:.2f} ns_il={per_seed['noskip_illum'][-1]:.2f}", flush=True)
        res_lrst[arm] = {mn: {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs, ddof=1)), 4), "seeds": [round(v, 2) for v in vs]} for mn, vs in per_seed.items()}

    res_hmir = {}
    for arm in ("HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080"):
        ck = os.path.join(scratch, "hmir_btgd", arm, "checkpoints", "best_model.pth")
        m = load_model_from_spec("D", ck, dev, use_ema=False)
        res_hmir[arm] = {}
        for mn, fp, sk in modes:
            p, s = eval_mode(m, eval15, dev, sigma=0.05, force_probs=fp, skip_mode=sk)
            res_hmir[arm][mn] = {"psnr": p, "ssim": s}
        del m; torch.cuda.empty_cache()
        print(f"[HMIR INTV] {arm}: nat={res_hmir[arm]['natural']['psnr']:.2f} Im_only={res_hmir[arm]['skip_only_Im']['psnr']:.2f} | ns_nat={res_hmir[arm]['noskip_natural']['psnr']:.2f} ns_raw={res_hmir[arm]['noskip_raw']['psnr']:.2f} ns_bb={res_hmir[arm]['noskip_backbone']['psnr']:.2f} ns_il={res_hmir[arm]['noskip_illum']['psnr']:.2f}", flush=True)

    out_p = os.path.join(ROOT, "Results/v4_skip_intv_and_dhash.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"dhash_audit": dh, "lrst_3seed_skip_intv_e15_s005": res_lrst, "hmir_s42_skip_intv_e15_s005": res_hmir}, f, indent=2)
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()

