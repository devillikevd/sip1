"""Bounded Target-Entropy Gate Diversity (L_btgd) Ablation on L_RST.

Directly addresses peer-review finding that unbounded L_gdiv = H(W_s|p) - H(mu_W)
either leaves gates near-uniform (H=1.085) or drives them to near-binary one-hot
saturation (H=0.014-0.025, 95.5%-97.6% max>0.95).

Compares 3 matched zero-leakage L_RST arms (30ep @ 128x128, LOL_split/train -> val35, s42):
  1. BTGD_0_IsupOnly   : w_gdiv=0.0  (Retinex L supervision only)
  2. BTGD_1_Unbounded  : w_gdiv=0.05, target=0.0  (reproduces binary saturation)
  3. BTGD_2_Bounded055 : w_gdiv=0.08, target=0.55 ((H - 0.55)^2 - H(mu_W))
"""
import json, os, subprocess, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, numpy as np, torch
from evaluate_unified import build_datasets, compute_metrics, load_model_from_spec, load_rgb_np


def inspect_model(cfg, ckpt, pairs, lp, dev):
    m = load_model_from_spec(cfg, ckpt, dev, use_ema=False)
    ws_list, ls_list, ent_list, met = [], [], [], []
    with torch.no_grad():
        for lp_p, hp_p in pairs:
            inp, gt = load_rgb_np(lp_p), load_rgb_np(hp_p)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            out = m(x, return_dict=True)
            pred = out["enhanced"].float().clamp(0, 1).squeeze(0).cpu().numpy().transpose(1, 2, 0)
            met.append(compute_metrics(pred, gt, lp, dev))
            fw = out.get("fusion_weights")
            if isinstance(fw, dict) and fw.get("spatial_weights") is not None:
                w = fw["spatial_weights"].float().clamp(1e-6, 1.0)
                ws_list.append(w.cpu().numpy())
                ent_list.append(float(-(w * torch.log(w)).sum(dim=1).mean().item()))
            if out.get("illumination_map") is not None:
                ls_list.append(out["illumination_map"].float().cpu().numpy())
    del m; torch.cuda.empty_cache()
    res = {k: round(float(np.mean([r[k] for r in met])), 4) for k in met[0]}
    wa = np.concatenate([x.reshape(3, -1) for x in ws_list], axis=1)
    wmax = wa.max(axis=0)
    mu = wa.mean(axis=1)
    res.update({
        "ws_mean": [round(float(x), 3) for x in mu],
        "ws_std": [round(float(wa[i].std()), 4) for i in range(3)],
        "mean_branch_ent": round(float(-(np.clip(mu, 1e-6, 1.0) * np.log(np.clip(mu, 1e-6, 1.0))).sum()), 4),
        "pct_lt_002": round(100.0 * float((wa < 0.02).mean()), 2),
        "pct_gt_098": round(100.0 * float((wa > 0.98).mean()), 2),
        "pct_max_gt_095": round(100.0 * float((wmax > 0.95).mean()), 2),
        "pixel_ent": round(float(np.mean(ent_list)), 4),
        "ent_max": round(float(np.log(3.0)), 4),
    })
    la = np.concatenate([x.ravel() for x in ls_list])
    res["L_std"] = round(float(la.std()), 4)
    return res


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    v35 = build_datasets(exclude_our485_md5=True)["val35"]
    e15 = build_datasets(exclude_our485_md5=True)["eval15"]

    base_dir = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\btgd_ablation"
    os.makedirs(base_dir, exist_ok=True)
    arms = [
        ("BTGD_0_IsupOnly", []),
        ("BTGD_1_Unbounded", ["--gate_reg_weight", "0.05", "--gate_target_entropy", "0.0"]),
        ("BTGD_2_Bounded055", ["--gate_reg_weight", "0.08", "--gate_target_entropy", "0.55"]),
    ]
    out = {}
    for name, extra in arms:
        od = os.path.join(base_dir, name)
        best_p = os.path.join(od, "checkpoints", "best_model.pth")
        if not os.path.isfile(best_p):
            cmd = [
                sys.executable, "train_hybrid.py",
                "--config", "L_RST",
                "--train_low", "data/LOL_split/train/low", "--train_high", "data/LOL_split/train/high",
                "--val_low", "data/LOL_split/val/low", "--val_high", "data/LOL_split/val/high",
                "--output_dir", od,
                "--epochs", "30", "--batch_size", "4", "--grad_accum", "2", "--patch_size", "128",
                "--lr", "3e-4", "--warmup_epochs", "2", "--amp", "--cache_ram", "--channels_last", "--cudnn_benchmark",
                "--use_illum_attn", "--use_snr_prior", "--color_space", "srgb",
                "--illum_sup_weight", "0.5", "--illum_aux_weight", "0.2",
                "--val_every", "10", "--val_last_n", "5", "--seed", "42",
            ] + extra
            print(f"Training {name}...", flush=True)
            subprocess.run(cmd, check=True)
        r_v = inspect_model("L_RST", best_p, v35, lp, dev)
        r_e = inspect_model("L_RST", best_p, e15, lp, dev)
        out[name] = {"val35": r_v, "eval15": r_e}
        print(
            f"=> [{name:18s}] val35 P={r_v['psnr']:.2f} S={r_v['ssim']:.4f} L={r_v['lpips']:.4f} | "
            f"eval15 P={r_e['psnr']:.2f} S={r_e['ssim']:.4f} L={r_e['lpips']:.4f} | "
            f"L_std={r_v['L_std']:.4f} ws_std={r_v['ws_std']} H={r_v['pixel_ent']:.3f} H_mu={r_v['mean_branch_ent']:.3f} max>0.95={r_v['pct_max_gt_095']}%",
            flush=True,
        )

    out_p = os.path.join(ROOT, "Results/btgd_gate_ablation.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()

