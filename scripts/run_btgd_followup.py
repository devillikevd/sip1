"""Follow-up Bounded Target-Entropy Gate Diversity (L_btgd) Sweep on L_RST.

Extends Results/btgd_gate_ablation.json with:
  1. BTGD_3_Bounded080_s42 : w_gdiv=0.08, target=0.80, seed=42 (sweet-spot + monotonic H tracking)
  2. BTGD_0_IsupOnly_s123  : w_gdiv=0.0,               seed=123 (2-seed robustness check)
  3. BTGD_1_Unbounded_s123 : w_gdiv=0.05, target=0.0,  seed=123
  4. BTGD_2_Bounded055_s123: w_gdiv=0.08, target=0.55, seed=123

Saves Results/btgd_followup_sweep.json incrementally after every arm.
"""
import json, os, subprocess, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips, torch
from evaluate_unified import build_datasets
from run_btgd_experiment import inspect_model


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="alex").to(dev).eval()
    ds = build_datasets(exclude_our485_md5=True)
    v35, e15 = ds["val35"], ds["eval15"]

    base_dir = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\btgd_ablation"
    os.makedirs(base_dir, exist_ok=True)
    out_p = os.path.join(ROOT, "Results/btgd_followup_sweep.json")
    out = {}
    if os.path.isfile(out_p):
        with open(out_p, "r", encoding="utf-8") as f:
            out = json.load(f)

    arms = [
        ("BTGD_3_Bounded080_s42", "42", ["--gate_reg_weight", "0.08", "--gate_target_entropy", "0.80"]),
        ("BTGD_0_IsupOnly_s123", "123", []),
        ("BTGD_1_Unbounded_s123", "123", ["--gate_reg_weight", "0.05", "--gate_target_entropy", "0.0"]),
        ("BTGD_2_Bounded055_s123", "123", ["--gate_reg_weight", "0.08", "--gate_target_entropy", "0.55"]),
    ]

    for name, seed, extra in arms:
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
                "--val_every", "10", "--val_last_n", "5", "--seed", seed,
            ] + extra
            print(f"\n=== Training {name} (seed={seed}) ===", flush=True)
            subprocess.run(cmd, check=True)
        r_v = inspect_model("L_RST", best_p, v35, lp, dev)
        r_e = inspect_model("L_RST", best_p, e15, lp, dev)
        out[name] = {"seed": int(seed), "val35": r_v, "eval15": r_e}
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(
            f"=> [{name:22s}] val35 P={r_v['psnr']:.2f} S={r_v['ssim']:.4f} L={r_v['lpips']:.4f} | "
            f"eval15 P={r_e['psnr']:.2f} S={r_e['ssim']:.4f} L={r_e['lpips']:.4f} | "
            f"L_std={r_v['L_std']:.4f} ws_std={r_v['ws_std']} H={r_v['pixel_ent']:.3f} H_mu={r_v['mean_branch_ent']:.3f} max>0.95={r_v['pct_max_gt_095']}%",
            flush=True,
        )
        print(f"Updated {out_p}", flush=True)


if __name__ == "__main__":
    main()
