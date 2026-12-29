"""Items #5 & #9: Cross-Architecture Collapse-Fix Validation on MAIN 32.56M HybridMIRNet (Config D).

Runs 3 matched zero-leakage arms (20ep @ 128x128, LOL_split/train -> val35, s42) on the full
32,561,699-parameter HybridMIRNet CNN architecture (distinct from Restormer-hybrid L_RST):
  1. HMIR_IsupOnly   : w_gdiv=0.0
  2. HMIR_Unbounded  : w_gdiv=0.05, H_t=0.0
  3. HMIR_Bounded080 : w_gdiv=0.08, H_t=0.80

Saves Results/hybridmirnet_32m_btgd.json incrementally after every arm.
"""
import os, subprocess, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ROOT = r"d:\sip project submission"


def eval_arm_subprocess(name: str, od: str, out_p: str):
    """Evaluate best_model & latest_checkpoint in a fresh subprocess so parent never holds VRAM."""
    code = f"""
import json, os, sys
if os.name == 'nt':
    os.environ.setdefault('TORCH_HOME', r'D:\\torch_cache')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
sys.path.insert(0, r'{ROOT}')
sys.path.insert(0, os.path.join(r'{ROOT}', 'scripts'))
import lpips, torch
from evaluate_unified import build_datasets
from run_btgd_experiment import inspect_model
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
lp = lpips.LPIPS(net='alex').to(dev).eval()
ds = build_datasets(exclude_our485_md5=True)
v35, e15 = ds['val35'], ds['eval15']
out = json.load(open(r'{out_p}')) if os.path.isfile(r'{out_p}') else {{}}
best_p = os.path.join(r'{od}', 'checkpoints', 'best_model.pth')
r_v = inspect_model('D', best_p, v35, lp, dev)
r_e = inspect_model('D', best_p, e15, lp, dev)
out['{name}'] = {{'val35': r_v, 'eval15': r_e}}
last_p = os.path.join(r'{od}', 'checkpoints', 'latest_checkpoint.pth')
if os.path.isfile(last_p):
    out['{name}_ep20'] = {{
        'val35': inspect_model('D', last_p, v35, lp, dev),
        'eval15': inspect_model('D', last_p, e15, lp, dev),
    }}
with open(r'{out_p}', 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2)
print(
    f"=> [{name:16s}] val35 P={{r_v['psnr']:.2f}} S={{r_v['ssim']:.4f}} L={{r_v['lpips']:.4f}} "
    f"L_std={{r_v['L_std']:.4f}} H={{r_v['pixel_ent']:.3f}} H_mu={{r_v['mean_branch_ent']:.3f}} sat={{r_v['pct_max_gt_095']}}% ws={{r_v['ws_std']}}",
    flush=True,
)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def main():
    os.chdir(ROOT)
    base_dir = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\hmir_btgd"
    os.makedirs(base_dir, exist_ok=True)
    out_p = os.path.join(ROOT, "Results", "hybridmirnet_32m_btgd.json")

    arms = [
        ("HMIR_IsupOnly", []),
        ("HMIR_Unbounded", ["--gate_reg_weight", "0.05", "--gate_target_entropy", "0.0"]),
        ("HMIR_Bounded080", ["--gate_reg_weight", "0.08", "--gate_target_entropy", "0.80"]),
    ]
    for name, extra in arms:
        od = os.path.join(base_dir, name)
        best_p = os.path.join(od, "checkpoints", "best_model.pth")
        if not os.path.isfile(best_p):
            cmd = [
                sys.executable, "train_hybrid.py",
                "--config", "D",
                "--train_low", "data/LOL_split/train/low", "--train_high", "data/LOL_split/train/high",
                "--val_low", "data/LOL_split/val/low", "--val_high", "data/LOL_split/val/high",
                "--output_dir", od,
                "--epochs", "20", "--batch_size", "2", "--grad_accum", "4", "--patch_size", "128", "--grad_checkpoint",
                "--val_batch_size", "1",
                "--lr", "2e-4", "--warmup_epochs", "2", "--amp", "--cache_ram", "--channels_last", "--cudnn_benchmark",
                "--use_illum_attn", "--use_snr_prior", "--color_space", "srgb",
                "--illum_sup_weight", "0.5", "--illum_aux_weight", "0.2",
                "--val_every", "10", "--val_last_n", "5", "--seed", "42",
            ] + extra
            print(f"\n=== Training {name} (HybridMIRNet 32.56M, clean parent VRAM) ===", flush=True)
            subprocess.run(cmd, check=True)
        eval_arm_subprocess(name, od, out_p)


if __name__ == "__main__":
    main()

