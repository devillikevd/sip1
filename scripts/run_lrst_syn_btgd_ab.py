"""Direct A/B test on LOL-v2 Synthetic (n=100): L_btgd (H_t=0.80) vs unbounded w_gdiv=0.005.

Starts from the exact same checkpoint as local_lrst_lolv2syn_polish
(experiments/kaggle_outputs_lrst_lolv2syn/.../best_model.pth), same 850/50 val50 split,
same 10ep @ 256x256, same Charbonnier+0.25*SSIM, lr=2e-5->1e-6, EMA=0.995, seed=42 —
changing ONLY the gate regularizer from w_gdiv=0.005 to L_btgd (w_gdiv=0.08, H_t=0.80).

Evaluates 1x + 8x TTA, gate entropy / saturation, and sigma=0.05 noise robustness on LOL-v2 Syn.
Saves Results/lrst_lolv2syn_btgd_ab.json.
"""
import json
import os
import subprocess
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def main():
    os.chdir(ROOT)
    init_ck = "experiments/kaggle_outputs_lrst_lolv2syn/sip1/experiments/kaggle_lrst_lolv2syn/checkpoints/best_model.pth"
    ctrl_ck = "experiments/local_lrst_lolv2syn_polish/checkpoints/best_model.pth"
    assert os.path.isfile(init_ck), f"Missing init ckpt: {init_ck}"
    assert os.path.isdir("data/LOLv2_Syn_split/train/low"), "Missing data/LOLv2_Syn_split"

    od = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\syn_btgd_ab"
    best_p = os.path.join(od, "checkpoints", "best_model.pth")
    if not os.path.isfile(best_p):
        cmd = [
            sys.executable, "train_hybrid.py",
            "--config", "L_RST",
            "--train_low", "data/LOLv2_Syn_split/train/low", "--train_high", "data/LOLv2_Syn_split/train/high",
            "--val_low", "data/LOLv2_Syn_split/val/low", "--val_high", "data/LOLv2_Syn_split/val/high",
            "--output_dir", od,
            "--init_weights", init_ck,
            "--epochs", "10", "--batch_size", "2", "--grad_accum", "4", "--patch_size", "256",
            "--lr", "2e-5", "--min_lr", "1e-6", "--warmup_epochs", "1",
            "--l1_weight", "1.0", "--ssim_weight", "0.25", "--color_weight", "0.0", "--smooth_weight", "0.05",
            "--use_charbonnier", "--rot90",
            "--use_illum_attn", "--use_snr_prior", "--color_space", "srgb",
            "--illum_sup_weight", "0.1", "--illum_aux_weight", "0.05",
            "--gate_reg_weight", "0.08", "--gate_target_entropy", "0.80",
            "--ema_decay", "0.995", "--amp", "--cache_ram", "--channels_last", "--cudnn_benchmark",
            "--val_every", "2", "--val_last_n", "5", "--seed", "42",
        ]
        print("=== Training L_RST LOL-v2 Syn A/B with L_btgd (H_t=0.80) ===", flush=True)
        subprocess.run(cmd, check=True)

    # Fresh eval subprocess
    code = f"""
import json, os, sys
if os.name == 'nt':
    os.environ.setdefault('TORCH_HOME', r'D:\\torch_cache')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
sys.path.insert(0, r'{ROOT}')
sys.path.insert(0, os.path.join(r'{ROOT}', 'scripts'))
import lpips, numpy as np, torch
from evaluate_unified import build_datasets, compute_metrics, load_model_from_spec, load_rgb_np
from eval_btgd_multinoise_and_syn_audit import eval_per_image, gate_audit
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
lp = lpips.LPIPS(net='alex').to(dev).eval()
syn = list(build_datasets(exclude_our485_md5=True)['lolv2_syn'])
out = {{}}
for tag, ck in [
    ('Ctrl_wgdiv_0005', r'{ctrl_ck}'),
    ('Treat_Lbtgd_080_best', r'{best_p}'),
    ('Treat_Lbtgd_080_ep10', os.path.join(r'{od}', 'checkpoints', 'latest_checkpoint.pth')),
]:
    if not os.path.isfile(ck):
        continue
    m = load_model_from_spec('L_RST', ck, dev, use_ema=False)
    clean_rows = eval_per_image(m, syn, lp, dev, sigma=0.0)
    noise_rows = eval_per_image(m, syn, lp, dev, sigma=0.05)
    del m; torch.cuda.empty_cache()
    aud = gate_audit(ck, syn, dev, use_ema=False)
    out[tag] = {{
        'clean_1x': {{k: round(float(np.mean([r[k] for r in clean_rows])), 4) for k in clean_rows[0]}},
        'gauss005_1x': {{k: round(float(np.mean([r[k] for r in noise_rows])), 4) for k in noise_rows[0]}},
        'gate_audit': aud,
    }}
    print(tag, out[tag], flush=True)
with open(r'Results/lrst_lolv2syn_btgd_ab.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    main()
