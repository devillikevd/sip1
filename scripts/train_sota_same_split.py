"""Train & evaluate official Retinexformer and SNR-Net under our exact LOL_split (450 train / 35 val).

Ensures a strictly fair, same-split, same-budget (40 epochs, 128x128, effective batch 8)
baseline comparison alongside official pretrained checkpoints.
"""

import argparse
import csv
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import LoLDataset, PairedRandomPatchDataset
from losses import SSIMLoss
from scripts.evaluate_unified import build_datasets, evaluate_pairs


def compute_snr_mask_batch(x: torch.Tensor) -> torch.Tensor:
    """Exact SNR-Net mask calculation from Video_base_model3.py (5x5 box blur)."""
    # x: (B, 3, H, W) in [0, 1]
    np_imgs = (x.detach().cpu().permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255)
    blurs = np.stack([cv2.blur(im, (5, 5)) / 255.0 for im in np_imgs], axis=0)
    nf = torch.from_numpy(blurs).permute(0, 3, 1, 2).to(x.device, dtype=x.dtype)
    dark = x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
    light = nf[:, 0:1] * 0.299 + nf[:, 1:2] * 0.587 + nf[:, 2:3] * 0.114
    noise = torch.abs(dark - light)
    mask = torch.div(light, noise + 0.0001)
    b, _, h, w = mask.shape
    mask_max = torch.max(mask.view(b, -1), dim=1)[0].view(b, 1, 1, 1).expand(b, 1, h, w)
    mask = torch.clamp(mask / (mask_max + 0.0001), 0.0, 1.0).float()
    return mask


class SNRNetWrapper(nn.Module):
    """Wraps low_light_transformer so forward(x) works seamlessly with evaluate_pairs."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = x.float()
            _, _, h0, w0 = x.shape
            ph = (16 - h0 % 16) % 16
            pw = (16 - w0 % 16) % 16
            x_in = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
            mask = compute_snr_mask_batch(x_in)
            out = self.core(x_in, mask)
            return out[:, :, :h0, :w0]


class RetinexformerWrapper(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h0, w0 = x.shape
        ph = (8 - h0 % 8) % 8
        pw = (8 - w0 % 8) % 8
        x_in = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        out = self.core(x_in)
        return out[:, :, :h0, :w0]


def build_sota_model(name: str, device: torch.device) -> nn.Module:
    if name == "retinexformer":
        rf_root = os.path.join(ROOT, "external", "Retinexformer")
        if rf_root not in sys.path:
            sys.path.insert(0, rf_root)
        spec = importlib.util.spec_from_file_location(
            "Retinexformer_arch",
            os.path.join(rf_root, "basicsr", "models", "archs", "Retinexformer_arch.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        core = mod.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
        return RetinexformerWrapper(core).to(device)
    elif name == "snrnet":
        snr_root = os.path.join(ROOT, "external", "SNR-Net")
        saved_models = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "models" or k.startswith("models.")}
        sys.path.insert(0, snr_root)
        try:
            from models.archs.low_light_transformer import low_light_transformer
            core = low_light_transformer(
                nf=64, nframes=5, groups=8, front_RBs=1, back_RBs=1, predeblur=True, HR_in=True, w_TSA=True
            )
        finally:
            if sys.path[0] == snr_root:
                sys.path.pop(0)
            for k in [k for k in list(sys.modules) if k == "models" or k.startswith("models.")]:
                sys.modules.pop(k, None)
            sys.modules.update(saved_models)
        return SNRNetWrapper(core).to(device)
    raise ValueError(f"Unknown SOTA model: {name}")


def train_one(name: str, epochs: int = 40, seed: int = 42, device: torch.device = torch.device("cuda")):
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = os.path.join(ROOT, "experiments", f"p4_samesplit_{name}_40ep")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best_model.pth")

    model = build_sota_model(name, device)
    n_params = sum(p.numel() for p in model.parameters())
    if os.path.isfile(best_path):
        print(f"\n=== Found existing {best_path}, skipping training for {name} ===", flush=True)
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        return model, n_params
    print(f"\n=== Training {name} ({n_params/1e6:.2f}M params) for {epochs} epochs ===", flush=True)

    train_ds = PairedRandomPatchDataset(
        os.path.join(ROOT, "data/LOL_split/train/low"),
        os.path.join(ROOT, "data/LOL_split/train/high"),
        patch_size=128,
        augment=True,
        cache_ram=True,
    )
    val_ds = LoLDataset(
        os.path.join(ROOT, "data/LOL_split/val/low"),
        os.path.join(ROOT, "data/LOL_split/val/high"),
        img_size=None,
        mode="full",
        cache_ram=True,
    )

    bs = 2 if name == "snrnet" else 4
    accum = 8 // bs
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    warmup = 3
    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / max(1, epochs - warmup)
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = False
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ssim_loss = SSIMLoss().to(device)

    best_psnr = -1.0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for step, batch in enumerate(train_loader):
            low = batch[0].to(device, non_blocking=True)
            high = batch[1].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(low).clamp(0.0, 1.0)
                loss = (F.l1_loss(pred, high) + 0.1 * ssim_loss(pred, high)) / accum
            scaler.scale(loss).backward()
            ep_loss += loss.item() * accum
            if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        sched.step()

        if ep % 10 == 0 or ep > epochs - 10:
            model.eval()
            psnrs = []
            with torch.no_grad():
                for batch in val_loader:
                    low = batch[0].to(device)
                    high = batch[1].to(device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        pred = model(low).clamp(0.0, 1.0)
                    mse = torch.mean((pred.float() - high.float()) ** 2).item()
                    psnrs.append(10.0 * np.log10(1.0 / max(mse, 1e-10)))
            val_psnr = float(np.mean(psnrs))
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_psnr": val_psnr}, best_path)
            print(f"  [{name}] Ep {ep:2d}/{epochs} | loss={ep_loss/len(train_loader):.4f} | val35 PSNR={val_psnr:.2f} (best={best_psnr:.2f}) | {time.time()-t0:.0f}s", flush=True)
        elif ep % 5 == 0:
            print(f"  [{name}] Ep {ep:2d}/{epochs} | loss={ep_loss/len(train_loader):.4f} | {time.time()-t0:.0f}s", flush=True)

    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, n_params


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["retinexformer", "snrnet"])
    p.add_argument("--epochs", type=int, default=40)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    datasets = build_datasets(exclude_our485_md5=True)
    splits = ["val35", "eval15", "lolv2_real_gt_dedup", "lolv2_syn"]

    results = {}
    csv_rows = []
    for name in args.models:
        model, n_params = train_one(name, epochs=args.epochs, seed=42, device=device)
        label = f"{name}_SameSplit_{args.epochs}ep"
        results[label] = {"params": n_params}
        for sname in splits:
            res = evaluate_pairs(model, datasets[sname], device, lpips_fn, use_tta=False)
            results[label][sname] = res
            for proto in ("standard", "gt_mean"):
                m = res[proto]
                print(
                    f"  [{label} | {sname} ({res['n_images']}) | {proto:8s}] "
                    f"PSNR={m['psnr']:.2f}  SSIM={m['ssim']:.4f}  LPIPS={m['lpips']:.4f}  dE76={m['de76']:.2f}",
                    flush=True,
                )
                csv_rows.append({
                    "model": label,
                    "params_m": round(n_params / 1e6, 2),
                    "split": sname,
                    "n_images": res["n_images"],
                    "protocol": proto,
                    "psnr": round(m["psnr"], 4),
                    "ssim": round(m["ssim"], 4),
                    "lpips": round(m["lpips"], 4),
                    "de76": round(m["de76"], 4),
                    "bright_err": round(m["bright_err"], 5),
                })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase4_samesplit_sota.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ROOT, "results", "phase4_samesplit_sota.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "params_m", "split", "n_images", "protocol", "psnr", "ssim", "lpips", "de76", "bright_err"])
        w.writeheader()
        w.writerows(csv_rows)
    with open(os.path.join(ROOT, "results", "phase4_samesplit_sota.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 4 Same-Split SOTA Baseline Comparison (40ep, 128x128, LOL_split/train)\n\n")
        f.write("| Model | Params (M) | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔE76 ↓ | BrightErr |\n")
        f.write("|---|---:|---|---|---:|---:|---:|---:|---:|\n")
        for r in csv_rows:
            f.write(
                f"| {r['model']} | {r['params_m']:.2f} | {r['split']} ({r['n_images']}) | {r['protocol']} | "
                f"{r['psnr']:.2f} | {r['ssim']:.4f} | {r['lpips']:.4f} | {r['de76']:.2f} | {r['bright_err']:+.4f} |\n"
            )
    print("\nSaved results/phase4_samesplit_sota.{json,csv,md}")


if __name__ == "__main__":
    main()

