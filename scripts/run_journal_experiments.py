"""Resumable orchestrator for journal-grade controlled ablations & clean 130-epoch runs.

Suites:
  - multiseed_bc : Config B & C for seeds 123 and 456 (15 epochs, LOL_split, val35 selection)
  - controls     : Config E (No Curve), F (Uniform Avg), G (Concat 1x1) (15 epochs, LOL_split)
  - clean130_b   : Clean 3-phase 130-epoch Config B trained on LOL_split/train, selected on val35
  - clean130_d   : Clean 3-phase 130-epoch Config D trained on LOL_split/train, selected on val35
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.path.join(ROOT, "train_hybrid.py")


def is_finished(out_dir: str, target_epochs: int) -> bool:
    summary_p = os.path.join(out_dir, "training_summary.json")
    best_p = os.path.join(out_dir, "checkpoints", "best_model.pth")
    if not (os.path.isfile(summary_p) and os.path.isfile(best_p)):
        return False
    with open(summary_p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return int(data.get("final_epoch", 0)) >= target_epochs


def run_stage(
    cfg: str,
    out_rel: str,
    epochs: int,
    seed: int = 42,
    batch_size: int = 4,
    patch_size: int = 128,
    grad_accum: int = 1,
    lr: float = 2e-4,
    l1_w: float = 1.0,
    ssim_w: float = 0.25,
    color_w: float = 0.10,
    smooth_w: float = 0.05,
    perc_w: float = 0.0,
    init_weights: str | None = None,
):
    out_dir = os.path.join(ROOT, out_rel)
    if is_finished(out_dir, epochs):
        print(f"[SKIP] {out_rel} already finished ({epochs} epochs).")
        return

    cmd = [
        sys.executable,
        TRAIN_SCRIPT,
        "--config", cfg,
        "--train_low", os.path.join(ROOT, "data/LOL_split/train/low"),
        "--train_high", os.path.join(ROOT, "data/LOL_split/train/high"),
        "--val_low", os.path.join(ROOT, "data/LOL_split/val/low"),
        "--val_high", os.path.join(ROOT, "data/LOL_split/val/high"),
        "--output_dir", out_dir,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--patch_size", str(patch_size),
        "--grad_accum", str(grad_accum),
        "--lr", str(lr),
        "--l1_weight", str(l1_w),
        "--ssim_weight", str(ssim_w),
        "--color_weight", str(color_w),
        "--smooth_weight", str(smooth_w),
        "--perceptual_weight", str(perc_w),
        "--seed", str(seed),
        "--amp",
        "--cache_ram",
    ]
    latest_ckpt = os.path.join(out_dir, "checkpoints", "latest_checkpoint.pth")
    if os.path.isfile(latest_ckpt):
        print(f"[RESUME] {out_rel} from {latest_ckpt}")
        cmd.extend(["--resume", latest_ckpt])
    elif init_weights is not None:
        init_full = os.path.join(ROOT, init_weights)
        if not os.path.isfile(init_full):
            raise FileNotFoundError(f"Missing init_weights: {init_full}")
        cmd.extend(["--init_weights", init_full])

    print(f"[RUN] Config={cfg} seed={seed} epochs={epochs} -> {out_rel}")
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed for {out_rel} with exit code {proc.returncode}")


def run_130_schedule(cfg: str, prefix: str, seed: int = 42):
    p1 = f"experiments/{prefix}_stage1"
    p2 = f"experiments/{prefix}_stage2"
    p3 = f"experiments/{prefix}"
    run_stage(
        cfg=cfg, out_rel=p1, epochs=100, seed=seed,
        batch_size=4, patch_size=128, grad_accum=1, lr=2e-4,
        l1_w=1.0, ssim_w=0.25, color_w=0.10, smooth_w=0.05, perc_w=0.0,
    )
    run_stage(
        cfg=cfg, out_rel=p2, epochs=15, seed=seed,
        batch_size=1, patch_size=192, grad_accum=4, lr=5e-5,
        l1_w=1.0, ssim_w=0.35, color_w=0.15, smooth_w=0.50, perc_w=0.05,
        init_weights=f"{p1}/checkpoints/best_model.pth",
    )
    run_stage(
        cfg=cfg, out_rel=p3, epochs=15, seed=seed,
        batch_size=1, patch_size=192, grad_accum=4, lr=3e-5,
        l1_w=1.5, ssim_w=0.50, color_w=0.0, smooth_w=0.10, perc_w=0.0,
        init_weights=f"{p2}/checkpoints/best_model.pth",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        required=True,
        choices=["multiseed_bc", "controls", "controls_multiseed", "clean130_b", "clean130_d", "clean130_both"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.suite == "multiseed_bc":
        for cfg in ("B", "C"):
            for seed in (123, 456):
                run_stage(cfg, f"experiments/ablation_{cfg}_15ep_seed{seed}", epochs=15, seed=seed)
    elif args.suite == "controls":
        for cfg in ("E", "F", "G"):
            run_stage(cfg, f"experiments/ablation_{cfg}_15ep", epochs=15, seed=42)
    elif args.suite == "controls_multiseed":
        for cfg in ("E", "F", "G"):
            run_stage(cfg, f"experiments/ablation_{cfg}_15ep", epochs=15, seed=42)
            for seed in (123, 456):
                # Effective batch_size=4 via grad_accum=2 avoids 6 GB WDDM OOM while preserving exact update cadence.
                run_stage(
                    cfg,
                    f"experiments/ablation_{cfg}_15ep_seed{seed}",
                    epochs=15,
                    seed=seed,
                    batch_size=2,
                    patch_size=128,
                    grad_accum=2,
                )
    elif args.suite == "clean130_b":
        run_130_schedule("B", "clean_B_130ep", seed=args.seed)
    elif args.suite == "clean130_d":
        run_130_schedule("D", "clean_D_130ep", seed=args.seed)
    elif args.suite == "clean130_both":
        run_130_schedule("B", "clean_B_130ep", seed=args.seed)
        run_130_schedule("D", "clean_D_130ep", seed=args.seed)


if __name__ == "__main__":
    main()

