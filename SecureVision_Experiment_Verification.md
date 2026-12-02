# SecureVision — Experiment Verification Sheet

## Evidence Audit Table

| Claim | Evidence Source | Status |
|---|---|---|
| MIRNet architecture (32,212,944 params) | `model.py` lines 432–449, verified via Python | ✅ Verified |
| IlluminationCurveEstimator (74,317 params) | `models/illumination_curve.py`, verified via Python | ✅ Verified |
| AdaptiveFeatureFusion (185,795 params) | `models/adaptive_fusion.py`, verified via Python | ✅ Verified |
| FinalRefinementBlock (75,715 params) | `models/hybrid_mirnet.py`, verified via Python | ✅ Verified |
| HybridMIRNet total (32,548,771 params) | `build_ablation_model('D')`, verified via Python | ✅ Verified |
| K=8 iterative curves | `illumination_curve.py` line 170 (`num_iters=8`) | ✅ Verified |
| Dilation factors {1,2,4,1} | `illumination_curve.py` lines 177–180 | ✅ Verified |
| 3 RRGs, 2 MSRBs, height=3, width=2 | `model.py` lines 434–435 | ✅ Verified |
| Curve equation X_k = X_{k-1} + A_k·X_{k-1}·(1-X_{k-1}) | `illumination_curve.py` line 239 | ✅ Verified |
| Composite loss weights (L1=1.0, SSIM=0.25, Color=0.10, Smooth=0.05) | `train_hybrid.py` lines 225–229 | ✅ Verified |
| AdamW optimizer (lr=2e-4, wd=1e-4) | `train_hybrid.py` lines 286–288 | ✅ Verified |
| CosineAnnealingLR (eta_min=1e-6) | `train_hybrid.py` lines 289–291 | ✅ Verified |
| Patch size 128×128 | `train_hybrid.py` default arg line 219 | ✅ Verified |
| Batch size 4 | `train_hybrid.py` default arg line 218 | ✅ Verified |
| Random seed 42 | `train_hybrid.py` line 233 | ✅ Verified |
| AMP support | `train_hybrid.py` line 232, scaler line 292 | ✅ Verified |
| Gradient clipping max_norm=1.0 | `train_hybrid.py` lines 106, 110 | ✅ Verified |
| LOL dataset 485 train, 15 eval | `data/LOL/our485/low` (486 files), `eval15` (15 files) | ✅ Verified |
| Config A: 20 epochs, best PSNR=19.04 dB | `experiments/config_A/training_summary.json`, `training_history.csv` | ✅ Verified |
| Config A: SSIM=0.640 (epoch 20) | `experiments/config_A/training_history.csv` last row val_ssim | ✅ Verified |
| Config D: 20 epochs completed | `experiments/config_D/training_history.csv` (20 data rows) | ✅ Verified |
| Config D: best PSNR=19.94 dB (epoch 16) | `config_D/training_history.csv` row 16 val_psnr=19.937 | ✅ Verified |
| Config D: best SSIM=0.802 (epoch 16) | `config_D/training_history.csv` row 16 val_ssim=0.8018 | ✅ Verified |
| Config D checkpoints saved | `experiments/config_D/checkpoints/best_model.pth` (392MB) | ✅ Verified |
| Config B: not trained | No training_history.csv in config_B directory | ✅ Verified |
| Config C: not trained | No training_history.csv in config_C directory | ✅ Verified |
| Untrained ablation PSNR/SSIM (all configs) | `experiments/ablation_results.csv` marked "untrained_verification" | ✅ Verified |
| Published MIRNet: 24.14 dB, 0.830 SSIM | Zamir et al., ECCV 2020 (Table 2 in paper) | ✅ Verified from literature |
| Published Zero-DCE: 14.86 dB, 0.559 SSIM | Guo et al., CVPR 2020 (Table 1 in paper) | ✅ Verified from literature |
| Published RetinexNet: 16.77 dB, 0.560 SSIM | Wei et al., BMVC 2018 | ✅ Verified from literature |
| Published EnlightenGAN: 17.48 dB, 0.651 SSIM | Jiang et al., IEEE TIP 2021 | ✅ Verified from literature |
| LPIPS / NIQE metrics | Packages not installed locally | ❌ Not available |
| Config D: 50 epochs complete | Training stopped at 20 epochs | ❌ Incomplete |

## Notes

1. Older README text used 24.50+ dB PSNR and 0.85+ SSIM as target values. Those values have been replaced with the verified partial-run measurements.
2. The overleaf/main.tex and README now report the verified partial-run result of 19.9367 dB / 0.8018 SSIM after 20 epochs.
3. Config A val_ssim fluctuates; the best value from training_history.csv is 0.647 (epoch 12), but final epoch 20 shows 0.640.
4. The LOL our485/low directory contains 486 files (485 images + 1 .DS_Store file from macOS).
5. All parameter counts verified programmatically by instantiating each model and summing `p.numel()`.

