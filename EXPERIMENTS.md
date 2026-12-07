# Experiments, Ablation Study & Research Comparison

---

## 1. Dataset Details

- **Target Benchmark Dataset:** **LOL (LOw-Light)** dataset (Wei et al., BMVC 2018), consisting of **485** paired low-light / normal-light training images (`our485`) and **15** evaluation pairs (`eval15`) at `600×400` resolution.
- **Initial Local Verification Split:** Initial CPU smoke verification also uses **7** paired `184×276` samples extracted cleanly from [`Results/result1.png`](Results/result1.png)–[`Results/result7.png`](Results/result7.png) (stored in [`baseline_results/samples/`](baseline_results/samples)).
- **Trained Checkpoints Available in Workspace:** Trained weights reside under [`experiments/config_A/checkpoints/best_model.pth`](experiments/config_A/checkpoints/best_model.pth) (20 epochs), [`experiments/ablation_B_15ep/checkpoints/best_model.pth`](experiments/ablation_B_15ep/checkpoints/best_model.pth), [`experiments/ablation_C_15ep/checkpoints/best_model.pth`](experiments/ablation_C_15ep/checkpoints/best_model.pth), [`experiments/ablation_D_15ep/checkpoints/best_model.pth`](experiments/ablation_D_15ep/checkpoints/best_model.pth), and [`experiments/config_D/checkpoints/best_model.pth`](experiments/config_D/checkpoints/best_model.pth) (130 epochs).

---

## 2. Training Configuration ([`train_hybrid.py`](train_hybrid.py))

| Hyperparameter | Full LOL (Colab GPU) | Local Smoke Test |
| :--- | :--- | :--- |
| Optimizer | `AdamW` (`lr=2e-4`, `wd=1e-4`) | `AdamW` (`lr=2e-4`) |
| Scheduler | `CosineAnnealingLR` (`eta_min=1e-6`) | `CosineAnnealingLR` |
| Patch Size & Augmentation | `128×128` random crop + H/V flips | `64×64` random crop + flips |
| Loss Function | `1.0·L1 + 0.25·SSIM + 0.10·Color + 0.05·Smooth` | Same |
| Precision & Clipping | CUDA AMP (`--amp`), grad norm `1.0` | FP32 CPU |
| Seed | `42` | `42` |

---

## 3. Initial Baseline Smoke Verification (Phase 2 — CPU Init Reference)

Historical initial environment during Phase 2 smoke verification: Python `3.13.9`, `torch 2.12.1+cpu` (untrained random-init check prior to CUDA checkpoint training).

| Source | Condition | Mean PSNR (dB) | Mean SSIM | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Raw Low-Light Input | 7 extracted `Results/` pairs | `6.80` | `0.1507` | Baseline input quality |
| Untrained `MIRNet` (`model.py`) | Random init (`seed=42`, no repo `.pth`) | `6.69` | `0.1378` | `32,212,944` params; `4149.59 ms` CPU (`184×276`) |
| Upstream Author Panels | Cropped middle panels of `Results/result1..7.png` | `23.32` | `0.8877` | Upstream README claims `22.97 dB` on full `eval15` |

---

## 4. Ablation Study (Phase 7 — Configs A, B, C, D)

Generated automatically via [`scripts/run_ablation.py`](scripts/run_ablation.py) on the 7-sample verification split (`184×276`, CPU, `seed=42`):

| Config | Description | Status | Params | PSNR (dB) | SSIM | LPIPS | NIQE | Infer Time (ms) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Illumination branch only | `untrained_verification` | `74,317` | `7.29` | `0.2269` | N/A | N/A | `62.06` |
| **B** | Original MIRNet only | `untrained_verification` | `32,212,944` | `6.69` | `0.1378` | N/A | N/A | `4041.09` |
| **C** | MIRNet + Illumination (Sequential) | `untrained_verification` | `32,287,261` | `8.12` | `0.3358` | N/A | N/A | `4007.76` |
| **D** | MIRNet + Illumination + Adaptive Fusion | `untrained_verification` | `32,548,771` | `7.82` | `0.3031` | N/A | N/A | `4310.55` |

> **Historical Smoke-Test Note:** The table immediately above (`Phase 7`) records initial `untrained_verification` CPU baselines prior to LOL training. Full trained `eval15` checkpoint evaluations generated via [`scripts/evaluate_checkpoints.py`](scripts/evaluate_checkpoints.py) are summarized in Section 4B below.

---

## 4B. Trained LOL (`eval15`) Evaluation Summary ([`experiments/eval_results/evaluation_summary.json`](experiments/eval_results/evaluation_summary.json))

| Config | Description | Trained Epochs | Eval Images | Mean PSNR (dB) ↑ | Mean SSIM ↑ | Checkpoint |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **A** | Illumination Curve Branch Only | `20` | `15` | **`19.0423`** | **`0.5678`** | `experiments/config_A/checkpoints/best_model.pth` |
| **D** | **Proposed Hybrid MIRNet (Legacy `eval15`-selected)** | `130` | `15` | **`22.019`** | **`0.8400`** | `experiments/config_D/checkpoints/best_model.pth` |
| **B (Clean)** | **MIRNet Baseline (`val35`-selected, 450 train)** | `130` | `15` | **`21.184`** | **`0.8287`** | `experiments/clean_B_130ep/checkpoints/best_model.pth` |
| **D (Clean)** | **Proposed Hybrid MIRNet (`val35`-selected, 450 train)** | `130` | `15` | **`21.413`** | **`0.8341`** | `experiments/clean_D_130ep/checkpoints/best_model.pth` |

### Zero-Leakage Multi-Benchmark Summary ([`experiments/eval_results/comprehensive_eval.json`](experiments/eval_results/comprehensive_eval.json))

| Model / Protocol | `val35` PSNR / SSIM / LPIPS | `eval15` PSNR / SSIM / LPIPS | `LOL-v2 Real` (100) | `LOL-v2 Syn` (100) |
| :--- | :---: | :---: | :---: | :---: |
| **Clean B (MIRNet, 130ep)** | `22.85 / 0.8772 / 0.1432` | `21.18 / 0.8287 / 0.1605` | `23.22 / 0.8723 / 0.1368` | `15.39 / 0.7346 / 0.2743` |
| **Clean D (Hybrid, 130ep)** | `22.72 / 0.8837 / 0.1285` | `21.41 / 0.8341 / 0.1468` | `22.87 / 0.8744 / 0.1248` | `15.62 / 0.7363 / 0.2545` |
| **B 15ep (3 seeds: 42,123,456)** | `20.96±0.09 / 0.8317 / 0.2749` | `19.26±0.35 / 0.7804 / 0.2879` | `19.69 / 0.8147 / 0.2513` *(s42)* | `15.19 / 0.7106 / 0.3268` *(s42)* |
| **C 15ep (3 seeds: 42,123,456)** | `20.37±1.17 / 0.8223 / 0.2498` | `19.18±0.49 / 0.7815 / 0.2608` | `18.15 / 0.7886 / 0.2612` *(s42)* | `15.28 / 0.7441 / 0.3540` *(s42)* |
| **D 15ep (3 seeds: 42,123,456)** | `20.99±0.40 / 0.8356 / 0.2248` | `19.23±0.16 / 0.7886 / 0.2438` | `19.42 / 0.8138 / 0.2210` *(s42)* | `16.16 / 0.7513 / 0.3194` *(s42)* |
| **E 15ep (No Curve, 3s: 42,123,456)** | `21.23±0.14 / 0.8369 / 0.2337` | `19.30±0.23 / 0.7876 / 0.2485` | `21.48 / 0.8378 / 0.1989` *(s42)* | `15.69 / 0.7296 / 0.3020` *(s42)* |
| **F 15ep (Uniform 1/3 Avg, 3s: 42,123,456)** | `20.16±0.56 / 0.8290 / 0.2301` | `18.60±0.38 / 0.7839 / 0.2507` | `20.34 / 0.8269 / 0.2050` *(s42)* | `16.23 / 0.7468 / 0.2955` *(s42)* |
| **G 15ep (Concat 1×1, 3s: 42,123,456)** | `19.95±0.64 / 0.8264 / 0.2373` | `18.70±0.44 / 0.7829 / 0.2554` | `19.45 / 0.8183 / 0.2079` *(s42)* | `16.21 / 0.7539 / 0.3064` *(s42)* |

Unpaired no-reference BRISQUE/CLIP-IQA & clean 130-epoch statistics (`experiments/eval_results/clean_paper_stats.json`), multi-seed checkpoints (`B–G`), and Wilcoxon test runner (`scripts/analyze_comprehensive.py`) are also recorded under `experiments/` and `scripts/`.

Charts & CSV artifacts:
- [`experiments/ablation_results.csv`](experiments/ablation_results.csv)
- [`experiments/ablation_per_image.csv`](experiments/ablation_per_image.csv)
- [`experiments/ablation_metrics_comparison.png`](experiments/ablation_metrics_comparison.png)
- [`experiments/ablation_efficiency_tradeoff.png`](experiments/ablation_efficiency_tradeoff.png)

---

## 5. Published Research Comparison (Phase 8)

Published results on **LOL (`eval15`)** from peer-reviewed literature are kept strictly separated from local verification measurements ([`experiments/published_research_comparison.csv`](experiments/published_research_comparison.csv)):

| Method | Reference | Training Paradigm | Params (M) | Published PSNR (dB) | Published SSIM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **RetinexNet** | Wei et al., BMVC 2018 | Paired Retinex Decomposition | `0.84` | `16.77` | `0.560` |
| **EnlightenGAN** | Jiang et al., IEEE TIP 2021 | Unpaired GAN | `8.64` | `17.48` | `0.651` |
| **Zero-DCE** | Guo et al., CVPR 2020 | Zero-Reference Curve | `0.079` | `14.86` | `0.559` |
| **Zero-DCE++** | Li et al., IEEE TPAMI 2022 | Zero-Reference Lightweight Curve | `0.011` | `14.86` | `0.550` |
| **MIRNet (Paper)** | Zamir et al., ECCV 2020 | Paired Supervised Multi-Scale | `31.79` | `24.14` | `0.830` |
| **MIRNet (Baseline Reference)** | Reference PyTorch Implementation (2021) | Paired Supervised (64×64 setup) | `32.21` | `22.97` | — |

---

## 6. Visualizations (Phase 9)

Generated in [`Results/comparisons/`](Results/comparisons):
- `comparison_sample_1.png`–`comparison_sample_7.png`: 5-panel comparisons (`Low-Light Input | MIRNet (B) | Illumination Only (A) | Hybrid MIRNet (D) | Ground Truth`).
- [`Results/comparisons/difficult_cases_grid.png`](Results/comparisons/difficult_cases_grid.png): Focuses on the darkest input scenes (`sample_7.png`, `sample_3.png`, `sample_5.png`).
- [`Results/comparisons/hybrid_internals_sample_1.png`](Results/comparisons/hybrid_internals_sample_1.png): Displays estimated illumination map $L(x)$ and spatially varying fusion weights.

---

## 7. Architecture & Deployment Notes

1. **Memory-Safe High-Resolution Inference:** Because `HybridMIRNet` carries `32.55M` parameters (`~4.3s` CPU latency on `184×276`), [`app.py`](app.py) automatically engages overlap-tiled `512×512` Hann-windowed CUDA/CPU inference (`>768px`) to prevent VRAM OOM errors on `6GB` GPUs while supporting optional `4×` geometric self-ensemble TTA.
2. **MIRNet Backbone Weight Sharing:** Preserving the original `MIRNet` architecture (`32.21M` parameters, including `[DAU(...)] * width` weight-sharing in [`model.py`](model.py#L324)) keeps full structural fidelity with the ECCV 2020 reference implementation.
3. **Optional Perceptual Metrics:** Full-reference and no-reference perceptual metrics (`LPIPS`, `MS-SSIM`, `FSIM`, `VIF`, `GMSD`, `CLIPIQA`) are evaluated via [`scripts/eval_deep_metrics.py`](scripts/eval_deep_metrics.py).

---

## 8. References

1. Zamir, S. W., Arora, A., Khan, S., Hayat, M., Khan, F. S., Yang, M.-H., & Shao, L. (2020). *Learning Enriched Features for Real Image Restoration and Enhancement (MIRNet)*. ECCV 2020. arXiv:2003.06792.
2. Guo, C., Li, C., Guo, J., Loy, C. C., Hou, J., Kwong, S., & Cong, R. (2020). *Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement (Zero-DCE)*. CVPR 2020.
3. Li, C., Guo, C., & Loy, C. C. (2022). *Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation (Zero-DCE++)*. IEEE TPAMI, vol. 44, no. 8, pp. 4225–4238.
4. Wei, C., Wang, W., Yang, W., & Liu, J. (2018). *Deep Retinex Decomposition for Low-Light Enhancement (RetinexNet)*. BMVC 2018.
5. Jiang, Y., Gong, X., Liu, D., Cheng, Y., Fang, C., Shen, X., Yang, J., Zhou, P., & Wang, Z. (2021). *EnlightenGAN: Deep Light Enhancement Without Paired Supervision*. IEEE TIP.

