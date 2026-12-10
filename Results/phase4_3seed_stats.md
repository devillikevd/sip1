# Phase 4 Statistical Summary (3-Seed Mean ± Std, 95% Bootstrap CI, Wilcoxon)

## 1. 3-Seed Reproducibility (Seeds 42, 123, 456)

| Model | Split | PSNR (dB) | SSIM | LPIPS | ΔE76 | GT-Mean PSNR |
|---|---|---:|---:|---:|---:|---:|
| Config_B_15ep | val35 | 20.96 ± 0.09 | 0.8317 ± 0.0025 | 0.2750 ± 0.0048 | 12.23 ± 0.17 | 24.47 ± 0.35 |
| Config_B_15ep | eval15 | 19.26 ± 0.35 | 0.7803 ± 0.0017 | 0.2879 ± 0.0044 | 16.26 ± 0.32 | 22.90 ± 0.17 |
| Config_D_15ep | val35 | 20.99 ± 0.40 | 0.8356 ± 0.0049 | 0.2247 ± 0.0118 | 12.30 ± 0.32 | 24.46 ± 0.20 |
| Config_D_15ep | eval15 | 19.23 ± 0.16 | 0.7886 ± 0.0038 | 0.2438 ± 0.0149 | 16.09 ± 0.35 | 22.93 ± 0.14 |
| L_MIR_40ep | val35 | 22.63 ± 0.13 | 0.8545 ± 0.0036 | 0.1830 ± 0.0036 | 10.08 ± 0.12 | 26.22 ± 0.11 |
| L_MIR_40ep | eval15 | 21.00 ± 0.17 | 0.8088 ± 0.0040 | 0.1861 ± 0.0028 | 13.27 ± 0.26 | 24.60 ± 0.19 |

## 2. Bootstrap 95% Confidence Intervals (2,000 resamples)

| Model | Split (N) | PSNR [95% CI] | SSIM [95% CI] | LPIPS [95% CI] |
|---|---|---|---|---|
| Clean_B_130ep | val35 (35) | 22.85 [21.39, 24.16] | 0.8772 [0.8603, 0.8925] | 0.1432 [0.1223, 0.1662] |
| Clean_B_130ep | eval15 (15) | 21.18 [19.19, 23.13] | 0.8287 [0.7831, 0.8684] | 0.1605 [0.1331, 0.1876] |
| Clean_D_130ep | val35 (35) | 22.72 [21.39, 24.14] | 0.8837 [0.8665, 0.8989] | 0.1285 [0.1107, 0.1490] |
| Clean_D_130ep | eval15 (15) | 21.41 [19.26, 23.65] | 0.8341 [0.7882, 0.8735] | 0.1468 [0.1233, 0.1723] |
| L_MIR_120ep_EMA | val35 (35) | 22.91 [21.49, 24.26] | 0.8716 [0.8537, 0.8876] | 0.1466 [0.1228, 0.1753] |
| L_MIR_120ep_EMA | eval15 (15) | 20.85 [18.90, 22.96] | 0.8238 [0.7783, 0.8631] | 0.1585 [0.1327, 0.1825] |

## 3. Paired Wilcoxon Signed-Rank Tests

| Comparison (A vs B) | Split | Metric | Mean Diff (A - B) | p-value |
|---|---|---|---:|---:|
| L_MIR_120ep_EMA vs Clean_B_130ep | val35 | psnr | +0.0601 | 0.668 |
| L_MIR_120ep_EMA vs Clean_B_130ep | val35 | ssim | -0.0055 | 0.09677 |
| L_MIR_120ep_EMA vs Clean_B_130ep | val35 | lpips | +0.0034 | 0.6215 |
| L_MIR_120ep_EMA vs Clean_B_130ep | eval15 | psnr | -0.3311 | 0.4212 |
| L_MIR_120ep_EMA vs Clean_B_130ep | eval15 | ssim | -0.0049 | 0.02155 |
| L_MIR_120ep_EMA vs Clean_B_130ep | eval15 | lpips | -0.0020 | 0.5245 |
| L_MIR_120ep_EMA vs Clean_D_130ep | val35 | psnr | +0.1918 | 0.3766 |
| L_MIR_120ep_EMA vs Clean_D_130ep | val35 | ssim | -0.0120 | 2.602e-08 |
| L_MIR_120ep_EMA vs Clean_D_130ep | val35 | lpips | +0.0181 | 4.161e-05 |
| L_MIR_120ep_EMA vs Clean_D_130ep | eval15 | psnr | -0.5596 | 0.01508 |
| L_MIR_120ep_EMA vs Clean_D_130ep | eval15 | ssim | -0.0104 | 6.104e-05 |
| L_MIR_120ep_EMA vs Clean_D_130ep | eval15 | lpips | +0.0117 | 0.02557 |
| Clean_D_130ep vs Clean_B_130ep | val35 | psnr | -0.1317 | 0.802 |
| Clean_D_130ep vs Clean_B_130ep | val35 | ssim | +0.0065 | 0.0005508 |
| Clean_D_130ep vs Clean_B_130ep | val35 | lpips | -0.0146 | 1.188e-05 |
| Clean_D_130ep vs Clean_B_130ep | eval15 | psnr | +0.2285 | 0.5995 |
| Clean_D_130ep vs Clean_B_130ep | eval15 | ssim | +0.0054 | 0.073 |
| Clean_D_130ep vs Clean_B_130ep | eval15 | lpips | -0.0138 | 0.01025 |
