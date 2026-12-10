# Phase 4 Same-Split SOTA Baseline Comparison (40ep, 128x128, LOL_split/train)

| Model | Params (M) | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔE76 ↓ | BrightErr |
|---|---:|---|---|---:|---:|---:|---:|---:|
| retinexformer_SameSplit_40ep | 1.61 | val35 (35) | standard | 21.68 | 0.8265 | 0.2403 | 10.93 | -0.0011 |
| retinexformer_SameSplit_40ep | 1.61 | val35 (35) | gt_mean | 25.96 | 0.8368 | 0.2313 | 7.52 | -0.0009 |
| retinexformer_SameSplit_40ep | 1.61 | eval15 (15) | standard | 20.34 | 0.7856 | 0.2284 | 13.71 | +0.0257 |
| retinexformer_SameSplit_40ep | 1.61 | eval15 (15) | gt_mean | 24.82 | 0.8053 | 0.2233 | 10.55 | -0.0004 |
| retinexformer_SameSplit_40ep | 1.61 | lolv2_real_gt_dedup (94) | standard | 20.93 | 0.8236 | 0.2145 | 11.77 | +0.0695 |
| retinexformer_SameSplit_40ep | 1.61 | lolv2_real_gt_dedup (94) | gt_mean | 27.95 | 0.8545 | 0.1990 | 6.15 | -0.0002 |
| retinexformer_SameSplit_40ep | 1.61 | lolv2_syn (100) | standard | 16.48 | 0.7718 | 0.2508 | 19.69 | -0.0073 |
| retinexformer_SameSplit_40ep | 1.61 | lolv2_syn (100) | gt_mean | 19.86 | 0.8156 | 0.2310 | 15.75 | -0.0234 |
| snrnet_SameSplit_40ep | 39.12 | val35 (35) | standard | 21.07 | 0.8137 | 0.2797 | 11.71 | -0.0166 |
| snrnet_SameSplit_40ep | 39.12 | val35 (35) | gt_mean | 25.24 | 0.8220 | 0.2705 | 8.17 | -0.0008 |
| snrnet_SameSplit_40ep | 39.12 | eval15 (15) | standard | 19.60 | 0.7675 | 0.2735 | 14.81 | +0.0135 |
| snrnet_SameSplit_40ep | 39.12 | eval15 (15) | gt_mean | 23.48 | 0.7879 | 0.2675 | 11.65 | -0.0008 |
| snrnet_SameSplit_40ep | 39.12 | lolv2_real_gt_dedup (94) | standard | 19.94 | 0.8027 | 0.2665 | 12.58 | +0.0710 |
| snrnet_SameSplit_40ep | 39.12 | lolv2_real_gt_dedup (94) | gt_mean | 26.58 | 0.8366 | 0.2501 | 7.04 | -0.0002 |
| snrnet_SameSplit_40ep | 39.12 | lolv2_syn (100) | standard | 16.82 | 0.7548 | 0.2823 | 18.84 | -0.0178 |
| snrnet_SameSplit_40ep | 39.12 | lolv2_syn (100) | gt_mean | 20.47 | 0.8006 | 0.2619 | 14.91 | -0.0232 |
