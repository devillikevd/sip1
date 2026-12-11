# Unified Evaluation Report (`git:a6e66ca`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_MIR_Day2_Raw | val35 (35) | standard | 23.04 | 0.8821 | 0.1353 | 9.64 | -0.0195 | 0.0570 |
| L_MIR_Day2_Raw | val35 (35) | gt_mean | 26.49 | 0.8928 | 0.1297 | 7.14 | -0.0011 | 0.0011 |
| L_MIR_Day2_Raw | eval15 (15) | standard | 20.66 | 0.8305 | 0.1598 | 13.38 | -0.0085 | 0.0756 |
| L_MIR_Day2_Raw | eval15 (15) | gt_mean | 24.42 | 0.8479 | 0.1558 | 10.71 | -0.0007 | 0.0007 |
| L_MIR_Day2_Raw | lolv2_real_gt_dedup (94) | standard | 23.31 | 0.8750 | 0.1357 | 9.34 | +0.0351 | 0.0531 |
| L_MIR_Day2_Raw | lolv2_real_gt_dedup (94) | gt_mean | 27.99 | 0.8927 | 0.1300 | 6.70 | -0.0004 | 0.0004 |
| L_MIR_Day2_Raw | lolv2_real_strict_dedup (14) | standard | 21.34 | 0.8349 | 0.1927 | 12.18 | +0.0740 | 0.0815 |
| L_MIR_Day2_Raw | lolv2_real_strict_dedup (14) | gt_mean | 27.73 | 0.8769 | 0.1811 | 7.58 | -0.0000 | 0.0000 |
| L_MIR_Day2_Raw | lolv2_syn (100) | standard | 15.18 | 0.7093 | 0.2892 | 23.26 | -0.0956 | 0.1284 |
| L_MIR_Day2_Raw | lolv2_syn (100) | gt_mean | 17.35 | 0.7569 | 0.2751 | 19.83 | -0.0441 | 0.0441 |
| L_MIR_Day2_EMA | val35 (35) | standard | 23.04 | 0.8821 | 0.1353 | 9.64 | -0.0195 | 0.0570 |
| L_MIR_Day2_EMA | val35 (35) | gt_mean | 26.49 | 0.8928 | 0.1297 | 7.14 | -0.0011 | 0.0011 |
| L_MIR_Day2_EMA | eval15 (15) | standard | 20.66 | 0.8305 | 0.1598 | 13.38 | -0.0085 | 0.0756 |
| L_MIR_Day2_EMA | eval15 (15) | gt_mean | 24.42 | 0.8479 | 0.1558 | 10.71 | -0.0007 | 0.0007 |
| L_MIR_Day2_EMA | lolv2_real_gt_dedup (94) | standard | 23.31 | 0.8750 | 0.1357 | 9.34 | +0.0351 | 0.0531 |
| L_MIR_Day2_EMA | lolv2_real_gt_dedup (94) | gt_mean | 27.99 | 0.8927 | 0.1300 | 6.70 | -0.0004 | 0.0004 |
| L_MIR_Day2_EMA | lolv2_real_strict_dedup (14) | standard | 21.34 | 0.8349 | 0.1927 | 12.18 | +0.0740 | 0.0815 |
| L_MIR_Day2_EMA | lolv2_real_strict_dedup (14) | gt_mean | 27.73 | 0.8769 | 0.1811 | 7.58 | -0.0000 | 0.0000 |
| L_MIR_Day2_EMA | lolv2_syn (100) | standard | 15.18 | 0.7093 | 0.2892 | 23.26 | -0.0956 | 0.1284 |
| L_MIR_Day2_EMA | lolv2_syn (100) | gt_mean | 17.35 | 0.7569 | 0.2751 | 19.83 | -0.0441 | 0.0441 |
