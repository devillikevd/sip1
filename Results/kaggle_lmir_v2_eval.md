# Unified Evaluation Report (`git:e886549`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_MIR_Kaggle_Raw | val35 (35) | standard | 22.73 | 0.8816 | 0.1367 | 9.96 | -0.0094 | 0.0590 |
| L_MIR_Kaggle_Raw | val35 (35) | gt_mean | 26.41 | 0.8935 | 0.1295 | 7.31 | -0.0009 | 0.0009 |
| L_MIR_Kaggle_Raw | eval15 (15) | standard | 21.05 | 0.8325 | 0.1611 | 13.17 | +0.0036 | 0.0687 |
| L_MIR_Kaggle_Raw | eval15 (15) | gt_mean | 24.63 | 0.8487 | 0.1591 | 10.82 | -0.0005 | 0.0005 |
| L_MIR_Kaggle_Raw | lolv2_real_gt_dedup (94) | standard | 23.10 | 0.8739 | 0.1358 | 9.60 | +0.0424 | 0.0572 |
| L_MIR_Kaggle_Raw | lolv2_real_gt_dedup (94) | gt_mean | 27.98 | 0.8930 | 0.1295 | 6.69 | -0.0002 | 0.0002 |
| L_MIR_Kaggle_Raw | lolv2_real_strict_dedup (14) | standard | 22.31 | 0.8490 | 0.1780 | 10.90 | +0.0574 | 0.0671 |
| L_MIR_Kaggle_Raw | lolv2_real_strict_dedup (14) | gt_mean | 28.00 | 0.8799 | 0.1705 | 7.37 | -0.0000 | 0.0000 |
| L_MIR_Kaggle_Raw | lolv2_syn (100) | standard | 15.50 | 0.7233 | 0.2859 | 22.81 | -0.0809 | 0.1209 |
| L_MIR_Kaggle_Raw | lolv2_syn (100) | gt_mean | 17.66 | 0.7653 | 0.2750 | 19.78 | -0.0401 | 0.0401 |
| L_MIR_Kaggle_EMA | val35 (35) | standard | 22.73 | 0.8816 | 0.1367 | 9.96 | -0.0094 | 0.0590 |
| L_MIR_Kaggle_EMA | val35 (35) | gt_mean | 26.41 | 0.8935 | 0.1295 | 7.31 | -0.0009 | 0.0009 |
| L_MIR_Kaggle_EMA | eval15 (15) | standard | 21.05 | 0.8325 | 0.1611 | 13.17 | +0.0036 | 0.0687 |
| L_MIR_Kaggle_EMA | eval15 (15) | gt_mean | 24.63 | 0.8487 | 0.1591 | 10.82 | -0.0005 | 0.0005 |
| L_MIR_Kaggle_EMA | lolv2_real_gt_dedup (94) | standard | 23.10 | 0.8739 | 0.1358 | 9.60 | +0.0424 | 0.0572 |
| L_MIR_Kaggle_EMA | lolv2_real_gt_dedup (94) | gt_mean | 27.98 | 0.8930 | 0.1295 | 6.69 | -0.0002 | 0.0002 |
| L_MIR_Kaggle_EMA | lolv2_real_strict_dedup (14) | standard | 22.31 | 0.8490 | 0.1780 | 10.90 | +0.0574 | 0.0671 |
| L_MIR_Kaggle_EMA | lolv2_real_strict_dedup (14) | gt_mean | 28.00 | 0.8799 | 0.1705 | 7.37 | -0.0000 | 0.0000 |
| L_MIR_Kaggle_EMA | lolv2_syn (100) | standard | 15.50 | 0.7233 | 0.2859 | 22.81 | -0.0809 | 0.1209 |
| L_MIR_Kaggle_EMA | lolv2_syn (100) | gt_mean | 17.66 | 0.7653 | 0.2750 | 19.78 | -0.0401 | 0.0401 |
