# Unified Evaluation Report (`git:cb6873c`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_MIR_LOLv2_Real | lolv2_real_gt_dedup (94) | standard | 19.82 | 0.8181 | 0.2291 | 13.29 | +0.0879 | 0.0974 |
| L_MIR_LOLv2_Real | lolv2_real_gt_dedup (94) | gt_mean | 26.56 | 0.8562 | 0.2122 | 7.43 | -0.0001 | 0.0001 |
| L_MIR_LOLv2_Real | lolv2_real_strict_dedup (14) | standard | 19.76 | 0.8008 | 0.2619 | 14.71 | +0.0857 | 0.1046 |
| L_MIR_LOLv2_Real | lolv2_real_strict_dedup (14) | gt_mean | 26.96 | 0.8587 | 0.2406 | 8.25 | -0.0001 | 0.0001 |
| L_MIR_LOLv2_Real | lolv2_syn (100) | standard | 17.69 | 0.8085 | 0.2815 | 18.80 | +0.0057 | 0.0898 |
| L_MIR_LOLv2_Real | lolv2_syn (100) | gt_mean | 20.39 | 0.8326 | 0.2754 | 16.35 | -0.0089 | 0.0089 |
| L_MIR_LOLv2_Syn | lolv2_real_gt_dedup (94) | standard | 16.52 | 0.5287 | 0.3662 | 20.67 | -0.1147 | 0.1356 |
| L_MIR_LOLv2_Syn | lolv2_real_gt_dedup (94) | gt_mean | 17.89 | 0.5034 | 0.4150 | 23.25 | -0.0058 | 0.0058 |
| L_MIR_LOLv2_Syn | lolv2_real_strict_dedup (14) | standard | 13.75 | 0.3419 | 0.4998 | 27.40 | -0.1911 | 0.1911 |
| L_MIR_LOLv2_Syn | lolv2_real_strict_dedup (14) | gt_mean | 14.55 | 0.2834 | 0.6022 | 36.51 | -0.0064 | 0.0064 |
| L_MIR_LOLv2_Syn | lolv2_syn (100) | standard | 22.31 | 0.9044 | 0.0961 | 11.24 | +0.0065 | 0.0660 |
| L_MIR_LOLv2_Syn | lolv2_syn (100) | gt_mean | 25.54 | 0.9182 | 0.0911 | 8.42 | -0.0041 | 0.0041 |
