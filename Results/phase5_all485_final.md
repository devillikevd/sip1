# Unified Evaluation Report (`git:d00993d`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_MIR_All485_EMA | eval15 (15) | standard | 21.14 | 0.8174 | 0.1699 | 13.05 | +0.0162 | 0.0714 |
| L_MIR_All485_EMA | eval15 (15) | gt_mean | 24.97 | 0.8364 | 0.1672 | 10.50 | -0.0003 | 0.0003 |
| L_MIR_All485_EMA | lolv2_real_gt_dedup (94) | standard | 21.87 | 0.8529 | 0.1537 | 10.61 | +0.0573 | 0.0731 |
| L_MIR_All485_EMA | lolv2_real_gt_dedup (94) | gt_mean | 27.70 | 0.8801 | 0.1435 | 6.44 | -0.0001 | 0.0001 |
| L_MIR_All485_EMA | lolv2_real_strict_dedup (14) | standard | 20.39 | 0.8188 | 0.2104 | 13.64 | +0.0682 | 0.0935 |
| L_MIR_All485_EMA | lolv2_real_strict_dedup (14) | gt_mean | 27.23 | 0.8646 | 0.1996 | 7.94 | -0.0000 | 0.0000 |
| L_MIR_All485_EMA | lolv2_syn (100) | standard | 16.98 | 0.7786 | 0.2589 | 19.87 | -0.0311 | 0.0998 |
| L_MIR_All485_EMA | lolv2_syn (100) | gt_mean | 19.66 | 0.8035 | 0.2512 | 16.51 | -0.0164 | 0.0164 |
