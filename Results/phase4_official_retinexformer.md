# Official Retinexformer Evaluation (Same Splits & Unified Metrics)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ΔE76 ↓ | BrightErr |
|---|---|---|---:|---:|---:|---:|---:|
| Retinexformer_LOLv1_Official | eval15 (15) | standard | 25.15 | 0.8441 | 0.1314 | 8.81 | -0.0196 |
| Retinexformer_LOLv1_Official | eval15 (15) | gt_mean | 27.17 | 0.8485 | 0.1286 | 7.51 | -0.0009 |
| Retinexformer_LOLv1_Official | lolv2_real_gt_dedup (94) | standard | 28.84 | 0.8802 | 0.1173 | 5.54 | -0.0018 |
| Retinexformer_LOLv1_Official | lolv2_real_gt_dedup (94) | gt_mean | 30.60 | 0.8845 | 0.1164 | 4.69 | -0.0002 |
| Retinexformer_LOLv1_Official | lolv2_real_strict_dedup (14) | standard | 24.59 | 0.8460 | 0.1668 | 9.76 | -0.0079 |
| Retinexformer_LOLv1_Official | lolv2_real_strict_dedup (14) | gt_mean | 29.71 | 0.8644 | 0.1653 | 6.85 | -0.0007 |
| Retinexformer_LOLv2Real_Official | lolv2_real_gt_dedup (94) | standard | 22.94 | 0.8397 | 0.1709 | 9.26 | -0.0002 |
| Retinexformer_LOLv2Real_Official | lolv2_real_gt_dedup (94) | gt_mean | 27.53 | 0.8547 | 0.1661 | 6.31 | -0.0005 |
| Retinexformer_LOLv2Real_Official | lolv2_real_strict_dedup (14) | standard | 22.06 | 0.8209 | 0.2045 | 11.67 | +0.0241 |
| Retinexformer_LOLv2Real_Official | lolv2_real_strict_dedup (14) | gt_mean | 28.23 | 0.8519 | 0.1982 | 7.30 | -0.0001 |
| Retinexformer_LOLv2Syn_Official | lolv2_syn (100) | standard | 25.67 | 0.9287 | 0.0592 | 7.23 | +0.0007 |
| Retinexformer_LOLv2Syn_Official | lolv2_syn (100) | gt_mean | 29.03 | 0.9377 | 0.0553 | 5.07 | -0.0017 |
