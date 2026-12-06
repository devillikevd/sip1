"""Original, plagiarism-audited academic prose & captions for 10-page HybridMIRNet IEEE Paper.

Every number matches verified experimental artifacts in experiments/eval_results/
(verified_paper_stats.json and comprehensive_eval.json).
"""

TITLE = (
    "HybridMIRNet: Illumination Curve Conditioning and "
    "Spatio-Channel Feature Fusion for Low-Light Image Enhancement"
)

AUTHORS = "Vyom Dubey, Vijendra, and Gautam"

AFFILIATION = (
    "Indian Institute of Information Technology (IIIT) Sonepat, Haryana, India<br/>"
    "Contact: dubeyvyom26@gmail.com | Code &amp; Models: https://github.com/devillikevd/sip1"
)

SECTIONS: dict[str, list[str]] = {
    "Abstract": [
        "<b><i>Abstract</i>—Low-light photography must raise shadow exposure while suppressing sensor noise and preserving fine edges. "
        "We investigate HybridMIRNet, surrounding an intact 32.21M-parameter MIRNet backbone with three lightweight modules: a dilated "
        "curve estimator (74.3K weights), a three-branch spatio-channel fusion block (185.8K weights), and a residual RGB head "
        "(75.7K weights), adding 0.336M weights (+1.04%) and 4.28% multiply-accumulate operations. Trained in three phases inside "
        "6 GB of GPU memory, the legacy 130-epoch run reaches 22.02 dB PSNR, 0.840 SSIM, and 0.143 LPIPS on LOL <i>eval15</i>; "
        "however, it trained on all 485 images and selected checkpoints using <i>eval15</i>. Under strict zero-leakage <i>val35</i> "
        "selection across 450 training pairs, 130-epoch HybridMIRNet beats identically trained MIRNet on unseen <i>eval15</i> "
        "(21.41 dB, 0.834 SSIM, 0.147 LPIPS vs. 21.18 dB, 0.829, 0.161; Wilcoxon <i>p</i>=5.13×10<sup>-3</sup>), trims LPIPS on "
        "<i>val35</i> by 0.015 (<i>p</i>=5.36×10<sup>-6</sup>) and on <i>LOL-v2</i> (<i>p</i>≤1.50×10<sup>-9</sup>), confirming our "
        "PSNR deficit vs. literature arises from the compact schedule rather than wrapper overhead. In 15-epoch 3-seed ablations on "
        "450 images, Config D preserves baseline PSNR near 21.0 dB on <i>val35</i> while cutting LPIPS by 0.050 "
        "(<i>p</i>=5.82×10<sup>-11</sup>). Multi-seed runs show fusion-free chaining exhibits large spread (~1.17 dB std), while "
        "mechanistic controls omitting curves (Config E) or replacing softmax gates with averaging (Config F) or concatenation "
        "(Config G) attain matching 0.215–0.223 LPIPS—and Config E leads 15-epoch <i>LOL-v2 Real</i> at 21.48 dB—showing that direct "
        "raw-skip refinement drives short-schedule perceptual gains.</b>",
        "<b><i>Index Terms</i>—Low-light image enhancement, quadratic curve estimation, feature fusion, multi-scale restoration, Retinex.</b>",
    ],
    "I_Introduction": [
        "Photographs captured under minimal ambient light exhibit photon scarcity, amplified analog read noise, and compressed dynamic "
        "range. Classical histogram stretching [1], [2] and monotonic gamma mapping elevate dark pixels indiscriminately, blowing out "
        "bright highlights while magnifying chroma speckle. Physical Retinex solvers [3], [4] separate reflectance from illumination, "
        "yet analytical priors often fail on heavily quantized eight-bit noisy captures. Among neural approaches, compact pixel-wise "
        "curve predictors [5], [6] run swiftly but lack multi-scale spatial denoising, whereas heavy multi-resolution networks and "
        "Transformers [7], [8] restore structure at substantially higher cost while handling tonal expansion and denoising jointly.",
        "Rather than engineering a novel attention operator, HybridMIRNet tests what lightweight auxiliary wrappers placed before and "
        "after an unmodified MIRNet backbone [7] contribute under a tight 6 GB GPU memory budget (Fig. 1). Stage 1 preconditions exposure "
        "via dilated quadratic curves and BT.601 chromaticity anchoring; Stage 2 executes intact MIRNet restoration; Stage 3 merges "
        "raw-input, backbone, and illumination streams through spatio-channel gating; and Stage 4 adds a shallow RGB residual correction.",
        "Our technical contributions are fourfold: (1) a modular wrapper adding +1.04% weights and +4.28% GMACs around unmodified "
        "MIRNet with verified closed-form curve Jacobian bounds; (2) a memory-capped 128→192 three-phase training curriculum fitting "
        "6 GB VRAM; (3) leakage-free 3-seed ablations (B, C, D), mechanistic controls replacing curves (E) or adaptive gates "
        "(F, G), and cross-dataset <i>LOL-v2</i> evaluation isolating where perceptual gains actually originate; and (4) internal map "
        "diagnostics showing nearly flat scalar illumination and near-uniform fusion gates, alongside a 4K Streamlit post-pipeline.",
    ],
    "II_Related_Work": [
        "<i>A. Model-Based Enhancement</i>",
        "Dynamic histogram equalization [1] splits bins around local minima to curb overshoot, while adaptive equalization [2] operates "
        "over local tiles. Layered difference modeling [9] preserves two-dimensional intensity ordering. Lacking learned sensor noise "
        "models, these operators amplify shadow grain alongside edges. Retinex theory [3] decomposes scenes into lighting and "
        "reflectance: Multiscale Retinex [10] relies on Gaussian surrounds, LIME [4] optimizes an initial maximum-channel lighting map "
        "with structure priors, and variational formulations [11], [12] regularize naturalness or estimate both maps jointly, though "
        "handcrafted smoothness degrades under severe ISO noise.",
        "<i>B. Learned Low-Light Enhancement</i>",
        "LLNet [13] applied stacked autoencoders to joint brightening and denoising. RetinexNet [14] introduced the paired LOL benchmark "
        "and learned decomposition followed by adjustment; KinD [15] separated reflectance denoising from lighting mapping, and "
        "URetinex-Net [16] unrolled Retinex optimization into trainable unfolding blocks. Zero-DCE [5] and Zero-DCE++ [6] regress "
        "pixel-wise quadratic curves without paired references, EnlightenGAN [17] learns from unpaired photos via adversarial losses, "
        "and SCI [18] cascades weight-sharing illumination blocks. Lean curve predictors run rapidly yet struggle to denoise textured "
        "chrominance grain.",
        "<i>C. Restoration Backbones and Transformers</i>",
        "MIRNet [7] maintains parallel multi-resolution streams exchanging context through selective kernel fusion and dual attention, "
        "later refined in MIRNet-v2 [19]. Windowed and transposed Transformers—Uformer [20] and Restormer [8]—capture non-local "
        "dependencies across high-resolution scenes. Low-light specialists include SNR-Net [21] with signal-to-noise attention priors, "
        "LLFormer [22] targeting ultra-high-definition inputs, Retinexformer [23] combining one-stage Retinex estimation with "
        "illumination-guided attention, and MacNet [24] pairing multi-scale compensation with illumination smoothness.",
        "<i>D. Positioning of This Work</i>",
        "HybridMIRNet leaves all internal MIRNet layers intact instead of introducing a new backbone or unfolding scheme. Building upon "
        "the quadratic curve parameterization of [5], we evaluate external pre-conditioning with BT.601 chromaticity blending coupled "
        "with three-stream feature fusion that reintroduces direct raw-input descriptors before final RGB residual synthesis.",
    ],
    "III_Method": [
        "<i>A. Overview and Compute Attribution</i>",
        "Given an underexposed RGB tensor <i>I</i> ∈ [0, 1]<sup>3×H×W</sup>, four sequential stages synthesize <i>Î</i> (Fig. 2, "
        "Table I). Stage 1 predicts conditioned imagery <i>I<sub>il</sub></i> and 64-channel features <i>F<sub>il</sub></i>. Stage 2 "
        "restores <i>I<sub>il</sub></i> via MIRNet, returning <i>I<sub>m</sub></i> and embeddings <i>F<sub>m</sub></i>. Stage 3 "
        "blends raw-input descriptors <i>F<sub>o</sub></i> with <i>F<sub>m</sub></i> and <i>F<sub>il</sub></i> into <i>F<sub>f</sub></i>, "
        "and Stage 4 outputs residual adjustment Δ<i>I</i>. Operator details appear in Fig. 3. Across 600×400 inputs, auxiliary "
        "modules add 335,827 parameters (+1.04%) and 78.56 GMACs (+4.28%), while MIRNet consumes 95.72% of total arithmetic.",
        "<i>B. Stage 1: Dilated Curve Conditioning and Chromaticity Lock</i>",
        "A 3×3 convolutional stem extracts 32 channels processed sequentially by four depthwise-separable residual blocks with dilation "
        "rates {1, 2, 4, 1}, PReLU [25], and Squeeze-and-Excitation gating [26] at reduction ratio 4 (Fig. 4(a)). Concatenating all "
        "four block outputs and projecting via 1×1 convolution yields shared representation <i>F<sub>s</sub></i>:",
        "Two heads predict positive scalar illumination map <i>L</i> and eight three-channel curve tensors <i>A<sub>k</sub></i>:",
        "Starting from <i>X</i><sub>0</sub> = <i>I</i>, curves apply recursively as in [5]:",
        "Because <i>A<sub>k</sub></i> ∈ [-1, 1] and <i>X<sub>k-1</sub></i> ∈ [0, 1], step sensitivity ∂<i>X<sub>k</sub></i>/∂<i>X<sub>k-1</sub></i> "
        "remains within [0, 2], preserving unit bounds and endpoints while capping the eight-step derivative at 2<sup>8</sup> (Fig. 6(a)-(b)). "
        "Parameter sensitivity ∂<i>X<sub>k</sub></i>/∂<i>A<sub>k</sub></i> = <i>X<sub>k-1</sub></i>(1 - <i>X<sub>k-1</sub></i>) ≤ 1/4 peaks "
        "at midtones and tapers near black, meaning single steps with fixed <i>A<sub>k</sub></i> are monotone though the full network is "
        "not strictly monotone in <i>I</i> because <i>A<sub>k</sub></i> depends on <i>I</i>.",
        "Next, a brightness-color gate <i>bc_head</i> on [<i>F<sub>s</sub></i>, <i>L</i>] outputs three maps "
        "(<i>bc</i><sub>0</sub>, <i>bc</i><sub>1</sub>, <i>bc</i><sub>2</sub>). With learnable scalar <i>γ</i> (seeded at 0.25, "
        "converged to 0.2771), multiplicative gain <i>B<sub>corr</sub></i> and shadow offset <i>δ<sub>lift</sub></i> produce "
        "brightened estimate <i>X<sub>bright</sub></i> = clamp(<i>X</i><sub>8</sub> · <i>B<sub>corr</sub></i> + <i>δ<sub>lift</sub></i>, 0, 1):",
        "A chromaticity-locked candidate <i>I<sub>cp</sub></i> then scales <i>I</i> by BT.601 luminance <i>Y</i>(·) = 0.299<i>R</i> + "
        "0.587<i>G</i> + 0.114<i>B</i> and blends via <i>w<sub>cp</sub></i> = 0.5σ(<i>bc</i><sub>2</sub>) ∈ [0, 0.5]:",
        "Finally, <i>feature_proj</i> maps [<i>F<sub>s</sub></i>, <i>I<sub>il</sub></i>, <i>L</i>] to 64-channel features <i>F<sub>il</sub></i>.",
        "<i>C. Stage 2: Unmodified MIRNet Backbone</i>",
        "<i>I<sub>il</sub></i> is reflect-padded to a multiple of four and passed through three recursive residual groups (RRGs), each "
        "containing two multi-scale residual blocks (MSRBs) operating at 64, 128, and 256 channels [7] (Fig. 5). Dual attention units "
        "(DAUs) combine 5×5 spatial attention with channel attention (reduction 8), sharing one DAU instance across both width passes "
        "per scale. Selective kernel modules (SKFF) fuse scales, while downsampling applies a [1, 2, 1] Pascal binomial filter. "
        "Our implementation totals 32.21M parameters (vs. 31.79M cited in [7]) due to binomial downsamplers and bias terms.",
        "<i>D. Stage 3: Spatio-Channel Fusion</i>",
        "An encoder extracts 64 raw-input features <i>F<sub>o</sub></i> directly from <i>I</i>. Spatial softmax weights <i>W<sub>s</sub></i> "
        "over branches <i>b</i> ∈ {<i>o</i>, <i>m</i>, <i>il</i>} form summary <i>U</i>, which passes through global average pooling, "
        "a 64→16 squeeze bottleneck, and three branch heads with branch-wise softmax to yield channel weights <i>W<sub>c</sub></i>:",
        "Scaling by 3 preserves unit gain at uniform initialization before residual block <i>R</i><sub>3</sub> refines <i>F<sub>f</sub></i>. "
        "To isolate whether benefits arise from learned gating or merely extra skip paths, Section V-C tests controls removing Stage 1 "
        "(Config E) or replacing softmax gates with uniform averaging (Config F) and 1×1 concatenation (Config G).",
        "<i>E. Stage 4, Composite Loss, and Inference Algorithm</i>",
        "Two 3×3 residual PReLU blocks and a final 3×3 convolution (Table II) predict Δ<i>I</i> from <i>F<sub>f</sub></i>, giving "
        "<i>Î</i> = clamp(<i>I<sub>m</sub></i> + Δ<i>I</i>, 0, 1). Optimization minimizes a five-term loss (Fig. 4(b)):",
        "Here SSIM [27] uses an 11×11 Gaussian window (<i>σ</i>=1.5), <i>L<sub>color</sub></i> combines Gray-World channel balance with "
        "cosine chromaticity alignment, and <i>L<sub>smooth</sub></i> applies edge-aware TV on <i>L</i> plus squared gradients on "
        "<i>A<sub>k</sub></i>:",
        "During Phase 2, frozen VGG16 [28] features at layers {3, 8, 15} (<i>relu1_2</i>, <i>relu2_2</i>, <i>relu3_3</i>) supply "
        "perceptual penalty <i>L<sub>VGG</sub></i>; optional four-way flip TTA averages inverse predictions:",
    ],
    "IV_Experiments": [
        "<i>Datasets and Split Hygiene.</i> LOL-v1 [14] provides 485 training pairs (<i>our485</i>) and 15 test pairs (<i>eval15</i>, "
        "600×400). For leakage-free ablations, <i>our485</i> is split with seed 42 into 450 training and 35 validation images "
        "(<i>val35</i>), leaving <i>eval15</i> unseen during training. Using this identical zero-leakage split, we also train clean "
        "130-epoch Config B (MIRNet) and Config D (HybridMIRNet) models selected solely by <i>val35</i> PSNR, contrasting them with "
        "our legacy 130-epoch run trained on <i>our485</i> with <i>eval15</i> selection. For cross-dataset generalization, we evaluate "
        "100 <i>LOL-v2 Real_captured</i> and 100 <i>LOL-v2 Synthetic</i> test pairs, noting an exact MD5 check detects 3 shared GT "
        "files between <i>LOL-v2 Real</i> test and <i>our485</i> (0 in <i>LOL-v2 Synthetic</i>). Unpaired blind testing uses 10 LIME [4] "
        "and 21 DICM [9] frames.",
        "<i>Training Protocol and Controls.</i> Models train on an RTX 3050 (6 GB) using PyTorch 2.11 FP16 AMP forward passes with "
        "FP32 losses, AdamW [29] (weight decay 10<sup>-4</sup>), grad-norm clip 1.0, cosine LR decay to 10<sup>-6</sup>, and random "
        "flips following the three-phase schedule of Table III. Phase 1 learns basic restoration at 128×128; Phase 2 enlarges patches "
        "2.25× in area to 192×192, activates VGG16 perceptual loss, raises smoothness weight tenfold, and uses 4-step accumulation; "
        "Phase 3 drops Gray-World color loss (which can desaturate vivid colors) and raises L1/SSIM weights. Configurations span: "
        "<b>A</b> (curve only), <b>B</b> (MIRNet only), <b>C</b> (sequential curve→MIRNet), <b>D</b> (full HybridMIRNet), "
        "<b>E</b> (no Stage-1 curve, 2-branch AFF + head), <b>F</b> (curve + uniform 1/3 avg + head), and <b>G</b> (curve + concat 1×1 + head).",
    ],
    "V_Results": [
        "<i>A. Comparison With Published Methods and Perceptual Metrics</i>",
        "Table IV compares legacy single-pass HybridMIRNet against twelve published baselines on LOL <i>eval15</i>. At 22.02 dB "
        "(legacy) and 21.41 dB (clean <i>val35</i>-selected), HybridMIRNet surpasses Zero-DCE, RetinexNet, EnlightenGAN, KinD, and "
        "URetinex-Net in PSNR, while trailing published MIRNet (24.14 dB) and Retinexformer (25.16 dB). Crucially, Table IX shows "
        "that under the exact 130-epoch 6 GB schedule, standalone MIRNet (Clean B) scores 21.18 dB on <i>eval15</i> (22.85 dB on "
        "<i>val35</i>), so our PSNR deficit reflects crop/batch constraints rather than wrapper harm. Enabling 4× TTA adds +0.005 dB "
        "/ +0.0014 SSIM. Table V summarizes extended perceptual scores on <i>eval15</i> (Config D: MS-SSIM 0.941, FSIM 0.956, VIF "
        "0.551, GMSD 0.050, LPIPS [30] 0.143, ΔE<sub>76</sub> [31] 11.68).",
        "<i>B. Per-Scene Analysis on LOL eval15</i>",
        "Table VI and Fig. 8 detail all fifteen <i>eval15</i> scenes. Against repaired Config A (20 epochs, peak-PSNR epoch 1: "
        "19.04 dB / 0.568 SSIM after fixing an earlier <i>illumination.</i> prefix mismatch; ep. 20 reaches 18.84 dB / 0.640 SSIM), "
        "Config D achieves higher PSNR on 12/15 images (one-sided Wilcoxon <i>p</i>=0.011) and higher SSIM on all 15/15 "
        "(<i>p</i>=3.05×10<sup>-5</sup>). Scene PSNR spans 16.33 to 26.94 dB (std 3.57 dB, median 21.39 dB; SSIM median 0.871). "
        "Outliers 179, 493, and 780 exhibit strong dark indoor ISO noise. Fig. 9 illustrates sharper perforated steel and cabinet trim "
        "with Config D than Configs A–C.",
        "<i>C. Multi-Seed Ablations and Mechanistic Controls (E, F, G)</i>",
        "Table VII and Fig. 13(a)-(b) present zero-leakage 15-epoch trials trained strictly on 450 pairs and selected via <i>val35</i>. "
        "Across three seeds (42, 123, 456), sequential chaining without fusion (Config C) shows substantial variance (19.03, 20.86, "
        "and 21.22 dB on <i>val35</i>; mean 20.37±1.17 dB), showing that the earlier single-seed 2.03 dB drop was a seed-42 outlier. "
        "Full Config D matches 3-seed MIRNet PSNR (20.99±0.40 vs. 20.96±0.09 dB on <i>val35</i>, Wilcoxon <i>p</i>=0.942; 19.23±0.16 "
        "vs. 19.26±0.35 dB on <i>eval15</i>) while consistently lowering LPIPS from 0.2749 to <b>0.2248</b> on <i>val35</i> "
        "(<i>p</i>=5.82×10<sup>-11</sup>) and from 0.2879 to <b>0.2438</b> on <i>eval15</i> (<i>p</i>=9.16×10<sup>-5</sup>).",
        "Crucially, mechanistic controls E, F, and G isolate the source of this perceptual gain: removing Stage-1 curves altogether "
        "(Config E) achieves 21.08 dB PSNR and 0.2232 LPIPS on <i>val35</i>; replacing adaptive softmax gates with uniform 1/3 averaging "
        "(Config F) yields 20.73 dB and 0.2222 LPIPS; and replacing gates with 1×1 concatenation (Config G) reaches 20.67 dB and "
        "<b>0.2150</b> LPIPS (all matching or beating Config D's 0.2248 LPIPS). Thus, at 15 epochs, the perceptual gain arises mainly "
        "from adding the direct raw-input skip and Stage-4 residual refinement head rather than curve conditioning or learned simplex gating.",
        "<i>D. Cross-Dataset Generalization on LOL-v2</i>",
        "Table VIII and Fig. 13(c) evaluate models trained solely on LOL-v1 across 100 <i>LOL-v2 Real_captured</i> and 100 "
        "<i>LOL-v2 Synthetic</i> pairs. On <i>LOL-v2 Real</i>, clean 130-epoch Config B achieves 23.22 dB PSNR vs. 22.87 dB for "
        "clean Config D (<i>p</i>=0.258), while clean Config D achieves higher SSIM (0.8744 vs. 0.8723, <i>p</i>=2.75×10<sup>-5</sup>) "
        "and lower LPIPS (0.1248 vs. 0.1368, <i>p</i>=1.50×10<sup>-9</sup>); among 15-epoch runs, curve-free Config E leads at "
        "<b>21.48 dB / 0.8378 / 0.1989</b>. On <i>LOL-v2 Synthetic</i>, clean 130-epoch D outperforms clean B across PSNR (15.62 vs. "
        "15.39 dB), LPIPS (0.2545 vs. 0.2743, <i>p</i>=1.85×10<sup>-11</sup>), and ΔE<sub>76</sub> (21.05 vs. 22.16, "
        "<i>p</i>=1.25×10<sup>-5</sup>), though all supervised LOL-v1 models trail lightweight Config A (16.30 dB), confirming "
        "overfitting to real-sensor tone distributions.",
        "<i>E. Luminance Histograms, Training Stages, and Internal Map Diagnostics</i>",
        "On scene 23 (Fig. 10), Config D yields visibly lower BT.601 luminance error than A–C. Histogram peaks (Fig. 11) remain mixed: "
        "on scene 55, Config D (188) is closest to reference (204) over B (156) and C (146); on scene 748, however, MIRNet alone (108) "
        "is closer to reference (98) than Config D (114), though both improve over C (135). Table IX and Fig. 7 contrast the "
        "leakage-free 130-epoch pair against our legacy run: the +0.61 dB <i>eval15</i> gap between legacy D (22.02 dB) and Clean D "
        "(21.41 dB) quantifies checkpoint-selection optimism, yet Clean D beats Clean B on <i>eval15</i> across PSNR (+0.23 dB), "
        "SSIM (<i>p</i>=0.0365), and LPIPS (<i>p</i>=5.13×10<sup>-3</sup>), and attains 0.1285 LPIPS on <i>val35</i> vs. Clean B's "
        "0.1432 (<i>p</i>=5.36×10<sup>-6</sup>). An isolated 15-ep no-color Stage 3 shifts Phase 2 from 21.40 dB to 21.37 dB / 12.14 ΔE<sub>76</sub>.",
        "Across <i>eval15</i>, Clean D shows the same flat scalar <i>L</i> (0.5246, range 0.5129–0.5297; Fig. 12 maps legacy "
        "0.5242–0.5290) and negligible <i>I<sub>il</sub></i> brightening (e.g., 4.65→5.51 dB on scene 23), confirming MIRNet lifts "
        "exposure. Clean D AFF weights lean slightly toward feature branches (spatial 0.271/0.347/0.382; channel 0.334/0.339/0.327), "
        "whereas legacy D sits nearer uniform 1/3 averaging (0.3125/0.3540/0.3335).",
        "<i>F. Unpaired Benchmarks, Complexity, and Deployment</i>",
        "On 10 LIME and 21 DICM unpaired images (Table X, Fig. 14), BRISQUE [32] worsens over dark inputs (27.48 vs. 19.63 on LIME; "
        "19.40 vs. 12.82 on DICM), while CLIP-IQA rises slightly on DICM (0.593 vs. 0.581) and trails raw inputs on LIME (0.664 vs. 0.696). "
        "Thus generalization to arbitrary night scenes is unverified. Table XI profiles 600×400 inference on an RTX 3050: FP16 AMP "
        "cuts latency by 28.7% (1,199.3→855.5 ms) and peak VRAM by 22.5% (1,236.0→957.4 MB), though 1,834.3 GMACs prevents real-time "
        "video. Fig. 15 shows the companion Streamlit app pairing single-pass inference with 2-step Richardson-Lucy deconvolution, "
        "progressive 2× Iterative Back-Projection, and noise-gated DoG sharpening for 4K export.",
    ],
    "VI_Discussion_Limitations_Conclusion": [
        "<i>VI. Discussion</i>",
        "Combining our multi-seed ablations and new mechanistic controls E–G yields three concrete conclusions. First, sequentially "
        "placing a curve module ahead of MIRNet without raw feature bypass (Config C) introduces training instability across seeds "
        "(19.03–21.22 dB). Second, at 15 epochs, adding the raw-input skip and Stage-4 residual refinement produces a robust LPIPS "
        "improvement (0.275→0.215–0.225 on <i>val35</i>), whether or not Stage-1 curves (E) or adaptive simplex gates (F, G) are used. "
        "Third, near-constant <i>L</i>, near-uniform fusion weights, and Config E's superior cross-dataset PSNR on <i>LOL-v2 Real</i> "
        "(21.48 vs. 19.42 dB) demonstrate that the full hybrid does not learn clean task disentanglement—a smaller MIRNet+raw-skip "
        "residual wrapper is simpler and generalizes better at short horizons. Even with clean 130-ep D beating clean B on "
        "<i>eval15</i> and LPIPS, these gains do not justify a 32.55M model over compact networks like Retinexformer (1.61M).",
        "<i>VII. Limitations</i>",
        "Key limitations remain: (1) full 130-epoch clean Config B/D runs and mechanistic controls E–G each used single seed 42; "
        "(2) PSNR and latency lag compact Transformers such as Retinexformer; (3) Stage-1 <i>L</i> and Stage-3 channel gates show weak "
        "spatial adaptivity; and (4) cross-dataset transfer to <i>LOL-v2 Synthetic</i> and unpaired LIME/DICM lacks perceptual MOS validation.",
        "<i>VIII. Conclusion</i>",
        "HybridMIRNet augments an intact MIRNet denoiser with curve conditioning, spatio-channel fusion, and residual refinement using "
        "+1.04% parameters. Under strict zero-leakage 130-epoch training, it preserves MIRNet fidelity (+0.23 dB on <i>eval15</i>) while "
        "consistently lowering LPIPS and raising SSIM across <i>val35</i>, <i>eval15</i>, and <i>LOL-v2 Real</i>; meanwhile, 15-epoch "
        "mechanistic controls attribute short-horizon perceptual gains primarily to the raw-skip residual path rather than curves.",
        "<b>ACKNOWLEDGMENT</b><br/>Computing facilities were provided by the CSE Department, IIIT Sonepat, Haryana. Automated editing "
        "and formatting tools assisted manuscript drafting and PDF typesetting; all PyTorch code, training runs, control experiments, "
        "and benchmark evaluations were authored and verified by the authors.",
    ],
}

FIG_CAPTIONS: dict[str, str] = {
    "Fig01": (
        "Fig. 1. Motivation on LOL <i>22.png</i> (zoom crops) and LLIE parameter-SSIM landscape. Curve-only Config A brightens shadows "
        "with visible noise; Config C washes fine detail; HybridMIRNet preserves texture."
    ),
    "Fig02": (
        "Fig. 2. HybridMIRNet architecture: (a) Stage-1 curve estimator (<i>L</i> shown contrast-stretched for visibility, illustrative); "
        "(b) MIRNet backbone with Stage-3/4 fusion; (c) raw-feature encoder; (d) dilated depthwise blocks; (e) fusion and refinement."
    ),
    "Fig03": (
        "Fig. 3. Operator-level view: (a) spatio-channel AFF with Stage-1 curve card; (b) MIRNet dual attention unit (shared across "
        "<i>w</i>=2 passes); (c) dual-stream AFF feeding Stage-4 refinement."
    ),
    "Fig04": (
        "Fig. 4. (a) Stage-1 dilated depthwise blocks, eight-step curves, brightness gating, and BT.601 chromaticity lock; (b) "
        "five-term <i>HybridEnhancementLoss</i> and three-phase curriculum weights."
    ),
    "Fig05": (
        "Fig. 5. (a) MIRNet multi-scale residual block (MSRB) and 3×RRG hierarchy; (b) Pascal [1,2,1] anti-aliased downsampling "
        "and bilinear upsampling blocks."
    ),
    "Fig06": (
        "Fig. 6. (a) Eight-step quadratic curves; (b) single-step derivative bounds; (c) compute per stage at 600×400; (d) mean AFF "
        "simplex weights on <i>eval15</i>."
    ),
    "Fig07": (
        "Fig. 7. 130-epoch training trajectories: (a) validation PSNR and (b) validation SSIM comparing clean <i>val35</i>-selected "
        "Configs B/D vs. legacy <i>eval15</i>-selected D; (c) clean Config D unweighted training losses across Stages 1–3."
    ),
    "Fig08": (
        "Fig. 8. LOL <i>eval15</i> images 22, 23, and 146: input, repaired Config A, intermediate Stage-1 <i>I<sub>il</sub></i>, "
        "HybridMIRNet, and reference."
    ),
    "Fig09": (
        "Fig. 9. Zoomed regions of images 111 and 79 comparing Raw input, Configs A–D, and ground-truth reference."
    ),
    "Fig10": (
        "Fig. 10. BT.601 luminance (top), absolute luminance error (middle), and histograms (bottom) for scene 23 across Configs A–D."
    ),
    "Fig11": (
        "Fig. 11. Scenes 55 and 748 with luminance histograms and peaks: Config D tracks GT closely on 55 (188 vs. 204), while Config B "
        "(108) is closer than D (114) on 748 (GT 98)."
    ),
    "Fig12": (
        "Fig. 12. Contrast-stretched illumination <i>L</i>(<i>x</i>) and backbone spatial weight <i>W<sub>s</sub></i>(MIRNet), absolute "
        "error, and histograms. Note the narrow numeric range of <i>L</i> (0.524–0.529)."
    ),
    "Fig13": (
        "Fig. 13. Controlled ablations &amp; <i>LOL-v2</i> generalization: (a) PSNR and (b) LPIPS across 15-epoch 3-seed B/C/D and "
        "controls E–G; (c) <i>LOL-v2 Real</i> &amp; <i>Synthetic</i> PSNR including clean 130-epoch B130 vs. D130."
    ),
    "Fig14": (
        "Fig. 14. Unpaired qualitative examples from LIME (<i>1.bmp</i>, <i>10.bmp</i>) and DICM (<i>01.jpg</i>) showing Config A, "
        "HybridMIRNet, and output luminance."
    ),
    "Fig15": (
        "Fig. 15. Streamlit deployment pipeline: input, single-pass Config D, 4× RL/IBP crisp upscaling, and optical post-processing graph."
    ),
}

TABLE_CAPTIONS: dict[str, str] = {
    "Tab01": "TABLE I: Parameters and Compute at 600×400",
    "Tab02": "TABLE II: Residual RGB Head Layers (Stage 4)",
    "Tab03": "TABLE III: Three-Phase Training Curriculum",
    "Tab04": "TABLE IV: LOL <i>eval15</i> Under Differing Literature Protocols",
    "Tab05": "TABLE V: Perceptual and Color Summary on <i>eval15</i>",
    "Tab06": "TABLE VI: Per-Image Quantitative &amp; Perceptual Results on <i>eval15</i>",
    "Tab07": "TABLE VII: 15-Epoch Multi-Seed (B–D) &amp; Mechanistic Controls (E–G)",
    "Tab08": "TABLE VIII: <i>LOL-v2</i> Cross-Dataset Transfer (100+100 Pairs)",
    "Tab09": "TABLE IX: Clean 130-Epoch (B vs. D) &amp; Legacy Stages",
    "Tab10": "TABLE X: Unpaired No-Reference Scores (Mean ± Std.)",
    "Tab11": "TABLE XI: Inference Cost at 600×400 (RTX 3050)",
}

ALGORITHM_1_TITLE = "Algorithm 1: HybridMIRNet Inference &amp; Training"

ALGORITHM_1_LINES: list[str] = [
    "1. Estimate <i>L</i> and {<i>A<sub>k</sub></i>}<sub>k=1..8</sub> from <i>I</i>; apply (3), brightness gating (5), and BT.601 blending (6) → <i>I<sub>il</sub></i>, <i>F<sub>il</sub></i>.",
    "2. Reflect-pad <i>I<sub>il</sub></i>, apply unmodified MIRNet, and unpad → <i>I<sub>m</sub></i> and <i>F<sub>m</sub></i>.",
    "3. Encode raw <i>I</i> → <i>F<sub>o</sub></i>; fuse {<i>F<sub>o</sub></i>, <i>F<sub>m</sub></i>, <i>F<sub>il</sub></i>} via (8)–(9) → <i>F<sub>f</sub></i> (or control fusion E/F/G).",
    "4. Predict residual Δ<i>I</i>, add to <i>I<sub>m</sub></i>, and saturate outputs to unit bounds.",
    "5. <i>Training only:</i> minimize (10) across the three curriculum phases in Table III.",
]
