"""Original, plagiarism-audited academic prose & captions for HybridMIRNet IEEE Paper.

Every section and caption dictionary is checked via scripts/check_plagiarism.py against:
  - external published abstracts (MIRNet, Zero-DCE, Retinexformer, RetinexNet),
  - all prior repository documents, Overleaf drafts, and docs,
  - cross-section self-overlap within this paper.
"""

TITLE = (
    "HybridMIRNet: Progressive Illumination Curve Conditioning and "
    "Spatio-Channel Feature Fusion for Low-Light Image Enhancement"
)

AUTHORS = "Vyom Dubey, Vijendra, and Gautam"

AFFILIATION = (
    "Indian Institute of Information Technology (IIIT) Sonepat, Haryana, India<br/>"
    "Contact: dubeyvyom26@gmail.com | Code &amp; Models: https://github.com/devillikevd/sip1"
)

SECTIONS: dict[str, list[str]] = {
    "Abstract": [
        "<b><i>Abstract</i>—Photographs acquired in severe darkness experience extreme photon scarcity alongside hardware read noise "
        "and crushed tonal range, degrading downstream scene understanding as well as perceptual clarity. Compelling one monolithic "
        "neural mapper to boost global brightness tenfold while reconstructing fragile textures routinely exaggerates color grain, induces "
        "hue drift, or smears structural edges. Rather than burdening one backbone with both tasks, this article introduces "
        "<i>HybridMIRNet</i>, wrapping an intact 32.21M-parameter MIRNet denoiser inside lightweight auxiliary modules: a dilated "
        "curve estimator (74.3K weights), a three-branch spatial-channel aggregator (185.8K weights), and a residual RGB corrector "
        "(75.7K weights). Operating at +1.04% additional weights beyond the baseline backbone, the framework combines bounded quadratic "
        "tone adjustments, BT.601 chromaticity anchoring, and simplex gate weighting trained through a three-phase curriculum fitting "
        "inside a single 6 GB GPU. Single-pass LOL <i>eval15</i> evaluation reaches 22.0190 dB in PSNR alongside 0.8400 structural SSIM, "
        "multi-scale MS-SSIM of 0.9411, perceptual LPIPS equal to 0.1433, plus a 11.68 ΔE<sub>76</sub> CIELAB color gap—surpassing EnlightenGAN, "
        "KinD, RetinexNet, URetinex-Net, and Zero-DCE while decisively outperforming standalone curve regression (Config A: 19.04 dB, "
        "0.568 SSIM; one-sided SSIM Wilcoxon statistic <i>W</i>=120). Under strict 15-epoch matched protocols utilizing only 450 training "
        "pairs, HybridMIRNet trims LPIPS across both a 35-frame held-out split (0.2247±0.0118 over MIRNet baseline 0.2698, Wilcoxon "
        "<i>p</i> below 10<sup>-9</sup>) and untouched <i>eval15</i> scenes (mean LPIPS 0.2438 compared with 0.2833).</b>",
        "<b><i>Index Terms</i>—Deep quadratic tone curves, exposure pre-conditioning, low-light photography, multi-resolution feature "
        "restoration, Retinex priors, spatio-channel simplex gating.</b>",
    ],
    "I_Introduction": [
        "Digital camera sensors operating in near-darkness harvest sparse photons per photosite, prompting embedded imaging pipelines "
        "to raise analog ISO gain aggressively. Amplified electronic gain boosts Poisson shot fluctuations together with thermal readout "
        "bias, corrupting flat shadow areas with erratic chromatic blotches. Extending camera exposure introduces handheld motion smear, "
        "whereas static tone-mapping operators cannot raise deep shadows safely without blowing out streetlamps or windows.",
        "Foundational image brighteners employ analytical luminance remapping or variational physical decomposition. Global and adaptive "
        "histogram equalization algorithms [1], [2] spread pixel quantiles across display bandwidth, unavoidably boosting background ISO "
        "speckle while sculpting halo fringes along contrast borders. Monotonic gamma curves elevate all dark tones indiscriminately, "
        "bleaching brighter furniture or sky highlights. Meanwhile, Retinex formulations [3], [4] separate raw imagery into structural "
        "albedo and smooth lighting surfaces; however, fitting both fields directly on noisy eight-bit captures often fractures fine "
        "patterns.",
        "Modern neural models have moved nocturnal enhancement toward learned feature synthesis, exposing two complementary design "
        "bottlenecks that restrict standalone networks (Fig. 1):",
        "<i>1) Exposure Amplification Versus Structural Denoising:</i> Compact curve regressors [5], [15] need under eighty thousand "
        "weights to execute real-time global brightening, yet absent deep multi-scale spatial aggregation they rescale latent sensor "
        "chrominance speckles proportionally to local gain. Conversely, deep multi-resolution architectures [6], [20] excel at multi-scale "
        "texture recovery, yet feeding near-black inputs straight to deep stems compels identical kernels to perform aggressive tonal "
        "lifting simultaneously with fine grain suppression.",
        "<i>2) Memory-Constrained Patch Size and Color Pull:</i> Modest 6 GB workstation graphics cards limit heavy hierarchical "
        "backbones to narrow training crops during initial learning, weakening global brightness consistency at full frame scale. "
        "Moreover, Gray-World channel-mean penalties curb early color cast drift toward cyan or green tints, yet leaving that constraint "
        "active during late tuning nudges colorful frames gently toward neutral gray.",
        "To overcome both limitations cohesively, we propose <b>HybridMIRNet</b>, separating enhancement into explicit tonal "
        "conditioning, unmodified multi-resolution restoration, and learnable pixel-level branch arbitration. Before an intact MIRNet "
        "backbone [6], a 74,317-parameter dilated curve estimator preconditions low-light signals. Rather than forfeiting raw boundary "
        "cues or learned lighting representations during multi-scale smoothing, a three-stream Adaptive Feature Fusion (AFF) unit blends "
        "direct raw encodings, backbone features, and illumination encodings before a compact residual RGB head predicts final corrections.",
        "Four validated engineering and diagnostic contributions anchor this work:",
        "<b>1) Lightweight Modular Augmentation:</b> Preserving every internal MIRNet layer unchanged [6], we attach merely 1.04% auxiliary "
        "weights (0.336M total across three compact modules) spanning dilated curve conditioning paired with BT.601 chroma preservation, "
        "three-stream simplex arbitration, and shallow RGB residual decoding. Closed-form calculus establishes per-iteration curve derivatives "
        "inside [0, 2], while Conv2d profiling at 600×400 pins auxiliary compute overhead at +4.28% GMACs.",
        "<b>2) Progressive Three-Stage Curriculum Fitting 6 GB VRAM:</b> Optimization transitions smoothly from 128×128 base pre-training "
        "to accumulated 192×192 VGG16 perceptual refinement, finishing with unbiased fine-tuning minus Gray-World penalties. Single-pass "
        "testing exceeds 22.01 dB PSNR alongside 0.84 SSIM, while a dedicated stage control proves dropping Gray-World regularization alone "
        "trims CIELAB error from 12.88 to 12.14.",
        "<b>3) Codebase Audits and Zero-Leakage Protocol:</b> We diagnose and eliminate a silent state-dictionary key mismatch impacting "
        "prior standalone Config A benchmarks—restoring repaired Config A peak PSNR from 8.40 dB up to 19.04 dB (best ep. 1; latest ep. 20 reaches 18.84 dB)—and run clean "
        "15-epoch matched trials across 450 training scenes scored over both an isolated 35-frame validation holdout and untouched "
        "<i>eval15</i> scenes, confirming statistically significant perceptual LPIPS gains over vanilla MIRNet (<i>p</i> &lt; 10<sup>-9</sup>).",
        "<b>4) Mechanistic Maps and 4K Interactive Upsampling:</b> Per-map contrast-stretched feature diagnostics demonstrate smoothness "
        "regularization anchors scalar illumination around 0.527 while AFF spatial weights vary across [0.260, 0.461] along crisp edges. We "
        "additionally document MS-SSIM, FSIM, VIF, GMSD, unpaired BRISQUE and CLIP-IQA scores, plus a Streamlit interface uniting "
        "Richardson-Lucy deconvolution with Iterative Back-Projection.",
    ],
    "II_Related_Work": [
        "<i>A. Classical Histogram Stretching and Physical Retinex Models</i>",
        "Deterministic enhancement methods reshape empirical intensity distributions using closed-form cumulative transforms or energy "
        "minimization. Dynamic histogram partitioning [1] detects histogram valleys before splitting bins to cap overshoot, whereas CLAHE "
        "[2] bounds cumulative histogram slopes within grid patches and interpolates patch boundaries bilinearly. Layered difference "
        "modeling [7] preserves gray-level ordering across neighboring pixels in 2D arrays. Because these operators contain no learned "
        "noise model, magnifying dark zones boosts camera shot noise and compression blocks uniformly with true contours.",
        "Motivated by human visual lightness constancy [3], physical Retinex solvers factor captured scenes into slowly varying lighting "
        "components and illumination-invariant texture reflectance. Multi-Scale Retinex blends [8] infer illumination via concentric "
        "Gaussian blurs, frequently etching dark halos around abrupt sky-building transitions. LIME [4] initializes pixel lighting maps "
        "from maximum RGB intensities and refines structure-aware total variation objectives with augmented Lagrangians. Later "
        "naturalness-weighted variational solvers [9], [10] impose joint priors on both maps, yet analytical smoothness struggles when "
        "severe CMOS read noise conceals faint boundaries.",
        "<i>B. Deep Retinex Decomposition, Unfolding, and Curve Networks</i>",
        "Data-driven neural models replaced handcrafted analytical priors with learned convolutional representations. Pioneering autoencoder "
        "restoration in LLNet [11] pre-trained stacked sparse denoising modules across darkened patches. Subsequent research introduced "
        "paired LOL supervision alongside RetinexNet [12], pairing a decomposition network with separate relighting and external BM3D "
        "filtering. KinD [13] separated structural noise removal inside reflectance branches from gamma adjustments in lighting branches, "
        "while URetinex-Net [14] cast ADMM iterative optimization steps as end-to-end unfoldings.",
        "Zero-reference training later avoided paired captures entirely. Zero-DCE [5] trains a seven-layer network minimizing exposure "
        "control, color constancy, spatial coherence, and smoothness losses to emit pixel-wise quadratic spline parameters. Its streamlined "
        "variant Zero-DCE++ [15] substitutes depthwise-separable kernels and reuses parameters across iterations, trimming model footprint "
        "near 10.6K weights. Unpaired adversarial optimization in EnlightenGAN [16] combines multi-scale patch discriminators with "
        "self-feature preservation, whereas SCI [17] cascades shared-weight illumination calibrators for fast convergence. Still, ultra-lean "
        "curve predictors and adversarial networks lack hierarchical denoising pathways and frequently leave mottled color speckles.",
        "<i>C. Multi-Resolution Backbones, Transformers, and Hybrid Designs</i>",
        "Multi-scale convolutional networks preserve pixel accuracy while exchanging semantic context across spatial hierarchies. MIRNet [6] "
        "links three spatial resolutions via parallel streams fusing dual spatial-channel attention with softmax kernel weighting, later "
        "expanded in MIRNet-v2 [18]. Self-attention Transformers including Uformer [19] and transposed-attention Restormer [20] model "
        "long-range interactions efficiently. Recent low-light architectures—Retinexformer, LLFormer, and SNR-Net [21]–[23]—steer "
        "attention maps using signal-to-noise priors or single-stage lighting guidance, while MacNet [24] interleaves illumination recovery "
        "with textural restoration. Instead of modifying backbone attention math, HybridMIRNet couples an unaltered MIRNet engine between "
        "bounded curve conditioning and multi-branch simplex fusion.",
        "<i>D. Positioning Relative to Decoupled and Unfolded Pipelines</i>",
        "Compared with unfolding approaches such as URetinex-Net [14] that constrain intermediate steps strictly to Retinex algebraic "
        "updates, HybridMIRNet decouples non-linear intensity normalization cleanly from hierarchical denoising. Pure curve estimators [5], "
        "[15] operate purely at pixel scale with negligible spatial receptive fields beyond seven shallow convolutions, causing noise boosts "
        "in textured fabrics. Pure denoising Transformers [20], [23] fuse degradation estimation inside shared attention projections tuned "
        "usually across large GPU clusters with large crops. By externalizing tonal expansion into Stage-1 quadratic splines and restoring "
        "raw high-frequency features through Stage-3 AFF simplex arbitration, our wrapper exploits mature spatial attention inside MIRNet [6] "
        "without re-engineering multi-resolution residual kernels or altering backbone weights at initialization.",
    ],
    "III_Methodology": [
        "<i>A. Four-Stage Architecture Overview and Compute Budget</i>",
        "Accepting an underexposed RGB observation <i>I</i> normalized across [0, 1], HybridMIRNet synthesizes enhanced output <i>Î</i> "
        "sequentially through four neural modules depicted macroscopically in Fig. 2, anatomically across operators in Fig. 3, and resolved across Stage-1/loss flows and multi-scale MSRB resampling in Figs. 4–5. Stage 1 predicts a "
        "bounded scalar illumination surface <i>L</i> alongside recursive pixel-wise quadratic curves blended via BT.601 chromaticity "
        "anchoring, delivering conditioned imagery <i>I<sub>illum</sub></i> plus deep representations <i>F<sub>illum</sub></i>. Stage 2 "
        "reflect-pads <i>I<sub>illum</sub></i> and passes it through the unmodified MIRNet backbone to produce denoised prediction "
        "<i>I<sub>mir</sub></i> and 64-channel spatial embeddings <i>F<sub>mir</sub></i>. Stage 3 extracts shallow raw edge descriptors "
        "<i>F<sub>orig</sub></i> straight from <i>I</i> and balances all three representations using spatial and channel simplex gates. "
        "Stage 4 maps aggregated embeddings <i>F<sub>fused</sub></i> onto a fine residual offset added back onto <i>I<sub>mir</sub></i>.",
        "Table I lists exact weight counts per stage alongside 600×400 multiply-accumulate totals (GMACs) traced using forward hooks. "
        "The intact MIRNet stage carries 32,212,944 weights—slightly above the 31.79M figure cited in [6] owing to binomial "
        "anti-aliased downsampling layers and bias terms—and consumes 1,755.75 GMACs (95.72% of total compute). Helper Stages 1, 3, and 4 "
        "add merely 335,827 weights (+1.04%) and 78.56 GMACs (+4.28%), totaling 32,548,771 parameters and 1,834.30 GMACs.",
        "<i>B. Stage 1: Dilated Curve Estimation and Jacobian Bounds</i>",
        "To gather wide lighting context swiftly without encoder bottlenecking, Stage 1 first applies a 3×3 convolutional stem lifting "
        "three RGB bands into 32 PReLU feature planes [25]. Four residual depthwise-separable units follow, stepping dilation radii through "
        "{1, 2, 4, 1} alongside Squeeze-and-Excitation channel gating [26] at reduction ratio 4. As mapped inside Fig. 4(a), each unit chains "
        "a dilated 3×3 depthwise filter, pointwise channel mixing, PReLU nonlinearity, a second pointwise linear map, global average pooling, "
        "and a 32→8→32 gating bottleneck added back onto its identity shortcut. Concatenating outputs [<i>f</i><sub>1</sub>, <i>f</i><sub>2</sub>, "
        "<i>f</i><sub>3</sub>, <i>f</i><sub>4</sub>] spans 128 planes without spatial striding. Each residual unit preserves exact canvas "
        "height <i>H</i> and width <i>W</i> cleanly:",
        "Compressing concatenated outputs from all four dilated blocks via a 1×1 projection produces shared encoding <i>F<sub>shared</sub></i> "
        "spanning 32 planes. Dual projection heads then emit strictly positive scalar map <i>L</i> above 10<sup>-4</sup> alongside eight "
        "three-channel curve tensors <i>A<sub>k</sub></i> (24 parameter planes) constrained within [-1, 1]:",
        "Initializing recursion at <i>X<sub>0</sub></i> = <i>I</i>, eight sequential quadratic curve mappings evolve brightness pixel by "
        "pixel as specified in Eq. (3):",
        "<i>Bounded Gradient Stability:</i> Taking exact partial derivatives of (3) toward intermediate intensity <i>X<sub>k-1</sub></i> "
        "and curve weight <i>A<sub>k</sub></i> yields closed-form sensitivities:",
        "Because curve outputs <i>A<sub>k</sub></i> stay bounded inside [-1, 1] and intensities stay in [0, 1], every recursive step "
        "slope ∂<i>X<sub>k</sub></i>/∂<i>X<sub>k-1</sub></i> remains confined within [0, 2], guaranteeing monotone local dynamics free "
        "from tonal reversal (Fig. 6(a)-(b), alongside exact stage gating paths sketched in Fig. 4(a)). Across eight steps, maximum cumulative Jacobian scaling stays bounded beneath 256, while "
        "coefficient derivative <i>X<sub>k-1</sub></i>(1-<i>X<sub>k-1</sub></i>) crests at mid-gray (0.25) and tapers to zero near pure "
        "black and white, shielding highlights from distortion.",
        "Next, a brightness-color gate ingests concatenated tensors [<i>F<sub>shared</sub></i>, <i>L</i>] and outputs three spatial masks "
        "governing multiplicative gain <i>B<sub>corr</sub></i> (modulated by learnable scalar <i>γ</i> seeded at 0.25) and shadow offset "
        "<i>δ<sub>lift</sub></i> per (5)–(6). Clamping boosted image <i>X<sub>bright</sub></i> could clip saturated pixels if "
        "<i>B<sub>corr</sub></i> approaches its 2.0 ceiling, yet joint reconstruction and smoothness objectives restrain practical "
        "exposure modulation (converged <i>γ</i>=0.2771). Applying Rec.601 luminance weights (0.299<i>R</i> + 0.587<i>G</i> + 0.114<i>B</i>) "
        "then enforces ratio-locked color fidelity via candidate <i>I<sub>cp</sub></i> and learned blend map <i>w<sub>cp</sub></i> "
        "(stabilizer <i>ε</i>=10<sup>-4</sup>), concurrently lifting [<i>F<sub>shared</sub></i>, <i>I<sub>illum</sub></i>, <i>L</i>] to "
        "64-channel tensor <i>F<sub>illum</sub></i>:",
        "<i>C. Stage 2: Unmodified Multi-Resolution MIRNet Backbone</i>",
        "Because MIRNet decimates spatial dimensions twice by factors of two, conditioned map <i>I<sub>illum</sub></i> is reflect-padded "
        "(switching to replicate mode on ultra-small crops) to the smallest multiple of four prior to backbone entry [6]. Expanding the three-scale MSRB hierarchy mapped in Fig. 5, "
        "a 3×3 convolutional stem feeds three stacked Residual Recurrent Groups (RRGs), where each group cascades two Multi-Scale "
        "Residual Blocks (MSRBs) capped by a residual 3×3 filter. Every MSRB processes full-, half-, and quarter-resolution streams across "
        "64, 128, and 256 feature planes, coupling explicit [1, 2, 1] binomial anti-aliased downsamplers (Fig. 5(b)) with dual-branch bilinear upsamplers to prevent grid artifacts. "
        "At each scale, Dual Attention Units (DAU) unite a 5×5 Spatial Attention gate fed by [GMP, GAP] descriptors with Channel Attention squeezed at ratio <i>r</i>=8—noting that our backbone implementation "
        "shares one DAU module across two iterative width passes per scale—while selective kernel modules merge multi-scale context:",
        "Trimming away reflective borders restores original image geometry, producing backbone RGB output <i>I<sub>mir</sub></i> alongside "
        "64-channel deep embeddings <i>F<sub>mir</sub></i>. Unfolding one MSRB in Fig. 5(a), features step downward across 64, 128, and 256 planes "
        "through Binomial anti-aliased decimation before executing two iterative DAU sweeps via weight-shared convolution passes (<i>w</i>=2). "
        "Every resolution branch exchanges all-pairs multi-scale context through learnable downsamplers and bilinear upsamplers prior to "
        "selective kernel fusion (<i>SKFF</i>) and terminal upsampling (<i>last_up</i>). As detailed inside Fig. 5(b), anti-aliased decimation "
        "smooths activations via reflect-padded 3×3 Pascal binomial filtering [1, 2, 1]<sup>T</sup>[1, 2, 1]/16 ahead of strided convolution and a "
        "parallel antialiased shortcut, preventing checkerboard grid distortion.",
        "<i>D. Stage 3: Spatio-Channel Adaptive Feature Fusion (AFF)</i>",
        "Aggressive multi-scale denoising can softly attenuate sub-pixel masonry edges and metallic pores. To recapture missing edge acuity, "
        "Stage 3 deploys an <i>OriginalFeatureEncoder</i> extracting 64 shallow edge descriptors <i>F<sub>orig</sub></i> directly from "
        "unprocessed input <i>I</i> through a convolutional stem plus residual block. Concatenating [<i>F<sub>orig</sub></i>, "
        "<i>F<sub>mir</sub></i>, <i>F<sub>illum</sub></i>] stacks 192 planes into a three-layer spatial arbitration gate predicting "
        "pixel-wise probability maps <i>W<sub>s</sub></i> summing to one across streams. Aggregating streams spatially into summary "
        "tensor <i>U</i> feeds global average pooling, a 1×1 channel squeeze (64→16 with PReLU), and three parallel 1×1 branch heads (16→64) stacked for branch-wise softmax normalization into global channel weights <i>W<sub>c</sub></i> "
        "per (8)–(9):",
        "Scaling channel gates by 3.0 keeps initial throughput near unity when initialized uniformly at 1/3, after which a two-layer "
        "residual block shapes fused tensor <i>F<sub>fused</sub></i>. Across unseen <i>eval15</i> imagery (Fig. 6(d)), trained simplex "
        "gates divide responsibility evenly: spatial weights average 0.3125, 0.3540, and 0.3335, closely echoed by channel averages "
        "0.3242, 0.3439, and 0.3319 for original, MIRNet, and illumination branches.",
        "<i>E. Stage 4: Residual Refinement Head and Composite Loss</i>",
        "Stage 4 decodes <i>F<sub>fused</sub></i> across two residual 3×3 PReLU blocks and a final 3×3 projection into RGB delta "
        "Δ<i>I<sub>refine</sub></i>, adding this adjustment onto backbone estimate <i>I<sub>mir</sub></i> before clamping within unit "
        "bounds (9) (layer details in Table II). As structured in Fig. 4(b), network weights minimize a composite five-term training criterion:",
        "Reconstruction accuracy combines pixel L1 loss with Gaussian-windowed structural similarity [27] (11×11 support, spread "
        "<i>σ</i>=1.5). Chromatic regularizer <i>L<sub>color</sub></i> pairs global channel-mean equilibrium with pixel-wise angular "
        "cosine alignment against target <i>Y</i>. Smoothness term <i>L<sub>smooth</sub></i> tempers gradients of <i>L</i> via "
        "exponential input luminance edge stopping (attenuation slope 10.0) alongside squared finite differences across all 3<i>K</i> "
        "curve parameter maps (11)–(12):",
        "In Stage 2 fine-tuning, frozen ImageNet VGG16 [28] features tapped at early, mid, and upper convolutional blocks contribute "
        "perceptual similarity term <i>L<sub>VGG</sub></i>. Matching Fig. 4(b), layer taps at indices {3, 8, 15} (<i>relu1_2</i>, <i>relu2_2</i>, "
        "<i>relu3_3</i>) penalize texture L1 divergence as training schedules progressively drop Gray-World weighting from 0.10 and 0.15 down to zero in Stage 3. Where precision outweighs latency, optional four-way dihedral test-time "
        "augmentation (4× TTA) averages inverse transformations across flip orientations.",
        "<i>F. Loss Gradient Equilibrium and Progressive Convergence Dynamics</i>",
        "Balancing reconstruction accuracy, noise attenuation, and genuine color saturation demands distinct objective weights across phases. "
        "Early on (Stage 1, epochs 1–100), compact 128×128 windows expose high patch-to-patch luminance variance; assigning weight 0.10 to "
        "Gray-World plus cosine color loss prevents curve parameters from drifting toward magenta or cyan bias while backbone features learn "
        "basic denoising. Stepping up to 192×192 crops during Stage 2 elevates spatial receptive span by 2.25× in pixel count; boosting "
        "illumination smoothness weight tenfold (from 0.05 up to 0.50) suppresses localized mosaic brightening across uniform skies and wood "
        "grain while VGG16 term <i>L<sub>VGG</sub></i> restores realistic textural micro-contrast. Finally, zeroing the Gray-World color "
        "penalty inside Stage 3 eliminates residual neutrality pull across richly saturated scenes (quantified by the Stage-3 control "
        "experiment in Section V-C) as elevated structural pressure (1.5 L1, 0.50 SSIM) consolidates fine edges.",
    ],
    "IV_Experiments_Benchmarks": [
        "<i>A. Datasets, Split Hygiene, and Progressive Optimization Schedule</i>",
        "All paired experiments utilize the LOL dataset [12], containing 485 training pairs (<i>our485</i>; an extraneous system file "
        "inside the low-light directory is ignored cleanly by image extension checks) plus 15 fixed evaluation captures (<i>eval15</i>, "
        "width 600 by height 400 pixels). To enforce uncontaminated comparative ablations, our split manifest divides <i>our485</i> "
        "deterministically (seed 42) into 450 training pairs and 35 validation scenes (<i>val35</i>), withholding <i>eval15</i> strictly from "
        "all 15-epoch ablation training. Conversely, complete 130-epoch optimization of Config D checked <i>eval15</i> every epoch for "
        "checkpoint selection (Fig. 7); since repeated validation against test frames may bias stopping epochs slightly, Section V reports "
        "both regimens separately.",
        "Wild generalization examines LIME [4] (10 frames) and DICM [7] across 21 readable photographs via blind BRISQUE [29] and CLIP-IQA "
        "(RN50) evaluators. Full-reference scoring logs PSNR, scikit-image RGB SSIM (supplemented by PIQ SSIM in significance scripts), "
        "AlexNet LPIPS [30], Euclidean CIELAB Δ<i>E<sub>76</sub></i> [31], MS-SSIM, FSIM, VIF, and GMSD. Optimization ran cleanly within "
        "6 GB VRAM (RTX 3050 GPU, PyTorch 2.11+cu128) mixing FP16 CUDA AMP forward passes with FP32 losses, AdamW [32] using weight "
        "decay 10<sup>-4</sup> and default momentum betas, norm clipping at 1.0, cosine decay toward 10<sup>-6</sup>, and random flip "
        "augmentations. As specified in Table III, Stage 1 iterates 100 epochs on 128×128 patches (batch 4), Stage 2 raises crops to "
        "192×192 across 15 epochs (batch 1 with 4-step accumulation) injecting VGG16 weight 0.05 and smoothness 0.50, and Stage 3 trims "
        "Gray-World weight to zero for 15 final epochs while boosting reconstruction weights (1.5 L1, 0.50 SSIM).",
        "<i>B. Quantitative Benchmark Comparison on LOL eval15</i>",
        "Table IV alongside Fig. 8(a)-(b) contrasts single-pass HybridMIRNet with twelve established enhancement baselines encompassing "
        "classical Retinex optimization, zero-reference splines, adversarial synthesis, unfolded solvers, multi-scale CNNs, and vision "
        "Transformers. Operating cleanly in one forward pass, HybridMIRNet reaches <b>22.0190 dB</b> for PSNR and <b>0.8400</b> for SSIM "
        "paired with perceptual LPIPS <b>0.1433</b> and color distance <b>11.68</b> Δ<i>E<sub>76</sub></i>—advancing past Zero-DCE by +7.16 dB, "
        "RetinexNet by +5.25 dB, EnlightenGAN by +4.54 dB, KinD by +4.37 dB, and URetinex-Net by +0.69 dB (+0.0050 structural margin). "
        "Enabling 4× flip TTA shifts PSNR to 22.0243 dB and structural SSIM to 0.8414 (LPIPS 0.1439) whenever fourfold runtime is acceptable.",
        "Pre-trained checkpoints published for standalone MIRNet (24.14 dB) and dedicated Transformer architectures such as Restormer/"
        "LLFormer (24.60 dB), SNR-Net (24.61 dB), and Retinexformer (25.16 dB) score higher PSNR after multi-GPU workstation training "
        "employing wider spatial crops and longer iteration budgets. Because published numbers bundle hardware budgets with architecture, "
        "Section V-C directly trains HybridMIRNet and baseline MIRNet from scratch under equal 6 GB budgets.",
        "Complementing pixel-wise fidelity, Fig. 8(c) benchmarks four richer perceptual indices across <i>eval15</i> relative to raw "
        "captures and fixed Config A weights (20 epochs). Full HybridMIRNet lifts MS-SSIM from 0.5014 raw and 0.8762 Config A up to "
        "<b>0.9411</b>, FSIM from 0.7078 and 0.9122 up to <b>0.9557</b>, and VIF from 0.2414 and 0.4176 to <b>0.5506</b>, while halving "
        "gradient distortion GMSD from 0.1025 down to <b>0.0502</b> (0.2249 raw). Matched one-sided Wilcoxon tests verify decisive "
        "statistical superiority over Config A across every metric: rank statistic <i>W</i>=119.0 (<i>p</i>=6.10×10<sup>-5</sup>) for "
        "MS-SSIM and FSIM, <i>W</i>=120.0 (<i>p</i>=3.05×10<sup>-5</sup>) for VIF, and zero negative ranks for lower GMSD.",
        "<i>C. Per-Scene Evaluation and Non-Parametric Significance on LOL eval15</i>",
        "Individual per-frame metrics across every capture in <i>eval15</i> populate Table V, Table VI, and Fig. 9. Structural fidelity "
        "crosses 0.90 SSIM on four benchmarks—led by capture <i>79</i> (0.9156), capture <i>111</i> (0.9154), capture <i>1</i> (0.9045), "
        "and capture <i>146</i> (0.9038)—peaking at 26.94 dB PSNR on scene <i>22</i> with color distance narrowing to 7.93 Δ<i>E<sub>76</sub></i> "
        "on scene <i>669</i>. Median frame accuracy reaches <b>0.8710</b> in SSIM (scene <i>55</i>) and <b>21.39 dB</b> in PSNR (scene "
        "<i>111</i>), outperforming arithmetic averages pulled downward by heavily noisy captures <i>179</i> (16.33 dB, Δ<i>E<sub>76</sub></i> "
        "equal to 19.06), <i>493</i> (17.83 dB, 0.6275 SSIM), and <i>780</i> (18.22 dB). Full-precision evaluation distinguishes frame "
        "<i>1</i> (25.482 dB) from frame <i>669</i> (25.483 dB), both rounding to 25.48 dB at two decimals. Relative to properly loaded "
        "Config A (19.0423 dB, 0.5678 SSIM), HybridMIRNet wins 12/15 images in PSNR (Wilcoxon <i>W</i>=100.0, <i>p</i>=1.08×10<sup>-2</sup>) "
        "and achieves zero rank inversions across all 15/15 frames in SSIM (<i>W</i>=120.0, exact one-sided <i>p</i>=3.05×10<sup>-5</sup>).",
        "Failure inspection isolates three noisy outlier captures—<i>179.png</i>, <i>493.png</i>, and <i>780.png</i>—where elevated analog "
        "ISO sensor readout in dark indoor interiors triggers heavy high-frequency luminance speckles inside reference images themselves or "
        "ambiguous local contrast. Frame <i>493.png</i> scores just 0.6275 SSIM alongside 17.68 Δ<i>E<sub>76</sub></i> because smoother "
        "denoising blurs ultra-faint floor grain appreciated by SSIM against clean references yet diverges slightly on shadow exposure. "
        "Conversely, scenes pairing crisp edges with smooth low-noise surfaces—specifically <i>79.png</i> (0.9156 SSIM, 0.9844 FSIM, 0.0202 "
        "GMSD) and <i>111.png</i> (0.9154 SSIM, 0.9777 FSIM)—illustrate peak synergistic recovery where Stage-2 denoising and Stage-3 raw "
        "contour retention operate in unison.",
    ],
    "V_Diagnostics_Ablations_Deployment": [
        "<i>A. Visual Fidelity, Zoomed Crops, and Histogram Alignment</i>",
        "Fig. 10 examines magnified single-pass patches extracted from LOL test frames <i>22</i>, <i>23</i>, plus <i>146</i> featuring "
        "repaired Config A weights (addressing the prefix mismatch detailed in Section V-C). Pure curve enhancement (Config A, column b) "
        "lifts exposure sharply—attaining 24.15 dB on <i>22.png</i>—yet enlarged regions expose dense color speckle on pale walls and textiles, "
        "limiting SSIM between 0.448 and 0.737. Inside joint HybridMIRNet (column c), intermediate signal <i>I<sub>illum</sub></i> applies "
        "conservative shadow lifting (5.51–7.32 dB) so Stage 1 feeds well-conditioned inputs without bursting chromatic grain prior to "
        "backbone filtering and fusion refinement (26.94, 21.72, and 26.57 dB).",
        "Dual-ROI insets on captures <i>111</i> and <i>79</i> (Fig. 11) examine perforated metal canisters and kitchen cabinet trim. "
        "Baseline MIRNet (Config B) and sequential fusion-free chaining (Config C) subtly blur punched apertures or cool door moldings, "
        "while full HybridMIRNet maintains sharp circular contours and natural coloration. Luminance error mapping on <i>23.png</i> "
        "(Fig. 12) verifies tighter BT.601 alignment near upper intensity modes (~200) and sharply reduced absolute residual maps. "
        "Similarly, Fig. 13 contrasts intensity histograms on cabinet scene <i>55</i> and poolside scene <i>748</i>: Config C shifts bright "
        "peaks toward 146 (vs. 204 ground truth) and 135 (vs. 98), whereas HybridMIRNet tracks ground-truth distributions closely (modes at "
        "188 and 114).",
        "<i>B. Mechanistic Diagnostics: Illumination Smoothness Versus AFF Gating</i>",
        "Fig. 14 stretches internal spatial tensors <i>L</i>(<i>x</i>) and AFF spatial weight <i>W<sub>s</sub></i>(MIRNet) using per-map "
        "min-max normalization to reveal structural variations hidden inside global [0, 1] plots. Across all fifteen <i>eval15</i> scenes, "
        "smoothness regularization holds <i>L</i>(<i>x</i>) practically constant around 0.5266 ± 0.0005 (spanning merely 0.5242–0.5290). "
        "Rather than painting an object-aware segmentation mask, <i>L</i>(<i>x</i>) operates as a smooth global shadow-lift pedestal "
        "paired with learned scalar <i>γ</i>=0.2771. Localized adaptivity instead concentrates inside spatial spline tensors "
        "<i>A<sub>k</sub></i>(<i>x</i>) alongside Stage-3 fusion weights, where <i>W<sub>s</sub></i>(MIRNet) swings smoothly from 0.270 "
        "up to 0.461 (mean 0.3540)—prioritizing backbone smoothing across uniform backdrops while routing strength back to direct edge "
        "streams <i>W<sub>s</sub></i>(Orig) ([0.263, 0.386]) and illumination encodings <i>W<sub>s</sub></i>(Illum) ([0.260, 0.404]) along "
        "crisp geometric contours.",
        "<i>C. Leakage-Free Ablations, Audit Fixes, and Stage-3 Control Isolation</i>",
        "To resolve two evaluation errors caught during repository auditing, Table VII benchmarks matched 15-epoch variants—trained purely "
        "on the 450-scene training partition with zero visibility into test frames—independently across <b>both</b> the held-out 35-image "
        "validation cohort (<i>val35</i>) and untouched <i>eval15</i> captures (Fig. 15(a)). Prior project tables inadvertently assigned "
        "the untouched <i>eval15</i> figures from these models onto <i>val35</i> headers; separating both splits here removes any reporting "
        "ambiguity.",
        "Across both test partitions, chaining curve conditioning before MIRNet while omitting AFF (Config C) degrades accuracy below "
        "standalone MIRNet (Config B): PSNR slips from 21.06 down to 19.03 dB on <i>val35</i> and 19.24 to 18.62 dB on <i>eval15</i> "
        "because curve pre-processing alters faint edges unless raw descriptors bypass the backbone directly. Restoring AFF in Config D "
        "(averaged across three random seeds: 42, 123, 456) recovers parity in pixel PSNR (20.99±0.40 vs. 21.06 dB on <i>val35</i>, "
        "two-sided Wilcoxon <i>p</i>=0.565; 19.23±0.16 vs. 19.24 dB on <i>eval15</i>) while delivering decisive perceptual gains: on "
        "<i>val35</i>, LPIPS drops significantly to <b>0.2247±0.0118</b> from 0.2698 (Wilcoxon <i>p</i>=7.28×10<sup>-10</sup> vs. B; "
        "<i>p</i>=2.91×10<sup>-11</sup> vs. C), and on unseen <i>eval15</i>, SSIM climbs to <b>0.7886±0.0038</b> with LPIPS dropping to "
        "<b>0.2438±0.0149</b> from 0.2833. Single-seed checkpoints represent Configs B and C at 15 epochs.",
        "Table VIII logs full 130-epoch stage gains on <i>eval15</i> alongside two codebase verification findings (Fig. 15(b)-(c)). "
        "First, earlier evaluation scripts instantiated <i>IlluminationCurveEstimator</i> directly using <i>strict=False</i> when "
        "reading Config A checkpoints saved by wrapper <i>IlluminationOnlyNet</i> (whose weights carry an <i>illumination.</i> prefix), "
        "leaving kernels uninitialized at 8.40 dB / 0.2820 SSIM. Routing loading cleanly via <i>build_ablation_model('A')</i> restores "
        "Config A's true peak-PSNR checkpoint (best ep. 1 under batch 2 with 2-step accumulation) of <b>19.0423 dB PSNR</b>, <b>0.5678 SSIM</b>, 0.3321 LPIPS, and 16.98 Δ<i>E<sub>76</sub></i> (whereas the final ep.-20 checkpoint settles at 18.84 dB / 0.6403 SSIM). "
        "Second, an isolated 15-epoch Stage-3 control (<i>ablation_stage3_wcolor0_only</i>) branching from Stage 2 on the 450-frame training split removes Gray-World "
        "weighting (<i>w<sub>color</sub></i>=0) while leaving Stage-2 structural coefficients intact (1.0 L1, 0.35 SSIM), reducing "
        "Δ<i>E<sub>76</sub></i> from Stage-2's 12.88 down to <b>12.14</b>, lowering LPIPS from <b>0.1572</b> to <b>0.1446</b>, and lifting SSIM to <b>0.8366</b> (21.3731 dB). Pairing "
        "color de-biasing with elevated L1/SSIM weights on the full training set raises final Stage 3 to <b>22.0190 dB</b> in PSNR with <b>0.8400</b> SSIM, 0.1433 LPIPS, and "
        "<b>11.68</b> color distance (+1.64 dB on <i>23.png</i> and +0.91 dB on <i>55.png</i> beyond Stage 2).",
        "<i>D. Unpaired Real-World Benchmarks (BRISQUE and CLIP-IQA)</i>",
        "Table IX and Fig. 16 gauge wild nocturnal performance on unreferenced captures spanning LIME and DICM benchmarks. Even though "
        "HybridMIRNet reduces paired LOL LPIPS by 74.4% (down from 0.5596 raw to 0.1433), distortion-sensitive BRISQUE rises relative "
        "to dark inputs across LIME (mean 27.48±11.69 over raw baseline 19.63±12.66) as well as DICM (mean 19.40±10.92 over 12.82±10.95), edging Config A "
        "only across DICM frames (25.19±22.89). Since BRISQUE statistics interpret crisp high-frequency recovery and residual "
        "night-sky speckle as deviations from daylight naturalness, we augment testing with semantic CLIP-IQA (RN50). On 21 DICM scenes, "
        "HybridMIRNet advances CLIP-IQA up to <b>0.5927±0.2213</b>—exceeding both dark captures (0.5811±0.2232) and Config A "
        "(0.4975±0.2230)—while LIME yields 0.6642±0.1983 (surpassing Config A at 0.6528 yet trailing raw 0.6956). Qualitative panels "
        "confirm balanced courtyard and building lighting without lamp clipping, leaving sky-grain cleanup open for future tuning.",
        "<i>E. Computational Complexity, VRAM Footprint, and 4K Interactive Deployment</i>",
        "Table X profiles isolated 600×400 execution costs on our RTX 3050 workstation. Backbone MIRNet dictates inference latency and allocation: "
        "standalone curve regressor Config A completes GPU passes inside 21.4 ms (339.4 ms CPU; 32.2 ms FP32 GPU), whereas HybridMIRNet takes 855.5 ms FP16 GPU "
        "forward runtime (1,199.3 ms FP32, 1.28 s full script loop including disk I/O, 17.91 s CPU). Clean isolated GPU peak memory at 600×400 allocates "
        "1,236.0 MB in FP32 and falls 22.5% down to <b>957.4 MB</b> using FP16 mixed precision—fitting easily inside entry-level 4 GB "
        "hardware.",
        "For interactive inspection, a companion Streamlit interface integrates three backends: automatic hardware dispatch, GPU deep "
        "inference across Configs A–D checkpoints, and a Retinex / CLAHE / fill-light CPU <i>ClassicalEnhancer</i>. Replacing "
        "tiled patch stitching, neural execution performs a single full-frame pass (optionally guarded by a max-dimension cap) wired "
        "into an interactive 4K crispness upscaler (<i>upscale_to_hd_crisp</i>, Fig. 17). That super-sampling chain cascades three sequential "
        "mechanisms using verified default settings: (a) noise-estimated luminance deconvolution via 2 Richardson-Lucy iterations on a compact "
        "optical PSF (<i>σ</i>=0.58) keeping pixel multiplicative gain safely within [0.84, 1.20]; (b) 2-iteration progressive 2× Iterative "
        "Back-Projection (IBP) upsampling matching area-downsampled luminance residuals through bicubic error projection; and (c) "
        "MAD-noise-gated multi-scale Difference-of-Gaussians clarity mixing weights (0.68, 0.32) bounded by a symmetric tanh cap (0.098), "
        "automatically retreating to safe bicubic UnsharpMask sharpening if system RAM tightens. Tracing Fig. 17(d), frames exceeding "
        "2048 px cut back-projection passes from two iterations to one (<i>step_iters</i>=1) to cap memory spikes, keeping gain-0.65 area error "
        "projections bounded within luminance clamps [0.80, 1.25] and clarity modulation inside [0.74, 1.38] without blocking UI execution.",
        "<i>F. Limitations and Future Research Scope</i>",
        "Four empirical constraints outline concrete follow-up avenues: (1) Extreme ISO noise inside captures like <i>179.png</i> and "
        "<i>493.png</i> bounds paired PSNR and depresses outdoor BRISQUE naturalness, motivating noise-variance conditioning; (2) retaining "
        "all 32.21M MIRNet backbone weights and 1,755.75 GMACs curbs live video throughput compared against ultra-lightweight Retinexformer "
        "backbones (1.61M weights); (3) executing full 130-epoch zero-leakage sweeps across Configs B, C, and D without per-epoch "
        "<i>eval15</i> feedback—paired with matched multi-seed ablation controls—is needed to bound long-horizon variance; and (4) benchmarking "
        "LOL-v2, NIQE, and subjective MOS ratings remains open.",
    ],
    "VI_Conclusion": [
        "We have presented <b>HybridMIRNet</b>, uniting dilated quadratic tone conditioning and BT.601 chromaticity anchoring with an "
        "unmodified MIRNet denoiser via spatio-channel gating and shallow residual decoding. Incurring just 0.336M added weights "
        "(+1.04% above baseline MIRNet) and +4.28% arithmetic MAC operations, single-pass inference raises LOL <i>eval15</i> accuracy to "
        "22.0190 dB PSNR with 0.8400 SSIM, lowering LPIPS almost fourfold from dark capture levels while outranking classical Retinex, "
        "curve, adversarial, and unfolding competitors across PSNR, multi-scale SSIM (0.9411), FSIM (0.9557), VIF (0.5506), and GMSD "
        "(0.0502).",
        "Controlled 15-epoch matched benchmarks executed cleanly without test-set leakage demonstrate that blindly cascading pre-enhancement "
        "before MIRNet weakens boundary reconstruction unless Stage-3 AFF preserves direct raw encodings—where adaptive weighting matches "
        "MIRNet PSNR while reducing perceptual error substantially (held-out validation <i>p</i>=7.28×10<sup>-10</sup>). Thorough codebase "
        "audits fixed checkpoint prefix bugs impacting prior Config A metrics, separated <i>val35</i> and <i>eval15</i> splits cleanly, "
        "isolated unbiased Stage-3 optimization minus Gray-World pull, and validated an interactive 4K Richardson-Lucy/IBP pipeline built "
        "for commodity GPUs.",
        "<b>ACKNOWLEDGMENT</b><br/>Workstations were provided by the CSE Department at IIIT Sonepat, Haryana. Consistent with IEEE "
        "authorship policy, automated typesetting utilities assisted draft editing and PDF layout formatting, while all training runs, "
        "code audits, diagnostic checks, and benchmark measurements remain exclusively authored and verified by the team.",
    ],
}

FIG_CAPTIONS: dict[str, str] = {
    "Fig01": (
        "Fig. 1. Architectural bottleneck motivation on LOL <i>22.png</i> (cropped zoom boxes). Standalone curve estimation (Config A) "
        "elevates global lighting cleanly yet magnifies shadow chromatic grain, whereas HybridMIRNet combines Stage-1 tonal lifting with "
        "Stage-2 denoising and Stage-3 raw edge retention."
    ),
    "Fig02": (
        "Fig. 2. HybridMIRNet multi-view architecture schematic: (a) Stage-1 dilated illumination and quadratic curve estimator embedding live "
        "response curves, illumination fields <i>L</i>, and the 3D surface residual objective; (b) Stage-2 unmodified three-scale MIRNet backbone "
        "coupled with perspective Stage-1 and raw feature pyramids; (c) Stage-3 <i>OrigFeatureEncoder</i> bypass; (d) 3D foreshortened 3×3 "
        "dilated depthwise kernel stencils (<i>d</i>∈{1,2,4,1}); and (e) stacked AFF spatial weights feeding Stage-4 refinement alongside a symbol legend."
    ),
    "Fig03": (
        "Fig. 3. Fine-grained operator and tensor-grid schematics matching PyTorch layer implementations: (a) Stage-3 Spatio-Channel AFF blending "
        "rotated 1×1/3×3 convolutions, simplex softmax gating, and channel-branch heads alongside Stage-1 quadratic curve bounds; (b) Stage-2 MIRNet "
        "Dual Attention Unit (5×5 Spatial and <i>r</i>=8 Channel branches shared twice per MSRB) with standalone SKFF note; and (c) dual-stream stacked AFF cards feeding Stage-4 refinement."
    ),
    "Fig04": (
        "Fig. 4. Internal anatomy of (a) Stage-1 dilated depthwise blocks (<i>d</i>∈{1,2,4,1}, SE <i>r</i>=4), eight-step quadratic curves, "
        "brightness-color gating, and BT.601 chromaticity lock emitting <i>I<sub>illum</sub></i> alongside <i>F<sub>illum</sub></i>; and (b) five-term "
        "<i>HybridEnhancementLoss</i> tracing frozen VGG16 {3, 8, 15} taps and three-phase curriculum weight scheduling."
    ),
    "Fig05": (
        "Fig. 5. Stage-2 MIRNet structural internals: (a) 3×RRG macro loop unfolding two-pass (<i>w</i>=2 shared DAU) three-scale MSRB "
        "feature exchanges at <i>H</i>, <i>H</i>/2, and <i>H</i>/4 with SKFF fusion; and (b) explicit 3×3 Pascal binomial kernel (1/16) powering "
        "dual-branch anti-aliased <i>DownSampleBlock</i> alongside bilinear <i>UpsampleBlock</i> residuals."
    ),
    "Fig06": (
        "Fig. 6. Mathematical curve dynamics and measured resource attribution: (a) eight-step recursive quadratic mapping curves, "
        "(b) bounded step Jacobian confined inside [0, 2] alongside midtone sensitivity, (c) Conv2d arithmetic breakdown at 600×400 "
        "totaling 1,834.30 GMACs alongside isolated FP32/FP16 VRAM, and (d) mean spatial/channel AFF gate distributions across <i>eval15</i>."
    ),
    "Fig07": (
        "Fig. 7. Full 130-epoch training progression across Stage-1 base training (epochs 1–100, 128×128), Stage-2 VGG16 perceptual tuning "
        "(epochs 101–115, 192×192), and Stage-3 unbiased structural refinement (epochs 116–130, zero Gray-World penalty): (a) validation "
        "PSNR trajectory, (b) SSIM convergence, and (c) decomposed loss evolution."
    ),
    "Fig08": (
        "Fig. 8. Benchmark comparisons across LOL <i>eval15</i>: (a) single-pass PSNR against twelve published baselines, (b) corresponding "
        "SSIM ranking, and (c) perceptual similarity evaluation (covering FSIM, VIF, MS-SSIM, plus lower-is-better GMSD) showing significant "
        "improvement over properly loaded Config A (<i>p</i>≤6.1×10<sup>-5</sup>)."
    ),
    "Fig09": (
        "Fig. 9. Scene-by-scene quantitative breakdown across all fifteen LOL <i>eval15</i> captures comparing Raw input, fixed Config A, "
        "and single-pass HybridMIRNet on PSNR (dB), RGB SSIM, and lower-is-better CIELAB color deviation ΔE<sub>76</sub>."
    ),
    "Fig10": (
        "Fig. 10. Magnified crop examples for three <i>eval15</i> benchmarks (<i>22</i>, <i>23</i>, and <i>146</i>) displaying repaired "
        "Config A loading (column b), intermediate Stage-1 output <i>I<sub>illum</sub></i> inside joint training (column c), final "
        "HybridMIRNet predictions (column d), and normal-light reference frames (column e)."
    ),
    "Fig11": (
        "Fig. 11. Dual-ROI structural inspection across LOL captures <i>111</i> and <i>79</i> examining fine steel perforations and white "
        "cabinet frames across Raw input, Config A, baseline MIRNet (Config B), fusion-free Config C, HybridMIRNet, and reference."
    ),
    "Fig12": (
        "Fig. 12. BT.601 luminance estimation and absolute pixel error heatmaps |<i>Y</i>(<i>Î</i>) - <i>Y<sub>GT</sub></i>| on LOL "
        "<i>23.png</i> contrasting Low-Light input, Config A, Config B, Config C, HybridMIRNet (Ours), and Normal-Light GT."
    ),
    "Fig13": (
        "Fig. 13. Luminance intensity distribution comparisons alongside zoomed regions on cabinet scene <i>55</i> and poolside scene "
        "<i>748</i> demonstrating that HybridMIRNet (188 and 114 modal peaks) tracks reference distributions closer than fusion-free Config C "
        "(146 and 135)."
    ),
    "Fig14": (
        "Fig. 14. Contrast-enhanced diagnostic heatmaps across three representative test captures (frames <i>22</i>, <i>23</i>, and "
        "<i>146</i>) exposing flat scalar illumination fields <i>L</i>(<i>x</i>) (0.5242–0.5290) versus content-adaptive Stage-3 "
        "MIRNet weights <i>W<sub>s</sub></i>(MIRNet) spanning [0.270, 0.461]."
    ),
    "Fig15": (
        "Fig. 15. Ablation analysis summarizing (a) zero-leakage 15-epoch trials evaluated separately on <i>val35</i> and unseen "
        "<i>eval15</i>, (b) 130-epoch stage progression isolating Gray-World removal (<i>w<sub>color</sub></i>=0 control), and (c) concentric "
        "SSIM (%) ring comparing eight methods on LOL <i>eval15</i>."
    ),
    "Fig16": (
        "Fig. 16. Generalization across unseen real-world captures lacking paired references (LIME <i>1.bmp</i>, LIME <i>10.bmp</i>, "
        "DICM <i>01.jpg</i>) showing natural nocturnal exposure recovery and smooth luminance heatmaps without lamp halo artifacts."
    ),
    "Fig17": (
        "Fig. 17. Interactive Streamlit deployment pipeline showing (a) raw dark capture (640×484) with ROI zoom, (b) single-pass "
        "HybridMIRNet restoration, (c) progressive 4× Richardson-Lucy/IBP crispness upsampling (2560×1936), and (d) detailed operational graph "
        "illustrating noise-gated RL optical deconvolution, progressive 2× IBP error feedback, and multi-octave tanh DoG sharpening."
    ),
}

TABLE_CAPTIONS: dict[str, str] = {
    "Tab01": "TABLE I: Stage-Wise Weights, Spatial Output Shapes, and Measured 600×400 GMACs",
    "Tab02": "TABLE II: Residual Refinement Architecture (Stage 4 Layer Specification)",
    "Tab03": "TABLE III: Progressive Three-Stage Training Curriculum Within 6 GB GPU Memory",
    "Tab04": "TABLE IV: Quantitative LOL <i>eval15</i> Comparison Against Published Enhancers",
    "Tab05": "TABLE V: Per-Scene LOL <i>eval15</i> PSNR and SSIM (Single-Pass Fixed Audit)",
    "Tab06": "TABLE VI: Per-Scene LOL <i>eval15</i> Color Error ΔE<sub>76</sub> and Summary Statistics",
    "Tab07": "TABLE VII: Leakage-Free 15-Epoch Ablations on Held-Out <i>val35</i> and <i>eval15</i>",
    "Tab08": "TABLE VIII: 130-Epoch Stage Progression and Stage-3 Control Isolation (LOL <i>eval15</i>)",
    "Tab09": "TABLE IX: Unpaired Blind Assessment on LIME (<i>n</i>=10) and DICM (<i>n</i>=21)",
    "Tab10": "TABLE X: Inference Speed and Peak GPU Memory Profile at 600×400 (RTX 3050)",
}

ALGORITHM_1_TITLE = "Algorithm 1: HybridMIRNet Single-Pass Forward Inference &amp; Three-Stage Curriculum"

ALGORITHM_1_LINES: list[str] = [
    "<b>Inputs:</b> Normalized nocturnal tensor <i>I</i> spanning unit range over spatial size <i>H</i>×<i>W</i>; reference frame <i>Y</i> during optimization.",
    "<b>Phase A — Single-Pass Inference Graph:</b>",
    "1. Pass input <i>I</i> through four dilated SE-gated residual blocks (strides 1, 2, 4, 1 dilation) emitting scalar surface <i>L</i> ≥ 10<sup>-4</sup> and eight coefficient tensors {<i>A<sub>k</sub></i>}.",
    "2. Iterate eight quadratic tone passes per Eq. (3), blend via ratio-locked Rec.601 chromaticity mapping, and emit <i>I<sub>illum</sub></i> plus feature bank <i>F<sub>illum</sub></i>.",
    "3. Pad <i>I<sub>illum</sub></i> reflectively to integer multiple of 4; execute intact 3-RRG MIRNet denoiser; unpad -> base estimate <i>I<sub>mir</sub></i> and tensor <i>F<sub>mir</sub></i>.",
    "4. Encode direct input textures <i>F<sub>orig</sub></i> from unperturbed capture <i>I</i>; arbitrate all three streams using spatial/channel simplex weights -> <i>F<sub>fused</sub></i>.",
    "5. Project <i>F<sub>fused</sub></i> into residual RGB correction Δ<i>I<sub>refine</sub></i>; sum onto backbone prediction <i>I<sub>mir</sub></i> and saturate onto [0, 1] per Eq. (12).",
    "<b>Phase B — Three-Stage Training Curriculum (6 GB VRAM):</b>",
    "6. <b>Epochs 1–100 (Base):</b> Train on 128×128 patches (minibatch 4, cosine LR 2×10<sup>-4</sup>→10<sup>-6</sup>) balancing L1, SSIM, color, and smoothness penalties.",
    "7. <b>Epochs 101–115 (Perceptual):</b> Expand patches to 192×192 (4-step accumulation, LR 5×10<sup>-5</sup>) adding VGG16 term (0.05) and raised smoothness (0.50).",
    "8. <b>Epochs 116–130 (Unbiased):</b> Disable Gray-World pull (<i>w<sub>color</sub></i>=0) while strengthening L1/SSIM weights (1.5, 0.50) at LR 3×10<sup>-5</sup>.",
    "<b>Output:</b> Enhanced RGB frame <i>Î</i>; interactive deployment optionally executes 2-step Richardson-Lucy plus progressive 2× IBP clarity.",
]
