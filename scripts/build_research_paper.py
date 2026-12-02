"""
SecureVision Final Research Paper Generator
Produces: SecureVision_Final_Research_Paper.pdf and .docx
Single-column, A4, Times New Roman, 10-page limit.
"""
import os, sys, math

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "paper_figures")
OUT_DIR = ROOT

# ─── PDF via ReportLab ───
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, mm
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib.colors import black, HexColor
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, KeepTogether
)
from reportlab.lib import colors

W, H = A4  # 595.27 x 841.89 points
MARGIN = 0.78 * inch

doc = SimpleDocTemplate(
    os.path.join(OUT_DIR, "SecureVision_Final_Research_Paper.pdf"),
    pagesize=A4,
    leftMargin=MARGIN, rightMargin=MARGIN,
    topMargin=0.70 * inch, bottomMargin=0.70 * inch,
)

styles = getSampleStyleSheet()

# ── Custom Styles ──
s_title = ParagraphStyle("PaperTitle", fontName="Times-Bold", fontSize=16,
                         leading=19, alignment=TA_CENTER, spaceAfter=4,
                         textColor=black)
s_subtitle = ParagraphStyle("SubTitle", fontName="Times-Roman", fontSize=10,
                            leading=13, alignment=TA_CENTER, spaceAfter=2,
                            textColor=black)
s_author = ParagraphStyle("Author", fontName="Times-Roman", fontSize=10,
                          leading=13, alignment=TA_CENTER, spaceAfter=1,
                          textColor=black)
s_heading = ParagraphStyle("Heading1", fontName="Times-Bold", fontSize=12,
                           leading=14, alignment=TA_LEFT, spaceBefore=10,
                           spaceAfter=4, textColor=black)
s_heading2 = ParagraphStyle("Heading2", fontName="Times-Bold", fontSize=11,
                            leading=13, alignment=TA_LEFT, spaceBefore=6,
                            spaceAfter=3, textColor=black)
s_body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=10.5,
                        leading=12.5, alignment=TA_LEFT, spaceAfter=4,
                        textColor=black)
s_body_sm = ParagraphStyle("BodySm", fontName="Times-Roman", fontSize=9.5,
                           leading=11.5, alignment=TA_LEFT, spaceAfter=3,
                           textColor=black)
s_abstract = ParagraphStyle("Abstract", fontName="Times-Italic", fontSize=10,
                            leading=12, alignment=TA_LEFT, spaceAfter=4,
                            textColor=black)
s_caption = ParagraphStyle("Caption", fontName="Times-Italic", fontSize=9,
                           leading=11, alignment=TA_CENTER, spaceAfter=4,
                           textColor=black)
s_eq = ParagraphStyle("Equation", fontName="Times-Roman", fontSize=10,
                      leading=13, alignment=TA_CENTER, spaceAfter=4,
                      spaceBefore=3, textColor=black)
s_ref = ParagraphStyle("Reference", fontName="Times-Roman", fontSize=9,
                       leading=11, alignment=TA_LEFT, spaceAfter=2,
                       leftIndent=18, firstLineIndent=-18, textColor=black)
s_kw = ParagraphStyle("Keywords", fontName="Times-Bold", fontSize=9.5,
                      leading=12, alignment=TA_LEFT, spaceAfter=6,
                      textColor=black)

# ── Utility ──
def P(text, style=s_body):
    return Paragraph(text, style)

def H1(text):
    return Paragraph(text, s_heading)

def H2(text):
    return Paragraph(text, s_heading2)

def Sp(h=4):
    return Spacer(1, h)

def make_table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 10),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E8E8E8")),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t

# ── Page number ──
def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.drawCentredString(W / 2, 0.4 * inch, str(doc.page))
    canvas.restoreState()

# ── Build Story ──
story = []

# ═══ TITLE ═══
story.append(P("SecureVision: Low-Light Image Enhancement Using Illumination Estimation and Multi-Scale Deep Feature Restoration", s_title))
story.append(Sp(4))
story.append(P("Vyom Dubey, Vijendra, Gautam", s_author))
story.append(P("Department of Computer Science and Engineering", s_subtitle))
story.append(P("Indian Institute of Information Technology Sonepat (IIIT Sonepat)", s_subtitle))
story.append(P("dubeyvyom26@gmail.com", s_subtitle))
story.append(Sp(6))

# ═══ ABSTRACT ═══
story.append(P("<b>Abstract</b>", s_heading2))
story.append(P(
    "Images captured under low-light conditions suffer from severe underexposure, amplified sensor noise, and color distortion. "
    "Global brightening methods such as histogram equalization and gamma correction tend to amplify noise and clip highlights. "
    "In this work, we present HybridMIRNet, a four-stage deep learning framework that combines deep illumination curve estimation "
    "with multi-scale feature restoration. The first stage uses a lightweight module (74,317 parameters) to estimate pixel-wise "
    "illumination maps and iteratively apply eight quadratic enhancement curves, adjusting dynamic range without saturating highlights. "
    "The illumination-corrected image is then processed by an unmodified MIRNet backbone (32.21M parameters), which performs "
    "multi-scale denoising via dual attention units and selective kernel feature fusion across three spatial resolutions. "
    "An adaptive feature fusion module with spatio-channel simplex gating merges the original input features, MIRNet restoration "
    "features, and illumination features. A residual refinement block produces the final enhanced image. "
    "The complete model (32.55M parameters) is trained on the LOL dataset using a composite loss combining L1, SSIM, color "
    "consistency, and illumination smoothness terms. Training Config A (illumination-only, 20 epochs) achieves 19.04 dB PSNR "
    "and 0.640 SSIM on the validation set. Config D (full proposed model, 17 epochs) achieves 19.94 dB PSNR and 0.802 SSIM, "
    "with training still in progress toward the target 50 epochs. These are partial-training results; full convergence is expected "
    "to improve these metrics further.",
    s_abstract))
story.append(Sp(2))
story.append(P("<b>Keywords:</b> Low-light image enhancement, MIRNet, deep curve estimation, adaptive feature fusion, "
               "dual attention, illumination estimation, LOL dataset", s_kw))
story.append(Sp(4))

# ═══ 1. INTRODUCTION ═══
story.append(H1("1. Introduction"))
story.append(P(
    "Photographs captured in poor lighting exhibit three major defects: severe underexposure reducing the signal-to-noise ratio, "
    "high sensor noise concentrated in chrominance channels, and non-linear color distortions from camera white balance errors. "
    "These degradations limit the usability of images for surveillance, medical imaging, autonomous driving, and consumer photography."
))
story.append(P(
    "Traditional approaches address these problems independently. Histogram equalization stretches intensity distributions "
    "but amplifies background noise. Global gamma correction applies a uniform non-linear transformation that clips existing "
    "highlights. Retinex-based methods decompose images into illumination and reflectance components, but often introduce "
    "halo artifacts near high-contrast boundaries."
))
story.append(P(
    "Deep learning methods have advanced low-light enhancement considerably. Zero-DCE [2] introduced lightweight curve estimation "
    "without paired supervision, but lacks multi-scale filtering to remove sensor noise. MIRNet [1] achieves strong restoration "
    "performance using multi-scale residual blocks with dual attention, but converges slowly when applied directly to severely "
    "underexposed inputs because it must simultaneously lift exposure and denoise."
))
story.append(P(
    "To address these complementary limitations, we propose HybridMIRNet, a four-stage architecture that separates illumination "
    "pre-conditioning from structural restoration. A lightweight illumination curve estimator first adjusts the dynamic range "
    "pixel-by-pixel. The pre-brightened image is then passed to MIRNet for multi-scale denoising. An adaptive fusion module "
    "blends features from the raw input, the illumination branch, and MIRNet. Finally, a residual refinement block produces "
    "the enhanced output. We evaluate this architecture on the benchmark LOL dataset [4]."
))

# ═══ 2. RELATED WORK ═══
story.append(H1("2. Related Work and Research Gap"))
story.append(H2("2.1 Physics-Based Methods"))
story.append(P(
    "Classic Retinex theory models an image as the element-wise product of reflectance and illumination. LIME [6] estimates "
    "illumination by computing the per-pixel maximum across color channels and applying structural priors. RetinexNet [4] "
    "learned this decomposition end-to-end using paired CNNs. However, in severely degraded low-light conditions, decomposing "
    "reflectance from noise is ill-conditioned and tends to amplify sensor artifacts."
))
story.append(H2("2.2 Learning-Based Enhancement"))
story.append(P(
    "Zero-DCE [2] formulated enhancement as high-order curve estimation using non-reference loss functions. With only 79K "
    "parameters, it runs efficiently but lacks multi-scale convolutional filtering to remove noise. Zero-DCE++ [3] is a "
    "lightweight variant with 10.6K parameters. EnlightenGAN [5] applied unsupervised adversarial training with global-local "
    "discriminators, but can produce hallucinated structural artifacts in dark regions."
))
story.append(H2("2.3 Deep Multi-Scale Restoration"))
story.append(P(
    "MIRNet [1] maintains parallel feature streams at three spatial resolutions and exchanges information using Dual Attention "
    "Units and Selective Kernel Feature Fusion. It achieves 24.14 dB PSNR on the LOL dataset with 31.79M parameters. However, "
    "its convergence is slow when it must simultaneously handle severe exposure lifting and denoising."
))
story.append(H2("2.4 Research Gap"))
story.append(P(
    "Existing methods either handle illumination correction or noise removal, but not both effectively within a single architecture. "
    "Lightweight curve estimators correct exposure efficiently but leave noise untouched. Heavy restoration networks remove noise "
    "well but struggle with extreme underexposure. Our work combines both approaches with an adaptive fusion mechanism that lets "
    "the network dynamically balance illumination correction, denoising, and detail preservation at each pixel."
))

# ═══ 3. PROPOSED METHODOLOGY ═══
story.append(H1("3. Proposed SecureVision Methodology"))
story.append(P(
    "The proposed HybridMIRNet processes an input image I through four sequential stages. The complete data flow, verified "
    "against the implementation, is described below."
))

story.append(H2("3.1 Stage 1: Deep Illumination Curve Estimator"))
story.append(P(
    "The input image I (clamped to [0, 1]) passes through a stem convolution (3→32 channels) followed by four depthwise-separable "
    "residual blocks with dilation factors d ∈ {1, 2, 4, 1}. Each block uses Squeeze-and-Excitation channel attention. "
    "The four outputs are concatenated (128 channels) and reduced back to 32 channels via a 1×1 convolution, producing shared "
    "features F_shared."
))
story.append(P(
    "From F_shared, three heads predict: (1) an illumination map L ∈ (10⁻⁴, 1] via sigmoid, (2) K=8 sets of pixel-wise curve "
    "parameters A_k ∈ [-1, 1] via tanh, conditioned on [F_shared, I, L], and (3) brightness correction parameters β, δ_lift, "
    "and a color preservation weight w_cp."
))
story.append(P(
    "The iterative enhancement curve applies K=8 quadratic updates: X_k = X_{k-1} + A_k ⊙ X_{k-1} ⊙ (1 - X_{k-1}), starting "
    "from X_0 = I. The term (1 - X_{k-1}) approaches zero as pixel values near 1.0, preventing highlight saturation. "
    "After curve application, brightness correction scales the result by an illumination-aware gain factor, and a chromaticity "
    "preservation step blends the corrected image with a luminance-matched projection of the original input. "
    "This stage contains 74,317 parameters."
))

story.append(H2("3.2 Stage 2: MIRNet Backbone"))
story.append(P(
    "The illumination-enhanced image I_illum is reflect-padded to multiples of 4 and passed through the unmodified MIRNet "
    "architecture. MIRNet uses an initial 3×3 convolution (3→64 channels), followed by 3 Residual Recurrent Groups (RRG), "
    "each containing 2 Multi-Scale Residual Blocks (MSRB). Each MSRB maintains three parallel spatial streams at resolutions "
    "H×W×64, H/2×W/2×128, and H/4×W/4×256. Features are processed by Dual Attention Units (DAU) combining spatial attention "
    "and channel attention (squeeze-and-excitation), then exchanged across scales via Selective Kernel Feature Fusion (SKFF). "
    "Downsampling uses anti-aliased binomial filters. A final 3×3 convolution (64→3) with a global input residual skip produces "
    "the restored image I_mir. This backbone has 32,212,944 parameters."
))

story.append(H2("3.3 Stage 3: Adaptive Feature Fusion"))
story.append(P(
    "The fusion module integrates three feature streams of shape (B, 64, H, W): (1) F_orig, extracted from the raw input via "
    "a lightweight encoder (Conv3×3-PReLU-ResBlock), preserving high-frequency edges; (2) F_mir, the pre-final-conv MIRNet "
    "features; and (3) F_illum, projected illumination features from Stage 1."
))
story.append(P(
    "A spatial gating network produces 3-way simplex weights W_s ∈ [0, 1]^(B×3×H×W) via softmax, where weights sum to 1 at each "
    "pixel. A channel attention mechanism produces branch-wise channel weights W_c via squeeze (global average pooling), three "
    "parallel 1×1 convolution heads, and softmax. The fused feature is computed as: "
    "F_base = Σ W_s,b ⊙ (3·W_c,b ⊙ F_b), where the factor 3 preserves the expected magnitude at initialization. "
    "A residual refinement block produces F_fused = F_base + Refine(F_base). This module has 185,795 parameters."
))

story.append(H2("3.4 Stage 4: Residual Refinement"))
story.append(P(
    "F_fused passes through a two-layer residual convolutional block (Conv3×3-PReLU-Conv3×3-PReLU + residual) followed "
    "by a 3×3 to-RGB convolution, producing an RGB residual ΔI. The final output is: "
    "Î = clamp(I_mir + ΔI, 0, 1). This block has 75,715 parameters."
))

# ═══ 4. MATHEMATICAL FORMULATION ═══
story.append(H1("4. Mathematical Formulation"))
story.append(H2("4.1 Iterative Curve Transformation"))
story.append(P(
    "<b>Eq. (1):</b>  X_k = X_{k-1} + A_k ⊙ X_{k-1} ⊙ (1 − X_{k-1}),  X_0 = I,  k = 1, ..., 8", s_eq
))
story.append(P(
    "where A_k ∈ [-1, 1] are pixel-wise, channel-wise curve parameters predicted by the curve head."
))

story.append(H2("4.2 Illumination Map Estimation"))
story.append(P(
    "<b>Eq. (2):</b>  L = clamp(σ(Conv_illum(F_shared)), 10⁻⁴, 1)", s_eq
))

story.append(H2("4.3 Brightness Correction"))
story.append(P(
    "<b>Eq. (3):</b>  B_corr = clamp(1 + γ·(1 − L)·tanh(bc₀), 0.5, 2.0)", s_eq
))
story.append(P(
    "<b>Eq. (4):</b>  X_bright = clamp(X_8 ⊙ B_corr + δ_lift, 0, 1)", s_eq
))

story.append(H2("4.4 Chromaticity Preservation"))
story.append(P(
    "<b>Eq. (5):</b>  I_cp = I ⊙ (Y(X_bright) + ε) / (Y(I) + ε),  I_enh = (1 − w_cp)·X_bright + w_cp·I_cp", s_eq
))
story.append(P("where Y(·) = 0.299R + 0.587G + 0.114B is the BT.601 luminance."))

story.append(H2("4.5 Adaptive Fusion"))
story.append(P(
    "<b>Eq. (6):</b>  F_base = Σ_{b=0}^{2} W_{s,b} ⊙ (3·W_{c,b} ⊙ F_b)", s_eq
))

story.append(H2("4.6 Composite Training Loss"))
story.append(P(
    "<b>Eq. (7):</b>  L_total = 1.0·L₁ + 0.25·(1 − SSIM) + 0.10·L_color + 0.05·L_smooth", s_eq
))
story.append(P(
    "L₁ is the mean absolute error. SSIM uses an 11×11 Gaussian window. L_color combines Gray-World channel balance with "
    "per-pixel angular chromaticity alignment. L_smooth applies structure-aware total variation to the illumination map, "
    "edge-weighted by exp(−10·|∇I|), plus L2 smoothness on the curve maps."
))

# ═══ 5. IMPLEMENTATION AND EXPERIMENTAL SETUP ═══
story.append(H1("5. Implementation and Experimental Setup"))

setup_data = [
    ["Parameter", "Value"],
    ["Framework", "PyTorch 2.12.1"],
    ["Python Version", "3.13.9"],
    ["Training GPU", "NVIDIA T4 (Google Colab) + local RTX 3050 6GB"],
    ["Dataset", "LOL (Wei et al., BMVC 2018)"],
    ["Training Split", "485 paired images (our485), 600×400"],
    ["Validation Split", "15 paired images (eval15), 600×400"],
    ["Patch Size", "128×128 (random crop + H/V flips)"],
    ["Batch Size", "4"],
    ["Optimizer", "AdamW (β₁=0.9, β₂=0.999, wd=10⁻⁴)"],
    ["Learning Rate", "2×10⁻⁴ → 10⁻⁶ (CosineAnnealingLR)"],
    ["Planned Epochs", "50"],
    ["Gradient Clipping", "Max norm = 1.0"],
    ["Mixed Precision", "CUDA AMP (FP16) on GPU"],
    ["Random Seed", "42"],
    ["Loss Weights", "L1=1.0, SSIM=0.25, Color=0.10, Smooth=0.05"],
]

cw = [2.0*inch, 4.0*inch]
story.append(P("<b>Table 1: Experimental Setup</b>", s_caption))
story.append(make_table(setup_data, cw))
story.append(Sp(4))

story.append(P(
    "The LOL dataset contains 485 training pairs and 15 evaluation pairs of real-world low-light and normal-light images "
    "at 600×400 resolution. During training, synchronized random 128×128 patches are cropped from both low-light and "
    "ground-truth images, with random horizontal and vertical flips. Validation uses full-resolution images. "
    "Checkpoints are saved at the end of each epoch; the best model is selected by validation PSNR."
))

# ═══ 6. RESULTS ═══
story.append(H1("6. Results and Ablation Study"))
story.append(H2("6.1 Model Configurations"))

config_data = [
    ["Config", "Architecture", "Parameters", "Training Status"],
    ["A", "Illumination Curve Only", "74,317", "20 epochs completed"],
    ["B", "MIRNet Only (Baseline)", "32,212,944", "Not trained (untrained verification only)"],
    ["C", "Sequential (Illum → MIRNet)", "32,287,261", "Not trained (untrained verification only)"],
    ["D", "Proposed HybridMIRNet", "32,548,771", "17 of 50 epochs completed"],
]
cw2 = [0.6*inch, 2.0*inch, 1.2*inch, 2.2*inch]
story.append(P("<b>Table 2: Model Configurations and Training Status</b>", s_caption))
story.append(make_table(config_data, cw2))
story.append(Sp(4))

story.append(P(
    "Four ablation configurations were implemented to evaluate each component's contribution. Config A isolates the illumination "
    "curve estimator. Config B wraps the original MIRNet. Config C feeds the illumination-enhanced image sequentially to MIRNet "
    "without adaptive fusion. Config D is the full proposed model. Training was completed for Configs A (20 epochs) and D "
    "(17 of 50 planned epochs). Configs B and C were verified for correct execution but not trained on the full LOL dataset "
    "due to compute constraints."
))

story.append(H2("6.2 Quantitative Results"))
story.append(P(
    "Table 3 reports the best validation metrics from completed training runs. Config A and D values are measured on the "
    "15-image LOL eval split. Config D training was interrupted at epoch 17; its metrics represent partial convergence "
    "and are expected to improve with additional training."
))

results_data = [
    ["Model", "PSNR (dB) ↑", "SSIM ↑", "Status"],
    ["Config A (Illum Only)", "19.04", "0.640", "20 epochs (converged)"],
    ["Config D (Proposed)", "19.94", "0.802", "17/50 epochs (partial)"],
]
cw3 = [1.8*inch, 1.2*inch, 0.9*inch, 2.0*inch]
story.append(P("<b>Table 3: Validation Results on LOL eval15</b>", s_caption))
story.append(make_table(results_data, cw3))
story.append(Sp(4))

story.append(P(
    "Even at partial convergence (17 epochs), Config D achieves 0.90 dB higher PSNR and 0.162 higher SSIM than the fully "
    "trained Config A. This improvement is attributed to the MIRNet backbone's multi-scale denoising combined with adaptive fusion."
))

# Training curves figure
fig_path = os.path.join(FIG_DIR, "fig2_training_curves.png")
if os.path.exists(fig_path):
    story.append(Sp(4))
    story.append(RLImage(fig_path, width=5.8*inch, height=1.74*inch))
    story.append(P(
        "<b>Figure 2:</b> Training and validation loss, PSNR, and SSIM curves for Config A (20 epochs) "
        "and Config D (17 epochs). Config D shows continued improvement at epoch 17, indicating training "
        "has not yet converged.", s_caption
    ))

story.append(H2("6.3 Comparison with Published Methods"))

comp_data = [
    ["Method", "Reference", "Params (M)", "PSNR (dB)", "SSIM"],
    ["Zero-DCE", "CVPR 2020 [2]", "0.079", "14.86", "0.559"],
    ["Zero-DCE++", "TPAMI 2021 [3]", "0.011", "14.86", "0.550"],
    ["RetinexNet", "BMVC 2018 [4]", "0.84", "16.77", "0.560"],
    ["EnlightenGAN", "TIP 2021 [5]", "8.64", "17.48", "0.651"],
    ["MIRNet (Paper)", "ECCV 2020 [1]", "31.79", "24.14", "0.830"],
    ["Config D (Ours, 17ep)", "This work", "32.55", "19.94*", "0.802*"],
]
cw4 = [1.5*inch, 1.1*inch, 0.8*inch, 0.9*inch, 0.7*inch]
story.append(P("<b>Table 4: Comparison with Published LOL eval15 Results</b>", s_caption))
story.append(make_table(comp_data, cw4))
story.append(P("<i>* Config D results are from 17/50 epochs. Published MIRNet was trained for over 400 epochs.</i>", s_caption))
story.append(Sp(4))

story.append(P(
    "The published MIRNet result (24.14 dB) was obtained after extensive training with resources exceeding those available "
    "for this project. Our Config D at 17 epochs surpasses Zero-DCE, RetinexNet, and EnlightenGAN in SSIM, while PSNR "
    "continues to improve and has not plateaued. Direct comparison with the fully converged MIRNet requires completing "
    "the full 50-epoch training run."
))

story.append(H2("6.4 Ablation Study"))

# Ablation figure
fig_abl_path = os.path.join(FIG_DIR, "fig3_ablation.png")
if os.path.exists(fig_abl_path):
    story.append(Sp(2))
    story.append(RLImage(fig_abl_path, width=5.6*inch, height=1.68*inch))
    story.append(P(
        "<b>Figure 3:</b> Ablation results. Trained metrics shown for Configs A and D. "
        "Configs B and C are marked N/T (not trained). Right panel shows parameter counts on log scale.",
        s_caption
    ))
    story.append(Sp(2))

abl_data = [
    ["Config", "Components", "Params", "Val PSNR", "Val SSIM", "CPU Latency"],
    ["A", "Illumination Only", "74K", "19.04 dB", "0.640", "62 ms"],
    ["B", "MIRNet Only", "32.21M", "—", "—", "4,041 ms"],
    ["C", "Sequential", "32.29M", "—", "—", "4,008 ms"],
    ["D", "Proposed Hybrid", "32.55M", "19.94 dB*", "0.802*", "4,311 ms"],
]
cw5 = [0.5*inch, 1.2*inch, 0.7*inch, 0.9*inch, 0.8*inch, 0.9*inch]
story.append(P("<b>Table 5: Ablation Study (* = partial training, 17/50 epochs)</b>", s_caption))
story.append(make_table(abl_data, cw5))
story.append(Sp(4))

story.append(P(
    "The illumination-only Config A provides fast inference (62 ms on CPU for 184×276 images) but limited denoising. "
    "Adding MIRNet (Config D) dramatically improves SSIM from 0.640 to 0.802, confirming that multi-scale restoration "
    "is essential for structural fidelity. The CPU inference latency of approximately 4.3 seconds for 184×276 images "
    "is dominated by MIRNet's 32.21M parameters; on GPU, inference is interactive. "
    "Configs B and C remain untrained; their ablation contribution can only be fully assessed after separate training runs."
))

# Architecture figure
fig_arch_path = os.path.join(FIG_DIR, "fig1_architecture.png")
if os.path.exists(fig_arch_path):
    story.append(Sp(4))
    story.append(RLImage(fig_arch_path, width=5.6*inch, height=1.79*inch))
    story.append(P(
        "<b>Figure 1:</b> HybridMIRNet architecture overview. The input passes through the illumination curve estimator, "
        "MIRNet backbone, adaptive feature fusion (receiving skip connections from both Stage 1 and the original input), "
        "and residual refinement.", s_caption
    ))

# ═══ 7. DISCUSSION AND LIMITATIONS ═══
story.append(H1("7. Discussion and Limitations"))
story.append(H2("7.1 Observations"))
story.append(P(
    "The illumination curve estimator effectively lifts underexposed regions. The chromaticity preservation mechanism "
    "reduces color shifts that occur with simple multiplicative brightening. After illumination correction, MIRNet "
    "operates on a more favorable input distribution, which appears to accelerate convergence compared to applying "
    "MIRNet directly to dark images. The adaptive fusion module's spatial weights show meaningful variation across "
    "image regions, suggesting the network learns to emphasize different feature sources depending on local content."
))

story.append(H2("7.2 Limitations"))
story.append(P(
    "<b>Incomplete training:</b> Config D was trained for only 17 of 50 planned epochs due to compute constraints. "
    "The validation metrics were still improving at epoch 17, so the reported results underestimate the architecture's "
    "potential. Configs B and C were not trained, preventing a complete ablation analysis."
))
story.append(P(
    "<b>Model size:</b> The HybridMIRNet (32.55M parameters) has only 1% more parameters than the base MIRNet (32.21M). "
    "However, the absolute model size makes CPU inference slow (~4.3s for 184×276 images). Real-time deployment requires "
    "GPU acceleration."
))
story.append(P(
    "<b>Dataset scope:</b> Evaluation is limited to the LOL dataset (15 validation images). Cross-dataset generalization "
    "to other benchmarks (DICM, LIME, MEF) has not been tested with trained models."
))
story.append(P(
    "<b>Missing metrics:</b> LPIPS and NIQE were not computed because the required packages (lpips, pyiqa) are not installed "
    "in the local training environment. These metrics would provide additional perceptual quality assessment."
))
story.append(P(
    "<b>MIRNet weight sharing:</b> The original model.py uses Python list multiplication [DAU(...)]*width in the MSRB "
    "constructor, which shares the same DAU instance across the width dimension. This is preserved intentionally to match "
    "the reference implementation."
))

# ═══ 8. CONCLUSION ═══
story.append(H1("8. Conclusion and Future Work"))
story.append(P(
    "We presented HybridMIRNet, a four-stage deep learning framework for low-light image enhancement that separates "
    "illumination correction from multi-scale restoration. The illumination curve estimator (74K parameters) efficiently "
    "adjusts dynamic range using iterative quadratic curves with built-in highlight protection. The MIRNet backbone provides "
    "multi-scale denoising. Adaptive feature fusion with spatial and channel gating dynamically combines three complementary "
    "feature representations. At 17 epochs of training on the LOL dataset, the proposed architecture achieves 19.94 dB PSNR "
    "and 0.802 SSIM, outperforming the illumination-only baseline and showing clear improvement trends."
))
story.append(P(
    "Future work includes: (1) completing the full 50-epoch training for all four configurations, (2) evaluating on additional "
    "benchmarks, (3) computing LPIPS and NIQE perceptual metrics, (4) exploring model compression techniques to reduce "
    "inference latency, and (5) investigating the model's performance on video sequences."
))

# ═══ REFERENCES ═══
story.append(H1("References"))
refs = [
    '[1] S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang, and L. Shao, "Learning Enriched Features for Real Image Restoration and Enhancement," in <i>Proc. European Conf. Computer Vision (ECCV)</i>, pp. 492–511, 2020.',
    '[2] C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong, "Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement," in <i>IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)</i>, pp. 1780–1789, 2020.',
    '[3] C. Li, C. Guo, and C. C. Loy, "Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation," <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 44, no. 8, pp. 4225–4238, 2022.',
    '[4] C. Wei, W. Wang, W. Yang, and J. Liu, "Deep Retinex Decomposition for Low-Light Enhancement," in <i>British Machine Vision Conf. (BMVC)</i>, 2018.',
    '[5] Y. Jiang, X. Gong, D. Liu, Y. Cheng, C. Fang, X. Shen, J. Yang, P. Zhou, and Z. Wang, "EnlightenGAN: Deep Light Enhancement Without Paired Supervision," <i>IEEE Trans. Image Process.</i>, vol. 30, pp. 2340–2349, 2021.',
    '[6] X. Guo, Y. Li, and H. Ling, "LIME: Low-Light Image Enhancement via Illumination Map Estimation," <i>IEEE Trans. Image Process.</i>, vol. 26, no. 2, pp. 982–993, 2017.',
    '[7] S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, and M.-H. Yang, "Multi-Stage Progressive Image Restoration," in <i>IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)</i>, pp. 14821–14831, 2021.',
    '[8] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," <i>IEEE Trans. Image Process.</i>, vol. 13, no. 4, pp. 600–612, 2004.',
]
for r in refs:
    story.append(P(r, s_ref))

# ── Build PDF ──
print("Building PDF...")
doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
print(f"  ✓ PDF saved: {doc.filename}")

# ─── DOCX via python-docx ───
print("Building DOCX...")
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT

docx_path = os.path.join(OUT_DIR, "SecureVision_Final_Research_Paper.docx")
d = Document()

# Page setup
for section in d.sections:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)

def add_para(text, bold=False, font_size=10.5, alignment=WD_ALIGN_PARAGRAPH.LEFT, space_after=Pt(4), italic=False, font_name="Times New Roman"):
    p = d.add_paragraph()
    p.alignment = alignment
    p.paragraph_format.space_after = space_after
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.12
    run = p.add_run(text)
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    return p

# Title
add_para("SecureVision: Low-Light Image Enhancement Using Illumination Estimation and Multi-Scale Deep Feature Restoration",
         bold=True, font_size=16, alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(6))
add_para("Vyom Dubey, Vijendra, Gautam", font_size=10, alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(2))
add_para("Department of Computer Science and Engineering", font_size=10, alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(2))
add_para("Indian Institute of Information Technology Sonepat (IIIT Sonepat)", font_size=10, alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(2))
add_para("dubeyvyom26@gmail.com", font_size=10, alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(8))

# Abstract
add_para("Abstract", bold=True, font_size=11, space_after=Pt(3))
add_para(
    "Images captured under low-light conditions suffer from severe underexposure, amplified sensor noise, and color distortion. "
    "Global brightening methods such as histogram equalization and gamma correction tend to amplify noise and clip highlights. "
    "In this work, we present HybridMIRNet, a four-stage deep learning framework that combines deep illumination curve estimation "
    "with multi-scale feature restoration. The first stage uses a lightweight module (74,317 parameters) to estimate pixel-wise "
    "illumination maps and iteratively apply eight quadratic enhancement curves, adjusting dynamic range without saturating highlights. "
    "The illumination-corrected image is then processed by an unmodified MIRNet backbone (32.21M parameters), which performs "
    "multi-scale denoising via dual attention units and selective kernel feature fusion across three spatial resolutions. "
    "An adaptive feature fusion module with spatio-channel simplex gating merges the original input features, MIRNet restoration "
    "features, and illumination features. A residual refinement block produces the final enhanced image. "
    "The complete model (32.55M parameters) is trained on the LOL dataset using a composite loss combining L1, SSIM, color "
    "consistency, and illumination smoothness terms. Training Config A (illumination-only, 20 epochs) achieves 19.04 dB PSNR "
    "and 0.640 SSIM on the validation set. Config D (full proposed model, 17 epochs) achieves 19.94 dB PSNR and 0.802 SSIM, "
    "with training still in progress toward the target 50 epochs.",
    italic=True, font_size=10, space_after=Pt(4)
)
add_para("Keywords: Low-light image enhancement, MIRNet, deep curve estimation, adaptive feature fusion, dual attention, illumination estimation, LOL dataset",
         bold=True, font_size=9.5, space_after=Pt(8))

# Sections
sections_text = [
    ("1. Introduction",
     "Photographs captured in poor lighting exhibit three major defects: severe underexposure reducing the signal-to-noise ratio, "
     "high sensor noise concentrated in chrominance channels, and non-linear color distortions from camera white balance errors. "
     "These degradations limit the usability of images for surveillance, medical imaging, autonomous driving, and consumer photography.\n\n"
     "Traditional approaches address these problems independently. Histogram equalization stretches intensity distributions "
     "but amplifies background noise. Global gamma correction applies a uniform non-linear transformation that clips existing "
     "highlights. Retinex-based methods decompose images into illumination and reflectance components, but often introduce "
     "halo artifacts near high-contrast boundaries.\n\n"
     "Deep learning methods have advanced low-light enhancement considerably. Zero-DCE [2] introduced lightweight curve estimation "
     "without paired supervision, but lacks multi-scale filtering to remove sensor noise. MIRNet [1] achieves strong restoration "
     "performance using multi-scale residual blocks with dual attention, but converges slowly when applied directly to severely "
     "underexposed inputs. To address these complementary limitations, we propose HybridMIRNet, a four-stage architecture that "
     "separates illumination pre-conditioning from structural restoration."),
    ("2. Related Work and Research Gap",
     "Classic Retinex theory models an image as the element-wise product of reflectance and illumination. LIME [6] estimates "
     "illumination by computing the per-pixel maximum across color channels. RetinexNet [4] learned this decomposition end-to-end.\n\n"
     "Zero-DCE [2] formulated enhancement as high-order curve estimation using non-reference loss functions. With only 79K "
     "parameters, it runs efficiently but lacks multi-scale denoising. EnlightenGAN [5] applied adversarial training but can "
     "produce hallucinated artifacts.\n\n"
     "MIRNet [1] maintains parallel feature streams at three spatial resolutions with Dual Attention Units and SKFF. It achieves "
     "24.14 dB PSNR on LOL with 31.79M parameters, but converges slowly on severely dark inputs.\n\n"
     "Existing methods either handle illumination correction or noise removal, but not both effectively. Our work combines both "
     "approaches with adaptive fusion."),
    ("3. Proposed SecureVision Methodology",
     "The proposed HybridMIRNet processes input through four stages.\n\n"
     "Stage 1 (Illumination Curve Estimator, 74K params): Input passes through a stem convolution (3→32) and four dilated "
     "depthwise-separable residual blocks with SE attention. Shared features produce: (1) illumination map L via sigmoid, "
     "(2) K=8 curve parameters A_k via tanh, (3) brightness correction parameters. Curves apply X_k = X_{k-1} + A_k·X_{k-1}·(1−X_{k-1}). "
     "Chromaticity is preserved via BT.601 luminance-matched projection.\n\n"
     "Stage 2 (MIRNet, 32.21M params): The enhanced image is processed by the unmodified MIRNet with 3 RRGs, each with 2 MSRBs "
     "operating at H×W×64, H/2×W/2×128, H/4×W/4×256 resolutions, using DAU and SKFF.\n\n"
     "Stage 3 (Adaptive Feature Fusion, 186K params): Three feature streams are fused using spatial softmax weights and channel "
     "attention. F_base = Σ W_s,b·(3·W_c,b·F_b), followed by residual refinement.\n\n"
     "Stage 4 (Refinement, 76K params): A residual block maps fused features to RGB residual ΔI. Output: clamp(I_mir + ΔI, 0, 1)."),
    ("4. Mathematical Formulation",
     "Eq. (1): X_k = X_{k-1} + A_k ⊙ X_{k-1} ⊙ (1 − X_{k-1}), X_0 = I, k = 1,...,8\n\n"
     "Eq. (2): L = clamp(σ(Conv_illum(F_shared)), 10⁻⁴, 1)\n\n"
     "Eq. (3): B_corr = clamp(1 + γ·(1 − L)·tanh(bc₀), 0.5, 2.0)\n\n"
     "Eq. (4): I_enh = (1 − w_cp)·X_bright + w_cp·I·(Y(X_bright)+ε)/(Y(I)+ε)\n\n"
     "Eq. (5): F_base = Σ W_s,b ⊙ (3·W_c,b ⊙ F_b)\n\n"
     "Eq. (6): L_total = 1.0·L₁ + 0.25·(1−SSIM) + 0.10·L_color + 0.05·L_smooth"),
    ("5. Implementation and Experimental Setup",
     "Dataset: LOL (485 training, 15 validation pairs at 600×400). Optimizer: AdamW (lr=2×10⁻⁴, wd=10⁻⁴). "
     "Scheduler: CosineAnnealingLR to 10⁻⁶. Patch size: 128×128. Batch size: 4. AMP FP16 on GPU. Seed: 42."),
    ("6. Results and Ablation Study",
     "Config A (Illum Only, 20 epochs): Val PSNR=19.04 dB, SSIM=0.640. "
     "Config D (Proposed, 17/50 epochs): Val PSNR=19.94 dB, SSIM=0.802. "
     "Configs B and C were verified for execution but not trained. Published MIRNet achieves 24.14 dB after extensive training."),
    ("7. Discussion and Limitations",
     "Config D training is incomplete (17/50 epochs). Configs B and C are untrained. CPU inference is slow (~4.3s for 184×276). "
     "LPIPS and NIQE not computed. Evaluation limited to LOL dataset."),
    ("8. Conclusion and Future Work",
     "HybridMIRNet separates illumination correction from multi-scale restoration with adaptive fusion. At partial convergence, "
     "it achieves 19.94 dB PSNR and 0.802 SSIM. Future work: complete training, additional benchmarks, model compression."),
]

for title, content in sections_text:
    add_para(title, bold=True, font_size=12, space_after=Pt(4))
    for para in content.split("\n\n"):
        add_para(para.strip(), font_size=10.5, space_after=Pt(4))

# References
add_para("References", bold=True, font_size=12, space_after=Pt(4))
ref_texts = [
    '[1] S. W. Zamir et al., "Learning Enriched Features for Real Image Restoration and Enhancement," ECCV 2020.',
    '[2] C. Guo et al., "Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement," CVPR 2020.',
    '[3] C. Li, C. Guo, and C. C. Loy, "Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation," IEEE TPAMI, 2022.',
    '[4] C. Wei et al., "Deep Retinex Decomposition for Low-Light Enhancement," BMVC 2018.',
    '[5] Y. Jiang et al., "EnlightenGAN: Deep Light Enhancement Without Paired Supervision," IEEE TIP, 2021.',
    '[6] X. Guo, Y. Li, and H. Ling, "LIME: Low-Light Image Enhancement via Illumination Map Estimation," IEEE TIP, 2017.',
    '[7] S. W. Zamir et al., "Multi-Stage Progressive Image Restoration," CVPR 2021.',
    '[8] Z. Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity," IEEE TIP, 2004.',
]
for r in ref_texts:
    add_para(r, font_size=9, space_after=Pt(2))

d.save(docx_path)
print(f"  ✓ DOCX saved: {docx_path}")
print("\n=== DONE ===")

