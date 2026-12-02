"""Build the revised, scientifically consistent IEEE Transactions-style PDF.
Output: HybridMIRNet_IEEE_Paper.pdf
"""
import csv
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from PIL import Image as PILImage
from reportlab.lib.colors import HexColor, black
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image as RLImage,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PDF = os.path.join(ROOT, "HybridMIRNet_IEEE_Paper.pdf")

PAGE_W, PAGE_H = A4
MARGIN_X = 0.52 * inch
MARGIN_Y = 0.56 * inch
GUTTER = 0.20 * inch
HEADER_H = 1.45 * inch

CONTENT_W = PAGE_W - 2 * MARGIN_X
COL_W = (CONTENT_W - GUTTER) / 2.0
FULL_H = PAGE_H - 2 * MARGIN_Y

s_banner = ParagraphStyle(
    "Banner", fontName="Times-Roman", fontSize=7.5, leading=9,
    alignment=TA_LEFT, textColor=HexColor("#444444"), spaceAfter=3,
)
s_title = ParagraphStyle(
    "Title", fontName="Times-Bold", fontSize=16.0, leading=19.0,
    alignment=TA_CENTER, textColor=black, spaceAfter=5,
)
s_authors = ParagraphStyle(
    "Authors", fontName="Times-Roman", fontSize=10, leading=12.5,
    alignment=TA_CENTER, textColor=black, spaceAfter=2,
)
s_affil = ParagraphStyle(
    "Affil", fontName="Times-Italic", fontSize=8.5, leading=10.5,
    alignment=TA_CENTER, textColor=HexColor("#333333"), spaceAfter=3,
)
s_h1 = ParagraphStyle(
    "H1", fontName="Times-Bold", fontSize=10.2, leading=12.0,
    alignment=TA_CENTER, spaceBefore=6, spaceAfter=3, textColor=black,
)
s_h2 = ParagraphStyle(
    "H2", fontName="Times-Italic", fontSize=9.6, leading=11.4,
    alignment=TA_LEFT, spaceBefore=5, spaceAfter=2.0, textColor=black,
)
s_body = ParagraphStyle(
    "Body", fontName="Times-Roman", fontSize=9.3, leading=11.0,
    alignment=TA_JUSTIFY, spaceAfter=2.8, textColor=black,
)
s_abs = ParagraphStyle(
    "Abstract", fontName="Times-Roman", fontSize=8.9, leading=10.9,
    alignment=TA_JUSTIFY, spaceAfter=4.0, textColor=black,
)
s_eq = ParagraphStyle(
    "Eq", fontName="Times-Italic", fontSize=8.7, leading=11.2,
    alignment=TA_CENTER, spaceBefore=2.0, spaceAfter=2.5, textColor=black,
)
s_cap = ParagraphStyle(
    "Caption", fontName="Times-Roman", fontSize=8.1, leading=9.9,
    alignment=TA_JUSTIFY, spaceBefore=2.5, spaceAfter=6.0, textColor=HexColor("#222222"),
)
s_tbl_cap = ParagraphStyle(
    "TblCap", fontName="Times-Roman", fontSize=8.1, leading=9.9,
    alignment=TA_CENTER, spaceBefore=5.0, spaceAfter=3.0, textColor=black,
)
s_ref = ParagraphStyle(
    "Ref", fontName="Times-Roman", fontSize=7.7, leading=9.1,
    alignment=TA_JUSTIFY, leftIndent=15, firstLineIndent=-15,
    spaceAfter=1.6, textColor=black,
)


def fig_image(rel_path: str, width: float = COL_W, max_h: float | None = None) -> RLImage:
    path = os.path.join(ROOT, rel_path)
    with PILImage.open(path) as im:
        iw, ih = im.size
    height = width * (ih / iw)
    if max_h is not None and height > max_h:
        height = max_h
        width = height * (iw / ih)
    return RLImage(path, width=width, height=height)


def fig_block(rel_path: str, caption: str, width: float = COL_W, max_h: float | None = None) -> KeepTogether:
    return KeepTogether([
        fig_image(rel_path, width=width, max_h=max_h),
        Paragraph(caption, s_cap),
    ])


def ieee_table(data: list[list[str]], col_widths: list[float], bold_last_row: bool = False, font_size: float = 7.3) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 1.6),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, black),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.2),
    ]
    if bold_last_row:
        style.append(("FONTNAME", (0, -1), (-1, -1), "Times-Bold"))
        style.append(("BACKGROUND", (0, -1), (-1, -1), HexColor("#F2F5FA")))
    t.setStyle(TableStyle(style))
    return t


def draw_chrome(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 7.5)
    canvas.setFillColor(HexColor("#555555"))
    if doc.page > 1:
        canvas.drawString(MARGIN_X, PAGE_H - 0.35 * inch, "IEEE PREPRINT — HYBRIDMIRNET FOR LOW-LIGHT IMAGE ENHANCEMENT")
        canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 0.35 * inch, f"{doc.page}")
    else:
        canvas.drawCentredString(PAGE_W / 2, 0.33 * inch, "1")
    canvas.restoreState()


def load_eval15_rows() -> list[list[str]]:
    csv_path = os.path.join(ROOT, "experiments/eval_results/config_D_per_image.csv")
    rows = [["Scene", "PSNR (dB) ↑", "SSIM ↑", "GPU Time (s)"]]
    ps, ss, ts = [], [], []
    with open(csv_path, "r", newline="") as f:
        for r in csv.DictReader(f):
            p = float(r["psnr"])
            s = float(r["ssim"])
            t = float(r["time_s"])
            ps.append(p)
            ss.append(s)
            ts.append(t)
            rows.append([r["image"], f"{p:.2f}", f"{s:.4f}", f"{t:.2f}"])
    mp, ms, mt = sum(ps) / len(ps), sum(ss) / len(ss), sum(ts) / len(ts)
    rows.append(["Mean (Single-Pass)", f"{mp:.4f}", f"{ms:.4f}", f"{mt:.2f}"])
    return rows


def build_pdf():
    doc = BaseDocTemplate(
        OUT_PDF,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_Y,
        bottomMargin=MARGIN_Y,
    )

    f1_top = Frame(MARGIN_X, PAGE_H - MARGIN_Y - HEADER_H, CONTENT_W, HEADER_H, id="p1_h", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=4)
    col_h_p1 = PAGE_H - 2 * MARGIN_Y - HEADER_H - 4
    f1_l = Frame(MARGIN_X, MARGIN_Y, COL_W, col_h_p1, id="p1_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f1_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, col_h_p1, id="p1_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    f2_l = Frame(MARGIN_X, MARGIN_Y, COL_W, FULL_H, id="p2_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f2_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, FULL_H, id="p2_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    TOP_BAND = 3.15 * inch
    BOT_BAND = FULL_H - TOP_BAND - 8
    f_band_top = Frame(MARGIN_X, PAGE_H - MARGIN_Y - TOP_BAND, CONTENT_W, TOP_BAND, id="band_top", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f_band_l = Frame(MARGIN_X, MARGIN_Y, COL_W, BOT_BAND, id="band_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f_band_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, BOT_BAND, id="band_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    TOP_BAND_TBL = 3.35 * inch
    BOT_BAND_TBL = FULL_H - TOP_BAND_TBL - 8
    f_tbl_top = Frame(MARGIN_X, PAGE_H - MARGIN_Y - TOP_BAND_TBL, CONTENT_W, TOP_BAND_TBL, id="tbl_top", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f_tbl_l = Frame(MARGIN_X, MARGIN_Y, COL_W, BOT_BAND_TBL, id="tbl_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f_tbl_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, BOT_BAND_TBL, id="tbl_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    f_full = Frame(MARGIN_X, MARGIN_Y, CONTENT_W, FULL_H, id="full_p", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=[f1_top, f1_l, f1_r], onPage=draw_chrome),
        PageTemplate(id="TwoCol", frames=[f2_l, f2_r], onPage=draw_chrome),
        PageTemplate(id="TopFigTwoCol", frames=[f_band_top, f_band_l, f_band_r], onPage=draw_chrome),
        PageTemplate(id="TopTblTwoCol", frames=[f_tbl_top, f_tbl_l, f_tbl_r], onPage=draw_chrome),
        PageTemplate(id="FullPage", frames=[f_full], onPage=draw_chrome),
    ])

    story = []

    # ── PAGE 1: Header + Abstract + Introduction ──
    story.append(Paragraph("PREPRINT SUBMITTED TO IEEE (ACCESS / CONFERENCE TRACK)", s_banner))
    story.append(Paragraph(
        "HybridMIRNet: Progressive Illumination Curve Conditioning and Spatio-Channel Feature Fusion for Low-Light Image Enhancement",
        s_title,
    ))
    story.append(Paragraph("Vyom Dubey, Vijendra [Surname], and Gautam [Surname]", s_authors))
    story.append(Paragraph(
        "Department of Computer Science and Engineering, Indian Institute of Information Technology (IIIT) Sonepat, India<br/>"
        "E-mail: dubeyvyom26@gmail.com | Code: https://github.com/vyomdubey/HybridMIRNet",
        s_affil,
    ))
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    story.append(Paragraph(
        "<b><i>Abstract</i>—Low-light photographs suffer from photon starvation, chrominance noise, and nonlinear tone "
        "compression. Single-stage networks forced to stretch dynamic range and denoise simultaneously often amplify "
        "background grain or clip highlights. We present <i>HybridMIRNet</i>, coupling a lightweight iterative curve "
        "estimator (74,317 parameters) with a MIRNet backbone (32.21M parameters) via Spatio-Channel Adaptive Feature "
        "Fusion (185,795 parameters) and a residual refinement head (75,715 parameters). Our contributions are BT.601 "
        "chromaticity-aligned exposure conditioning, three-stream simplex feature gating, and a three-stage progressive "
        "schedule runnable on a 6 GB GPU. On LOL <i>eval15</i>, single-pass HybridMIRNet achieves 22.0190 dB PSNR, "
        "0.8400 SSIM, and 0.1433 LPIPS, outperforming earlier baselines (Zero-DCE 14.86 dB, RetinexNet 16.77 dB, "
        "EnlightenGAN 17.48 dB). On a controlled 15-epoch 35-image held-out split, HybridMIRNet (3 seeds, mean±std) "
        "achieves comparable PSNR (19.23±0.13 vs. 19.24 dB) with gains in SSIM (0.7886±0.0031 vs. 0.7795) and LPIPS "
        "(0.2438±0.0121 vs. 0.2833) over MIRNet trained alone under the same budget.</b>",
        s_abs,
    ))
    story.append(Paragraph(
        "<b><i>Index Terms</i>—Low-light image enhancement, illumination curve estimation, multi-scale restoration, "
        "adaptive feature fusion, MIRNet, Retinex theory.</b>",
        s_abs,
    ))

    story.append(Paragraph("I. INTRODUCTION", s_h1))
    story.append(Paragraph(
        "Images captured in dimly lit environments suffer from severe photon starvation at the CMOS sensor, forcing high "
        "ISO gain that amplifies read-out and chrominance noise nonlinearly across color channels. Longer exposures "
        "introduce motion blur, while standard post-processing pipelines struggle to recover clean structure without "
        "distorting color balance.",
        s_body,
    ))
    story.append(Paragraph(
        "Classical enhancement methods address exposure through deterministic mappings or physical priors. Histogram "
        "equalization (HE) [1] and contrast-limited adaptive histogram equalization (CLAHE) [2] stretch intensity "
        "distributions but turn flat dark regions into visible grain. Global gamma scaling lifts shadows uniformly at the "
        "cost of saturating bright lamps and windows. Retinex-based decomposition [3], [4] factors an image into "
        "reflectance and smooth illumination, yet estimating both components directly from noisy raw pixels frequently "
        "introduces halos along high-contrast edges.",
        s_body,
    ))
    story.append(Paragraph(
        "Deep learning has shifted low-light image enhancement (LLIE) toward data-driven restoration, revealing two "
        "complementary limitations in existing designs:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>1) Exposure Stretching vs. Denoising Capacity:</i> Lightweight curve estimators such as Zero-DCE [5] lift "
        "dark pixels with ~79K parameters, but without multi-scale spatial filtering they amplify sensor noise alongside "
        "signal. Conversely, deep multi-scale backbones such as MIRNet [6] must jointly learn extreme dynamic-range "
        "stretching and fine denoising when applied directly to near-black inputs.",
        s_body,
    ))
    story.append(Paragraph(
        "<i>2) Patch-Scale Bias and Late-Stage Color Cast:</i> Training large networks on small random crops (e.g., "
        "128×128) restricts the receptive field for global illumination estimation, causing uneven brightness on "
        "full-resolution (600×400) frames. Moreover, while a Gray-World channel-mean penalty prevents green or magenta "
        "casts early in training, we hypothesize that keeping it active during late convergence can pull non-neutral "
        "scenes toward gray.",
        s_body,
    ))
    story.append(Paragraph(
        "To address these issues, <b>HybridMIRNet</b> decouples illumination conditioning from multi-scale denoising "
        "(Fig. 1). A 74K-parameter curve module pre-conditions dynamic range before the 32.21M-parameter MIRNet "
        "backbone, and a spatio-channel Adaptive Feature Fusion (AFF) block blends raw edge cues with illuminated and "
        "denoised features. A three-stage progressive schedule then transitions from 128×128 base training to 192×192 "
        "VGG16 perceptual tuning and Gray-World-free final refinement.",
        s_body,
    ))
    story.append(fig_block(
        "overleaf/figures/fig1_motivation.jpg",
        "Fig. 1. Failure modes of single-paradigm LLIE methods on LOL 22.png (top) and parameter-vs.-SSIM trade-off "
        "across curve, Retinex, GAN, Transformer, and hybrid paradigms (bottom).",
        width=COL_W,
        max_h=1.70 * inch,
    ))
    story.append(Paragraph("This work makes three concrete contributions:", s_body))
    story.append(Paragraph(
        "<b>1) Modular Hybrid Conditioning (+1.04% Backbone Overhead):</b> Adopting the iterative quadratic curve "
        "formulation of Zero-DCE [5] and an unmodified MIRNet backbone [6], we integrate BT.601 chromaticity projection, "
        "a 185,795-parameter AFF module, and a 75,715-parameter refinement head (+335,827 parameters, or +1.04% over "
        "MIRNet's 32.21M). We also derive the per-step curve Jacobian (∈ [0, 2]) and edge-attenuated smoothness "
        "gradients, noting both bounded single-step behavior and potential clipping under gain scaling.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>2) Three-Stage Progressive Training on a 6 GB GPU:</b> We schedule optimization from 128×128 base training "
        "to 192×192 VGG16 perceptual tuning and final loss re-weighting without Gray-World bias.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>3) Controlled Validation and Benchmarking:</b> On a strict 35-image held-out validation split under an "
        "identical 15-epoch budget, HybridMIRNet (+1.04% parameters) achieves comparable PSNR to MIRNet alone while "
        "improving SSIM and LPIPS. We report single-pass and 4× TTA separately, alongside no-reference BRISQUE results.",
        s_body,
    ))

    # ── II. RELATED WORK ──
    story.append(Paragraph("II. RELATED WORK", s_h1))
    story.append(Paragraph("<i>A. Physics-Based and Histogram Methods</i>", s_h2))
    story.append(Paragraph(
        "Early LLIE relied on intensity remapping and Retinex theory. Dynamic HE [1] and CLAHE [2] expand local contrast "
        "via cumulative histograms, whereas layered difference representations [7] model 2D pixel-pair statistics, though "
        "all three amplify dark sensor noise. Land's Retinex model [3] expresses an image as <i>I = R · L</i>, separating "
        "reflectance <i>R</i> from smooth illumination <i>L</i>. Multi-Scale Retinex [8] and LIME [4] estimate <i>L</i> "
        "from channel maxima with structure-aware priors, while naturalness- and prior-based regularizers [9], [10] curb "
        "over-enhancement. Despite physical interpretability, hand-crafted solvers struggle when noise overwhelms dark gradients.",
        s_body,
    ))
    story.append(Paragraph("<i>B. Deep Retinex, Curve Estimation, and Unpaired Methods</i>", s_h2))
    story.append(Paragraph(
        "Neural networks replaced manual priors with learned mappings. LLNet [11] used stacked sparse denoising "
        "autoencoders on synthetically darkened patches. Wei et al. [12] introduced RetinexNet and the paired LOL dataset "
        "to learn reflectance and illumination jointly. KinD [13] added dedicated reflectance restoration and illumination "
        "adjustment branches, and URetinex-Net [14] unrolled ADMM optimization into deep unfolding stages.",
        s_body,
    ))
    story.append(Paragraph(
        "To avoid paired supervision, Zero-DCE [5] framed enhancement as pixel-wise iterative quadratic curve estimation "
        "trained with non-reference spatial, exposure, and color losses; Zero-DCE++ [15] replaced standard convolutions "
        "with depthwise-separable layers for mobile inference. EnlightenGAN [16] employed unpaired adversarial training "
        "with global-local discriminators, and SCI [17] used cascaded weight-sharing illumination blocks. While fast, "
        "pure curve and unpaired GAN methods lack multi-scale convolutional denoising.",
        s_body,
    ))
    story.append(Paragraph("<i>C. Multi-Scale Restoration and Hybrid Fusion</i>", s_h2))
    story.append(Paragraph(
        "Multi-scale backbones—including MIRNet [6], [18], Uformer [19], and Restormer [20]—exchange features across "
        "spatial resolutions to preserve fine detail while capturing global context. MIRNet combines Dual Attention Units "
        "(DAU) and Selective Kernel Feature Fusion (SKFF) across three scales, yielding strong denoising fidelity. Recent "
        "Transformer designs such as SNR-Net [21], LLFormer [22], and Retinexformer [23], as well as MacNet [24], "
        "decouple illumination estimation from detail refinement. Adopting Zero-DCE's curve formulation [5] and Retinex "
        "<i>I = R · L</i> [3], HybridMIRNet keeps MIRNet unmodified and arbitrates between raw, pre-brightened, and "
        "denoised streams via lightweight spatio-channel gating.",
        s_body,
    ))

    # ── III. METHODOLOGY (continuous flow, no forced PageBreak) ──
    story.append(Paragraph("III. PROPOSED METHODOLOGY", s_h1))
    story.append(fig_block(
        "paper_figures/fig1_architecture.png",
        "Fig. 2. Complete HybridMIRNet architecture: Stage 1 Deep Illumination Curve Estimator, Stage 2 unmodified "
        "MIRNet backbone (3 RRGs, 2 MSRBs, DAU, SKFF), Stage 3 Spatio-Channel Adaptive Feature Fusion (AFF), and "
        "Stage 4 Residual Refinement head.",
        width=COL_W,
        max_h=1.32 * inch,
    ))

    story.append(Paragraph("<i>A. Problem Formulation and Parameter Breakdown</i>", s_h2))
    story.append(Paragraph(
        "Given a low-light RGB image <i>I ∈ [0,1]<sup>B×3×H×W</sup></i>, HybridMIRNet outputs the enhanced image "
        "<i>Î ∈ [0,1]<sup>B×3×H×W</sup></i> across four differentiable stages (Fig. 2). As summarized in Table I, our "
        "PyTorch MIRNet instantiation accounts for 32,212,944 parameters (32.21M vs. 31.79M cited in [6] due to minor "
        "bias and anti-aliased downsampling differences), while our three auxiliary modules add 335,827 parameters "
        "(+1.04% relative to MIRNet) for a total of 32,548,771 parameters.",
        s_body,
    ))
    story.append(Paragraph("TABLE I: ARCHITECTURAL MODULE AND PARAMETER BREAKDOWN.", s_tbl_cap))
    t1_arch = [
        ["Stage / Module", "Parameters", "Share of Total"],
        ["Stage 1: Illumination Curve Estimator", "74,317", "0.23%"],
        ["Stage 2: MIRNet Backbone (3 RRGs)", "32,212,944", "98.97%"],
        ["Stage 3: Adaptive Feature Fusion (AFF)", "185,795", "0.57%"],
        ["Stage 4: Residual Refinement Head", "75,715", "0.23%"],
        ["Total HybridMIRNet", "32,548,771", "100.00%"],
    ]
    story.append(ieee_table(t1_arch, [1.85 * inch, 0.75 * inch, 0.70 * inch], bold_last_row=True))
    story.append(Spacer(1, 3))

    story.append(Paragraph("<i>B. Stage 1: Illumination Curve Estimator and Gradient Analysis</i>", s_h2))
    story.append(Paragraph(
        "A 3×3 stem convolution projects <i>I</i> to <i>C=32</i> channels, followed by four dilated depthwise-separable "
        "residual blocks (<i>d ∈ {1, 2, 4, 1}</i>), PReLU activations [25], and Squeeze-and-Excitation (SE) attention [26]:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>h = PReLU(PW<sub>1</sub>(DW<sub>3×3, d</sub>(z))), &nbsp;&nbsp; z<sub>out</sub> = z + SE(PW<sub>2</sub>(h)) &nbsp;&nbsp; (1)</i>",
        s_eq,
    ))
    story.append(Paragraph(
        "Aggregating all four block outputs via a 1×1 convolution yields shared features <i>F<sub>shared</sub></i>. An "
        "illumination head predicts <i>L ∈ (10<sup>-4</sup>, 1]<sup>B×1×H×W</sup></i>, and a curve head maps "
        "<i>[F<sub>shared</sub>, I, L]</i> to <i>K=8</i> curve coefficient maps <i>A<sub>k</sub> ∈ [-1, 1]</i>:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>L = clamp(σ(Conv<sub>illum</sub>(F<sub>shared</sub>)), 10<sup>-4</sup>, 1), &nbsp;&nbsp; "
        "A<sub>k</sub> = tanh(Conv<sub>curve</sub>([F<sub>shared</sub>, I, L])<sub>k</sub>) &nbsp;&nbsp; (2)</i>",
        s_eq,
    ))
    story.append(Paragraph(
        "Following Zero-DCE [5], the quadratic curves are applied recursively starting from <i>X<sub>0</sub> = I</i>:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>X<sub>k</sub> = X<sub>k-1</sub> + A<sub>k</sub> · X<sub>k-1</sub> · (1 - X<sub>k-1</sub>), &nbsp;&nbsp; k = 1, …, 8 &nbsp;&nbsp; (3)</i>",
        s_eq,
    ))
    story.append(Paragraph(
        "<b>Differentiation and Gradient Analysis:</b> Differentiating Eq. (3) with respect to <i>X<sub>k-1</sub></i> and "
        "<i>A<sub>k</sub></i> gives:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>∂X<sub>k</sub> / ∂X<sub>k-1</sub> = 1 + A<sub>k</sub>(1 - 2X<sub>k-1</sub>), &nbsp;&nbsp; "
        "∂X<sub>k</sub> / ∂A<sub>k</sub> = X<sub>k-1</sub>(1 - X<sub>k-1</sub>) &nbsp;&nbsp; (4)</i>",
        s_eq,
    ))
    story.append(Paragraph(
        "Because <i>A<sub>k</sub> ∈ [-1, 1]</i> and <i>X<sub>k-1</sub> ∈ [0, 1]</i>, the per-step Jacobian "
        "<i>∂X<sub>k</sub>/∂X<sub>k-1</sub></i> lies in <i>[0, 2]</i>, preventing negative intensity inversions in a "
        "single step. Over <i>K=8</i> cascaded steps, the worst-case product bound is <i>2<sup>8</sup> = 256</i>, which "
        "remains finite; meanwhile, <i>X<sub>k-1</sub>(1 - X<sub>k-1</sub>) → 0</i> near 0 and 1, attenuating curve "
        "updates in bright pixels. Next, a 3-channel gate head <i>bc_head([F<sub>shared</sub>, L])</i> predicts spatial maps "
        "<i>(bc<sub>0</sub>, bc<sub>1</sub>, bc<sub>2</sub>)</i>, yielding illumination-guided gain "
        "<i>B<sub>corr</sub></i> and shadow lift <i>δ<sub>lift</sub></i>:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>B<sub>corr</sub> = clamp(1 + γ(1 - L)tanh(bc<sub>0</sub>), 0.5, 2.0), &nbsp;&nbsp; "
        "δ<sub>lift</sub> = 0.10·σ(bc<sub>1</sub>)(1 - L), &nbsp;&nbsp; "
        "X<sub>bright</sub> = clamp(X<sub>8</sub> · B<sub>corr</sub> + δ<sub>lift</sub>, 0, 1) &nbsp;&nbsp; (5)</i>",
        s_eq,
    ))
    story.append(Paragraph(
        "where <i>γ</i> is a learnable scalar gain-scale parameter initialized to 0.25, <i>tanh(bc<sub>0</sub>) ∈ [-1, 1]</i>, "
        "<i>σ(bc<sub>1</sub>) ∈ (0, 1)</i> modulates dark-region lifting, and <i>w<sub>cp</sub>=0.5σ(bc<sub>2</sub>)</i> "
        "starts near 0.25 at initialization. Because <i>B<sub>corr</sub></i> can reach 2.0 and <i>X<sub>bright</sub></i> is clamped to [0, 1], "
        "extreme gain predictions can still clip near-saturated regions; in practice, smoothness and L1 losses keep "
        "<i>B<sub>corr</sub></i> moderate. Finally, BT.601 luminance <i>Y(·) = 0.299R + 0.587G + 0.114B</i> computes a "
        "chromaticity-preserving projection <i>I<sub>cp</sub></i> blended via learnable <i>w<sub>cp</sub> ∈ [0, 0.5]</i>:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>I<sub>cp</sub> = clamp(I · (Y(X<sub>bright</sub>)+ε)/(Y(I)+ε), 0, 1), &nbsp;&nbsp; "
        "I<sub>illum</sub> = (1 - w<sub>cp</sub>)X<sub>bright</sub> + w<sub>cp</sub>I<sub>cp</sub> &nbsp;&nbsp; (6)</i>",
        s_eq,
    ))

    story.append(Paragraph("<i>C. Stage 2: Multi-Scale MIRNet Backbone</i>", s_h2))
    story.append(Paragraph(
        "<i>I<sub>illum</sub></i> is reflect-padded to a multiple of 4 and processed by the unmodified MIRNet backbone "
        "[6], stacking 3 Residual Recurrent Groups (RRGs) with 2 Multi-Scale Residual Blocks (MSRBs) each across three "
        "resolutions (<i>H×W×64</i>, <i>H/2×W/2×128</i>, <i>H/4×W/4×256</i>). Dual Attention Units (DAU) combine "
        "spatial and channel attention, SKFF fuses cross-scale features, and anti-aliased binomial downsampling suppresses "
        "aliasing, producing denoised <i>I<sub>mir</sub></i> and features <i>F<sub>mir</sub></i>.",
        s_body,
    ))

    story.append(Paragraph("<i>D. Stage 3: Spatio-Channel Adaptive Feature Fusion (AFF)</i>", s_h2))
    story.append(Paragraph(
        "To prevent oversmoothing, AFF combines raw input edge features <i>F<sub>orig</sub></i> (from a 3-layer "
        "residual encoder on <i>I</i>), denoised features <i>F<sub>mir</sub></i>, and illumination features "
        "<i>F<sub>illum</sub></i>. A spatial gate predicts pixel-wise 3-simplex weights <i>W<sub>s</sub></i>, and "
        "global average pooling plus an MLP on <i>U = ∑ W<sub>s,b</sub> · F<sub>b</sub></i> predicts channel weights "
        "<i>W<sub>c</sub></i>:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>F<sub>base</sub> = ∑<sub>b=0..2</sub> W<sub>s,b</sub> · (3 W<sub>c,b</sub> · F<sub>b</sub>), &nbsp;&nbsp; "
        "F<sub>fused</sub> = F<sub>base</sub> + Refine(F<sub>base</sub>) &nbsp;&nbsp; (7)</i>",
        s_eq,
    ))

    story.append(Paragraph("<i>E. Stage 4: Residual Refinement and Composite Loss</i>", s_h2))
    story.append(Paragraph(
        "A two-layer residual head predicts <i>ΔI<sub>refine</sub></i> from <i>F<sub>fused</sub></i>, yielding "
        "<i>Î = clamp(I<sub>mir</sub> + ΔI<sub>refine</sub>, 0, 1)</i> (Table II). Training minimizes:",
        s_body,
    ))
    story.append(Paragraph(
        "<i>L<sub>total</sub> = w<sub>L1</sub>L<sub>L1</sub> + w<sub>SSIM</sub>(1 - SSIM) + w<sub>color</sub>L<sub>color</sub> + "
        "w<sub>smooth</sub>L<sub>smooth</sub> + w<sub>perc</sub>L<sub>VGG</sub> &nbsp;&nbsp; (8)</i>",
        s_eq,
    ))
    story.append(Paragraph(
        "Here, <i>L<sub>L1</sub> = ||Î - Y||<sub>1</sub></i>, SSIM [27] uses an 11×11 Gaussian window (<i>σ=1.5, C<sub>1</sub>=0.01<sup>2</sup>, C<sub>2</sub>=0.03<sup>2</sup></i>), "
        "<i>L<sub>color</sub></i> combines Gray-World channel balance with cosine angular alignment, "
        "<i>L<sub>smooth</sub></i> applies edge-attenuated Total Variation on <i>L</i> plus quadratic smoothness on "
        "<i>A<sub>k</sub></i>, and <i>L<sub>VGG</sub></i> computes L1 distance across frozen VGG16 [28] layers "
        "<i>{relu1_2, relu2_2, relu3_3}</i>.",
        s_body,
    ))
    story.append(KeepTogether([
        Paragraph("TABLE II: LAYER-WISE TENSOR FLOW ACROSS SUB-MODULES.", s_tbl_cap),
        ieee_table([
            ["Sub-Module", "Input Shape", "Output Shape", "Core Ops"],
            ["Curve Estimator", "(B,3,H,W)", "I_illum, L, F(64)", "DW-Res(1,2,4,1)+SE"],
            ["MIRNet Backbone", "(B,3,H',W')", "I_mir(3), F_mir(64)", "3×RRG, 2×MSRB, DAU"],
            ["OrigFeatEncoder", "(B,3,H,W)", "F_orig(B,64,H,W)", "3×3 Stem + 2×3×3 Res"],
            ["SpatialGate (AFF)", "(B,192,H,W)", "W_s(B,3,H,W)", "1×1→3×3→3×3+Softmax"],
            ["ChannelAttn (AFF)", "(B,64,H,W)", "W_c(B,3,64,1,1)", "GAP + 64→16→3×64"],
            ["Refinement Head", "(B,64,H,W)", "Î(B,3,H,W)", "2×3×3 Res + 3×3 RGB"],
        ], [0.85 * inch, 0.64 * inch, 0.93 * inch, 0.88 * inch], font_size=6.3),
    ]))
    story.append(Spacer(1, 3))

    # ── IV. EXPERIMENTS ──
    story.append(Paragraph("IV. EXPERIMENTS AND RESULTS", s_h1))
    story.append(Paragraph("<i>A. Experimental Setup and Validation Protocol</i>", s_h2))
    story.append(Paragraph(
        "Paired training and testing use LOL [12] (485 training pairs in <i>our485</i>, 15 test pairs in <i>eval15</i> "
        "at 600×400). For the controlled ablations in Table VIII, <i>eval15</i> was not used at all; instead, models were "
        "trained on 450 pairs and evaluated strictly on the 35 held-out validation images from <i>our485</i>. By contrast, "
        "the full 130-epoch Config D run monitored <i>eval15</i> during training (Fig. 3), which can introduce "
        "checkpoint-selection optimism. No-reference quality is "
        "measured via BRISQUE [29] on LIME [4] (10 images) and DICM [7] (21 readable images). Perceptual similarity uses "
        "AlexNet LPIPS [30] and color error uses Euclidean CIELAB ΔE<sub>76</sub> [31].",
        s_body,
    ))
    story.append(Paragraph(
        "All runs used PyTorch 2.11.0+cu128 on an NVIDIA RTX 3050 (6 GB) GPU with CUDA AMP (FP16), AdamW [32] "
        "(<i>β<sub>1</sub>=0.9, β<sub>2</sub>=0.999</i>, weight decay 10<sup>-4</sup>), gradient clipping (1.0), "
        "CosineAnnealingLR (<i>η<sub>min</sub>=10<sup>-6</sup></i>), seed 42 (seeds 42, 123, 456 for 3-seed Config D), "
        "and random horizontal/vertical flips. Table III lists the 130-epoch schedule (100 base + 15 perceptual + 15 "
        "color-unbiased epochs); '1×4' denotes batch size 1 with 4-step gradient accumulation, and w_smooth=0.50 in "
        "Stage 2 suppresses patchy brightening at 192×192. We report <b>single-pass</b> inference as primary, and 4× TTA "
        "(<i>Î<sub>TTA</sub> = (1/4)∑<sub>t∈{id, H, V, HV}</sub> T<sup>-1</sup>(f<sub>Hybrid</sub>(T(I)))</i>) "
        "only as a secondary reference (4× latency).",
        s_body,
    ))
    story.append(Paragraph("TABLE III: THREE-STAGE PROGRESSIVE TRAINING SCHEDULE.", s_tbl_cap))
    story.append(ieee_table([
        ["Stage", "Epochs", "Patch / BS", "LR", "Loss (L1, SSIM, Col, Sm, VGG)"],
        ["Stage 1 (Base)", "1–100", "128×128 / 4", "2e-4→1e-6", "(1.0, 0.25, 0.10, 0.05, 0.0)"],
        ["Stage 2 (Percept.)", "101–115", "192×192 / 1×4", "5e-5→1e-6", "(1.0, 0.35, 0.15, 0.50, 0.05)"],
        ["Stage 3 (Unbiased)", "116–130", "192×192 / 1×4", "3e-5→1e-6", "(1.5, 0.50, 0.00, 0.10, 0.0)"],
    ], [0.76 * inch, 0.42 * inch, 0.62 * inch, 0.50 * inch, 1.00 * inch], font_size=6.7))
    story.append(Spacer(1, 3))
    story.append(fig_block(
        "paper_figures/fig2_training_curves.png",
        "Fig. 3. Stage-1 training and validation loss, PSNR (dB), and SSIM curves comparing Config A (20 epochs) and "
        "Config D (100 epochs).",
        max_h=0.68 * inch,
    ))

    # ── IV.B Quantitative Benchmark Comparison (continuous flow, no forced PageBreak) ──
    story.append(Paragraph("<i>B. Quantitative Benchmark Comparison</i>", s_h2))
    story.append(Paragraph("TABLE IV: QUANTITATIVE COMPARISON ON LOL EVAL15 (PUBLISHED BASELINES; SINGLE-PASS PRIMARY).", s_tbl_cap))
    t_sota = [
        ["Method", "Venue", "Params", "PSNR ↑", "SSIM ↑"],
        ["Raw Input", "—", "—", "6.80", "0.1507"],
        ["Zero-DCE [5]", "CVPR 2020", "0.079M", "14.86", "0.5590"],
        ["Zero-DCE++ [15]", "TPAMI 2022", "0.011M", "14.86", "0.5500"],
        ["RetinexNet [12]", "BMVC 2018", "0.84M", "16.77", "0.5600"],
        ["EnlightenGAN [16]", "TIP 2021", "8.64M", "17.48", "0.6510"],
        ["KinD [13]", "ACM MM 19", "8.02M", "17.65", "0.7750"],
        ["URetinex-Net [14]", "CVPR 2022", "0.40M", "21.33", "0.8350"],
        ["Restormer [20]", "CVPR 2022", "26.13M", "22.37", "0.8160"],
        ["MIRNet (Paper) [6]", "ECCV 2020", "31.79M", "24.14", "0.8300"],
        ["LLFormer [22]", "AAAI 2023", "24.52M", "24.60", "0.8230"],
        ["SNR-Net [21]", "CVPR 2022", "4.01M", "24.61", "0.8420"],
        ["Retinexformer [23]", "ICCV 2023", "1.61M", "25.16", "0.8450"],
        ["HybridMIRNet (Single)", "Proposed", "32.55M", "22.0190", "0.8400"],
        ["HybridMIRNet (4× TTA)", "Secondary", "32.55M", "22.0243", "0.8414"],
    ]
    story.append(ieee_table(t_sota, [1.14 * inch, 0.62 * inch, 0.48 * inch, 0.54 * inch, 0.52 * inch], bold_last_row=False, font_size=6.3))
    story.append(Spacer(1, 3))

    story.append(Paragraph(
        "Table IV compares single-pass HybridMIRNet against published LLIE methods (Fig. 4). Single-pass HybridMIRNet "
        "achieves <b>22.0190 dB PSNR</b>, <b>0.8400 SSIM</b>, and <b>0.1433 LPIPS</b> (vs. 0.5596 raw), outperforming "
        "Zero-DCE (+7.16 dB), RetinexNet (+5.25 dB), EnlightenGAN (+4.54 dB), KinD (+4.37 dB), and URetinex-Net (+0.69 dB "
        "PSNR, +0.0050 SSIM). Secondary 4× TTA yields 22.0243 dB / 0.8414 SSIM / 0.1439 LPIPS at 4× runtime cost. "
        "Transformers (LLFormer, SNR-Net, Retinexformer) and the official MIRNet checkpoint (24.14 dB) achieve higher "
        "PSNR under their published setups; we therefore compare against MIRNet under an identical 6 GB GPU budget in Table VIII.",
        s_body,
    ))
    story.append(fig_block(
        "overleaf/figures/fig4_benchmark_chart.jpg",
        "Fig. 4. Benchmark comparison of PSNR (dB) and SSIM across published LLIE methods and HybridMIRNet.",
        max_h=0.76 * inch,
    ))

    eval_rows = load_eval15_rows()
    story.append(KeepTogether([
        Paragraph("TABLE V: SINGLE-PASS PER-IMAGE RESULTS ON LOL EVAL15.", s_tbl_cap),
        ieee_table(eval_rows, [0.85 * inch, 0.85 * inch, 0.80 * inch, 0.80 * inch], bold_last_row=True, font_size=6.3),
    ]))
    story.append(Spacer(1, 2))
    story.append(Paragraph(
        "Table V lists single-pass per-scene metrics. Four scenes exceed 0.90 SSIM (79.png: 0.9156, 111.png: 0.9154, "
        "1.png: 0.9045, 146.png: 0.9038). Note that 1.png (25.482 dB) and 669.png (25.483 dB) both round to 25.48 dB "
        "while differing in SSIM. Across all 15 scenes (Table VI), the true median SSIM is <b>0.8710</b> (55.png) and "
        "median PSNR is 21.39 dB (111.png), while noisy indoor frames (179.png: 16.33 dB, 493.png: 0.6275 SSIM) pull the "
        "mean down. A one-sided Wilcoxon signed-rank test across all 15 eval15 pairs confirms significant gains for "
        "Config D over Config A in PSNR and SSIM (<i>W=120.0, p=3.05×10<sup>-5</sup></i>). Table VII summarizes Stage-1 to Stage-3 gains on 23.png and 55.png.",
        s_body,
    ))
    story.append(KeepTogether([
        Paragraph("TABLE VI: SUMMARY STATISTICS ACROSS LOL EVAL15.", s_tbl_cap),
        ieee_table([
            ["Statistic", "PSNR (dB)", "SSIM"],
            ["Minimum", "16.33", "0.6275"],
            ["Median", "21.39", "0.8710"],
            ["Mean ± Std (Single-Pass)", "22.0190 ± 3.58", "0.8400 ± 0.0817"],
            ["Mean (4× TTA, Secondary)", "22.0243", "0.8414"],
            ["Maximum", "26.94", "0.9156"],
        ], [1.40 * inch, 0.95 * inch, 0.95 * inch]),
    ]))
    story.append(KeepTogether([
        Paragraph("TABLE VII: PER-SCENE PSNR GAIN FROM STAGE 1 TO STAGE 3.", s_tbl_cap),
        ieee_table([
            ["Scene", "Stage 1 (dB)", "Stage 3 (dB)", "Gain (dB)"],
            ["23.png", "17.59", "21.72", "+4.13"],
            ["55.png", "16.76", "19.45", "+2.69"],
        ], [0.80 * inch, 0.85 * inch, 0.85 * inch, 0.80 * inch]),
    ]))

    # ── FULL PAGES: Qualitative Figures 5-9 packed cleanly with zero blank gaps ──
    story.append(NextPageTemplate("FullPage"))
    story.append(PageBreak())
    story.append(Paragraph("<i>C. Qualitative Visual and Diagnostic Analysis</i>", s_h2))
    story.append(fig_block(
        "overleaf/figures/fig5_lol_zoom.jpg",
        "Fig. 5. Zoomed detail crops on LOL eval15 scenes 22, 23, and 146 (single-pass inference matching Table V): "
        "(a) raw input, (b) curve-only Config A, (c) Stage-1 I_illum, (d) HybridMIRNet, and (e) ground truth.",
        width=CONTENT_W,
        max_h=4.65 * inch,
    ))
    story.append(Paragraph(
        "In Fig. 5 (single-pass inference matching Table V), curve-only Config A leaves "
        "severe shadow underexposure and chrominance grain on 22.png, whereas Stage-1 I_illum lifts dynamic "
        "range without highlight clipping, enabling MIRNet and AFF to recover clean wall surfaces.",
        s_body,
    ))
    story.append(fig_block(
        "overleaf/figures/fig7_dual_roi.jpg",
        "Fig. 6. Dual-ROI zoomed comparison on LOL eval15 scenes 111 and 79 across (a) low-light, (b) Config A, "
        "(c) Config B, (d) Config C, (e) HybridMIRNet, and (f) ground truth.",
        width=CONTENT_W,
        max_h=3.60 * inch,
    ))
    story.append(Paragraph(
        "Fig. 6 examines metallic perforations and glass cabinet reflections on 111.png and 79.png: Config B and Config C "
        "soften fine edges or shift white balance, whereas HybridMIRNet retains sharp perforations and neutral cabinet tones.",
        s_body,
    ))

    story.append(NextPageTemplate("FullPage"))
    story.append(PageBreak())
    story.append(fig_block(
        "overleaf/figures/fig8_illum_decomp.jpg",
        "Fig. 7. Illumination map L, illumination difference |L - L_GT|, and 0–255 luminance histograms on LOL eval15 scene 23.",
        width=CONTENT_W,
        max_h=3.15 * inch,
    ))
    story.append(Paragraph(
        "On noisy scene 23.png (Fig. 7), Config A and Config C exhibit large illumination deviations |L - L_GT|, while "
        "HybridMIRNet aligns the upper luminance histogram mode with ground truth.",
        s_body,
    ))
    story.append(fig_block(
        "overleaf/figures/fig9_heatmaps.jpg",
        "Fig. 8. Multi-perspective heatmap and histogram comparison on LOL eval15 scene 22: RGB crop, luminance heatmap, "
        "absolute error |Î - Y|, and 0–255 luminance histogram.",
        width=CONTENT_W,
        max_h=3.20 * inch,
    ))
    story.append(Paragraph(
        "Fig. 8 confirms low spatial error |Î - Y| on 22.png, and Fig. 9 shows that on 55.png and 748.png, Config C "
        "shifts mid-tone histogram peaks (146 vs. 204 on 55.png; 135 vs. 98 on 748.png), whereas HybridMIRNet matches "
        "the bimodal ground-truth distribution.",
        s_body,
    ))
    story.append(fig_block(
        "overleaf/figures/fig10_ablation_hist.jpg",
        "Fig. 9. Ablation visual and 0–255 luminance histogram comparison on LOL eval15 scenes 55 and 748.",
        width=CONTENT_W,
        max_h=2.70 * inch,
    ))

    # ── TWO-COLUMN: Controlled Ablations, Runtime, BRISQUE, 4K UI, Conclusion, Refs ──
    story.append(NextPageTemplate("TwoCol"))
    story.append(PageBreak())
    story.append(Paragraph("<i>D. Controlled Ablation Analysis and Runtime Profile</i>", s_h2))
    story.append(Paragraph(
        "We separate the controlled 15-epoch ablations on the 35 held-out validation images from our485 (Table VIII, Fig. 10) "
        "from the 130-epoch progression on eval15 (Table IX); ΔE<sub>76</sub> values (16.09±0.29 vs. 11.68) reflect these "
        "two distinct sets. In Table VIII, Config C (no AFF: 18.62 dB) trails Config B (19.24 dB) because sequential "
        "pre-conditioning alters raw edges. Adding AFF (Config D, 3 seeds; ± denotes std) yields comparable PSNR "
        "(19.23±0.13 vs. 19.24 dB) while improving SSIM (0.7886±0.0031) and LPIPS (0.2438±0.0121 vs. 0.2833), with "
        "ΔE<sub>76</sub> within 1 std (16.09±0.29 vs. 16.31). Config A (20 ep, 8.40 dB) is an under-trained internal reference.",
        s_body,
    ))
    story.append(Paragraph("TABLE VIII: CONTROLLED 15-EPOCH ABLATION ON 35 HELD-OUT IMAGES (± STD).", s_tbl_cap))
    story.append(ieee_table([
        ["Configuration", "PSNR↑", "SSIM↑", "LPIPS↓", "ΔE76↓"],
        ["Config B: MIRNet (1 seed)", "19.24", "0.7795", "0.2833", "16.31"],
        ["Config C: No AFF (1 seed)", "18.62", "0.7710", "0.2788", "17.21"],
        ["Config D: Hybrid (3 seeds)", "19.23±.13", ".7886±.003", ".2438±.012", "16.09±.29"],
    ], [1.26 * inch, 0.52 * inch, 0.54 * inch, 0.54 * inch, 0.44 * inch], bold_last_row=True, font_size=6.3))
    story.append(Spacer(1, 3))

    story.append(Paragraph("TABLE IX: PROGRESSIVE 130-EPOCH STAGE RESULTS ON EVAL15.", s_tbl_cap))
    story.append(ieee_table([
        ["Stage / Setup", "PSNR↑", "SSIM↑", "LPIPS↓", "ΔE76↓"],
        ["Raw Low-Light Input", "6.80", "0.1507", "0.5596", "47.32"],
        ["Config A (20 ep, internal ref.)", "8.40", "0.2820", "0.3321", "16.98"],
        ["Config D Stage 1 (100 ep)", "21.34", "0.8340", "—", "—"],
        ["Config D Stage 2 (115 ep)", "21.40", "0.8352", "—", "12.88"],
        ["Stage 3 (Single-Pass, 130 ep)", "22.0190", "0.8400", "0.1433", "11.68"],
        ["Stage 3 + 4× TTA (Secondary)", "22.0243", "0.8414", "0.1439", "11.68"],
    ], [1.34 * inch, 0.50 * inch, 0.48 * inch, 0.48 * inch, 0.50 * inch], bold_last_row=False, font_size=6.2))
    story.append(Spacer(1, 3))

    story.append(Paragraph(
        "All rows in Table IX are evaluated on LOL eval15. Stage 3 reaches 22.0190 dB PSNR and 11.68 ΔE<sub>76</sub> "
        "(vs. 21.40 dB and 12.88 ΔE<sub>76</sub> in Stage 2, and 47.32 raw); isolating <i>w<sub>color</sub>=0.0</i> from "
        "the concurrent loss re-weighting (<i>w<sub>L1</sub>=1.5, w<sub>SSIM</sub>=0.50</i>) and extra 15 epochs "
        "requires a dedicated control run. "
        "Table X shows matched 600×400 runtime: HybridMIRNet (32.55M) is heavy relative to Retinexformer (1.61M) or "
        "Zero-DCE (0.079M), requiring 855.2 ms forward-pass GPU time (FP16, 1.28 s E2E) and 17.57 s on CPU.",
        s_body,
    ))
    story.append(KeepTogether([
        Paragraph("TABLE X: COMPUTATIONAL COMPLEXITY AND MATCHED 600×400 LATENCY.", s_tbl_cap),
        ieee_table([
            ["Metric", "Config A (Curve)", "Config D (Hybrid)"],
            ["Total Parameters", "74,317 (0.07M)", "32,548,771 (32.55M)"],
            ["CPU Latency (600×400, FP32)", "324.1 ms", "17,566.8 ms"],
            ["GPU Latency (600×400, FP16)", "21.4 ms", "855.2 ms (1.28 s E2E)"],
            ["Training Precision", "FP32 / AMP", "CUDA AMP (FP16)"],
        ], [1.30 * inch, 0.90 * inch, 1.10 * inch]),
    ]))
    story.append(fig_block(
        "paper_figures/fig3_ablation.png",
        "Fig. 10. Controlled ablation comparison across Configs A–D showing PSNR, SSIM, and log-scale parameter footprint.",
        max_h=0.90 * inch,
    ))

    story.append(Paragraph("<i>E. No-Reference Evaluation, Limitations, and 4K-Class Deployment</i>", s_h2))
    story.append(Paragraph(
        "Table XI reports LPIPS on LOL eval15 and no-reference BRISQUE on LIME and DICM (Fig. 11). While LPIPS drops "
        "74.4% vs. raw (0.1433 vs. 0.5596), BRISQUE is <b>worse than raw input</b> on both LIME (27.48 vs. 19.63) and "
        "DICM (19.40 vs. 12.82), improving only over Config A on DICM. Because BRISQUE's natural-scene statistics penalize "
        "sharpened high-frequency contrast and residual noise in enhanced dark frames, we do not claim no-reference "
        "superiority; NIQE or user-study evaluation, multi-seed Config B/C runs, full 130-epoch held-out validation, "
        "LOL-v2 testing, and finer module ablations remain future work.",
        s_body,
    ))
    story.append(KeepTogether([
        Paragraph("TABLE XI: PERCEPTUAL (LPIPS) AND NO-REFERENCE (BRISQUE).", s_tbl_cap),
        ieee_table([
            ["Dataset", "Metric", "Config A / Raw", "HybridMIRNet"],
            ["LOL eval15 (15 imgs)", "LPIPS ↓", "0.3321 / 0.5596", "0.1433 ± 0.0471"],
            ["LIME (10 real imgs)", "BRISQUE ↓", "19.62 / 19.63", "27.48 ± 11.69"],
            ["DICM (21 valid imgs)", "BRISQUE ↓", "25.19 / 12.82", "19.40 ± 10.92"],
        ], [1.05 * inch, 0.65 * inch, 0.80 * inch, 0.80 * inch], font_size=6.7),
    ]))
    story.append(fig_block(
        "overleaf/figures/fig12_realworld.jpg",
        "Fig. 11. Unseen real-world comparison on LIME (1.bmp, 10.bmp) and DICM (01.jpg): Raw vs. Config A vs. HybridMIRNet.",
        max_h=1.15 * inch,
    ))
    story.append(Paragraph(
        "For practical deployment under 4 GB VRAM, we implemented cosine-blended 512×512 tiled inference. Fig. 12 shows "
        "a live UI capture processed from 1280×960 to 3840×2880 (4K-class), demonstrating seamless tile stitching across "
        "high-resolution frames.",
        s_body,
    ))
    story.append(fig_block(
        "overleaf/figures/fig13_ui_4k_output.jpg",
        "Fig. 12. Interactive 4K-class (3840×2880) tiled-inference deployment capture: input (1280×960) vs. tiled output "
        "(3840×2880) demonstrating seamless cosine-blended 512×512 tile stitching.",
        max_h=1.15 * inch,
    ))

    story.append(Paragraph("V. CONCLUSION", s_h1))
    story.append(Paragraph(
        "We presented <b>HybridMIRNet</b>, combining a Zero-DCE-style iterative curve estimator and BT.601 chromaticity "
        "projection with an unmodified MIRNet backbone via Spatio-Channel AFF and residual refinement. On LOL eval15, "
        "single-pass HybridMIRNet achieves <b>22.0190 dB PSNR</b>, <b>0.8400 SSIM</b>, <b>0.1433 LPIPS</b>, and "
        "<b>11.68 CIELAB ΔE<sub>76</sub></b>, outperforming Zero-DCE, RetinexNet, EnlightenGAN, KinD, and URetinex-Net. On a "
        "controlled 15-epoch 35-image held-out validation split, HybridMIRNet achieves comparable PSNR to MIRNet alone "
        "while improving SSIM and LPIPS under the same 6 GB GPU budget.",
        s_body,
    ))

    story.append(Paragraph("ACKNOWLEDGMENT", s_h1))
    story.append(Paragraph(
        "The authors thank the Department of Computer Science and Engineering, IIIT Sonepat, for computational resources. "
        "In accordance with IEEE policy, the authors disclose that large language model assistance was used for text "
        "drafting, editing, and document formatting; all experiments, code execution, and reported measurements were "
        "conducted and verified by the authors.",
        s_body,
    ))

    story.append(Paragraph("REFERENCES", s_h1))
    refs = [
        "[1] M. Abdullah-Al-Wadud et al., \"A dynamic histogram equalization for image contrast enhancement,\" <i>IEEE Trans. Consum. Electron.</i>, vol. 53, no. 2, pp. 593–600, 2007.",
        "[2] S. M. Pizer et al., \"Adaptive histogram equalization and its variations,\" <i>Comput. Vis., Graph., Image Process.</i>, vol. 39, no. 3, pp. 355–368, 1987.",
        "[3] E. H. Land, \"The Retinex theory of color vision,\" <i>Sci. Am.</i>, vol. 237, no. 6, pp. 108–129, 1977.",
        "[4] X. Guo, Y. Li, and H. Ling, \"LIME: Low-light image enhancement via illumination map estimation,\" <i>IEEE Trans. Image Process.</i>, vol. 26, no. 2, pp. 982–993, 2017.",
        "[5] C. Guo et al., \"Zero-reference deep curve estimation for low-light image enhancement,\" in <i>Proc. IEEE/CVF CVPR</i>, 2020, pp. 1780–1789.",
        "[6] S. W. Zamir et al., \"Learning enriched features for real image restoration and enhancement,\" in <i>Proc. ECCV</i>, 2020, pp. 492–511.",
        "[7] C. Lee, C. Lee, and C.-S. Kim, \"Contrast enhancement based on layered difference representation of 2D histograms,\" <i>IEEE Trans. Image Process.</i>, vol. 22, no. 12, pp. 5372–5384, 2013.",
        "[8] D. J. Jobson, Z. Rahman, and G. A. Woodell, \"A multiscale Retinex for bridging the gap between color images and the human observation of scenes,\" <i>IEEE Trans. Image Process.</i>, vol. 6, no. 7, pp. 965–976, 1997.",
        "[9] S. Wang et al., \"Naturalness preserved enhancement algorithm for non-uniform illumination images,\" <i>IEEE Trans. Image Process.</i>, vol. 22, no. 9, pp. 3538–3548, 2013.",
        "[10] X. Fu et al., \"A probabilistic method for image enhancement with simultaneous illumination and reflectance estimation,\" <i>IEEE Trans. Image Process.</i>, vol. 24, no. 12, pp. 4965–4977, 2015.",
        "[11] K. G. Lore, A. Akintayo, and S. Sarkar, \"LLNet: A deep autoencoder approach to natural low-light image enhancement,\" <i>Pattern Recognit.</i>, vol. 61, pp. 650–662, 2017.",
        "[12] C. Wei et al., \"Deep Retinex decomposition for low-light enhancement,\" in <i>Proc. BMVC</i>, 2018.",
        "[13] Y. Zhang, J. Zhang, and X. Guo, \"Kindling the darkness: A practical low-light image enhancer,\" in <i>Proc. ACM MM</i>, 2019, pp. 1632–1640.",
        "[14] W. Wu et al., \"URetinex-Net: Retinex-based deep unfolding network for low-light image enhancement,\" in <i>Proc. IEEE/CVF CVPR</i>, 2022, pp. 5901–5910.",
        "[15] C. Li, C. Guo, and C. C. Loy, \"Learning to enhance low-light image via zero-reference deep curve estimation,\" <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 44, no. 8, pp. 4225–4238, 2022.",
        "[16] Y. Jiang et al., \"EnlightenGAN: Deep light enhancement without paired supervision,\" <i>IEEE Trans. Image Process.</i>, vol. 30, pp. 2340–2349, 2021.",
        "[17] L. Ma et al., \"Toward fast, flexible, and robust low-light image enhancement,\" in <i>Proc. IEEE/CVF CVPR</i>, 2022, pp. 5637–5646.",
        "[18] S. W. Zamir et al., \"Learning enriched features for fast image restoration and enhancement,\" <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 45, no. 2, pp. 1934–1948, 2023.",
        "[19] Z. Wang et al., \"Uformer: A general U-shaped Transformer for image restoration,\" in <i>Proc. IEEE/CVF CVPR</i>, 2022, pp. 17683–17693.",
        "[20] S. W. Zamir et al., \"Restormer: Efficient Transformer for high-resolution image restoration,\" in <i>Proc. IEEE/CVF CVPR</i>, 2022, pp. 5728–5739.",
        "[21] X. Xu et al., \"SNR-aware low-light image enhancement,\" in <i>Proc. IEEE/CVF CVPR</i>, 2022, pp. 17714–17724.",
        "[22] T. Wang et al., \"Ultra-high-definition low-light image enhancement: A benchmark and Transformer-based method,\" in <i>Proc. AAAI</i>, 2023, pp. 2654–2662.",
        "[23] Y. Cai et al., \"Retinexformer: One-stage Retinex-based Transformer for low-light image enhancement,\" in <i>Proc. IEEE/CVF ICCV</i>, 2023, pp. 12504–12513.",
        "[24] P. Jing et al., \"MacNet: Multi-scale alternating compensation network with illumination smoothness for low-light image enhancement,\" <i>IEEE Trans. Multimedia</i>, 2026.",
        "[25] K. He et al., \"Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification,\" in <i>Proc. IEEE ICCV</i>, 2015, pp. 1026–1034.",
        "[26] J. Hu, L. Shen, and G. Sun, \"Squeeze-and-excitation networks,\" in <i>Proc. IEEE/CVF CVPR</i>, 2018, pp. 7132–7141.",
        "[27] Z. Wang et al., \"Image quality assessment: From error visibility to structural similarity,\" <i>IEEE Trans. Image Process.</i>, vol. 13, no. 4, pp. 600–612, 2004.",
        "[28] K. Simonyan and A. Zisserman, \"Very deep convolutional networks for large-scale image recognition,\" in <i>Proc. ICLR</i>, 2015.",
        "[29] A. Mittal, A. K. Moorthy, and A. C. Bovik, \"No-reference image quality assessment in the spatial domain,\" <i>IEEE Trans. Image Process.</i>, vol. 21, no. 12, pp. 4695–4708, 2012.",
        "[30] R. Zhang et al., \"The unreasonable effectiveness of deep features as a perceptual metric,\" in <i>Proc. IEEE/CVF CVPR</i>, 2018, pp. 586–595.",
        "[31] A. R. Robertson, \"The CIE 1976 color-difference formulae,\" <i>Color Res. Appl.</i>, vol. 2, no. 1, pp. 7–11, 1977.",
        "[32] I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in <i>Proc. ICLR</i>, 2019.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story)
    print(f"Final IEEE PDF built successfully: {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
