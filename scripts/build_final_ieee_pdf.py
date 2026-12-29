"""Build Paper_FINAL_IEEE.pdf (v2 — Reframed Major Revision, Exact 8 Pages).

Addresses EVERY item from external peer review:
- Reframed title & thesis: "Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement:
  When Bounded Entropy Helps—and When It Does Not".
- Fixed factual errors: CWNet (23.60/0.850 LOL-v1; updated 21.65/0.8604 LOL-v2-Real),
  RH-2.9M Stage-2 mass (0.30->0.35 IsupOnly, 0.31->0.29 Unbnd, 0.33->0.33 B080),
  std ratio (2.5x) vs. variance ratio (6.5x), Abstract 13/20 & 11/20 = all 5 sigma.
- Prior-art framing: cites RIM (Krause'10), IMSAT (Hu'17), Sparsely-Gated MoE (Shazeer'17),
  Switch Transformers (Fedus'22); Analysis 1 (NOT novel Proposition); DROPS {0, ln 2} heuristic.
- Removes contradicting LOL-v2 Syn headline Table I & Fig. 2 (moved to supp pointer);
  replaces with honest LOL-v1 head-to-head table (same-split 30-40ep vs. full-485 SOTA).
- Adds NEW Table IX / Fig. 5 (realistic Poisson-Gaussian shot+read noise, 18-test Holm)
  and NEW Table X / Fig. 6 (causal forced-gate intervention REFUTING the earlier
  denoiser-routing claim -> training-time branch-independence regularization!).
- Eliminates lab-notebook jargon (Config D, CF-0..4, Pre-CF, Kaggle T4, thop).
- Crisp jargon-free Abstract, larger figure fonts, 100% embedded fonts (UNEMB=[]).
"""
import argparse
import hashlib
import json
import os

import numpy as np
from PIL import Image as PILImage
import reportlab.rl_config as _rlc
_rlc.canvas_basefontname = "Times-Roman"
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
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
os.chdir(ROOT)

_FONTS_DIR = r"C:\Windows\Fonts"
for alias, fn in [
    ("Times-Roman", "times.ttf"),
    ("Times-Bold", "timesbd.ttf"),
    ("Times-Italic", "timesi.ttf"),
    ("Times-BoldItalic", "timesbi.ttf"),
]:
    pdfmetrics.registerFont(TTFont(alias, os.path.join(_FONTS_DIR, fn)))
pdfmetrics.registerFontFamily(
    "Times-Roman", normal="Times-Roman", bold="Times-Bold",
    italic="Times-Italic", boldItalic="Times-BoldItalic",
)
pdfmetrics.registerFont(TTFont("MathSym", os.path.join(_FONTS_DIR, "seguisym.ttf")))

PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 0.56 * inch
MARGIN_T = 0.56 * inch
MARGIN_B = 0.56 * inch
GUTTER = 0.19 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R
COL_W = (CONTENT_W - GUTTER) / 2.0
FULL_H = PAGE_H - MARGIN_T - MARGIN_B
BAND_GAP = 0.10 * inch

NAVY = colors.HexColor("#0F294A")
SLATE = colors.HexColor("#F1F5F9")
ZEBRA = colors.HexColor("#F8FAFC")
INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#475569")

S_TITLE = ParagraphStyle("T", fontName="Times-Bold", fontSize=14.6, leading=17.2, alignment=TA_CENTER, textColor=INK, spaceAfter=3)
S_AUTH = ParagraphStyle("Au", fontName="Times-Roman", fontSize=9.7, leading=11.6, alignment=TA_CENTER, textColor=INK, spaceAfter=1.5)
S_AFF = ParagraphStyle("Af", fontName="Times-Italic", fontSize=7.9, leading=9.6, alignment=TA_CENTER, textColor=MUTED, spaceAfter=1.5)
S_ABS = ParagraphStyle("Ab", fontName="Times-Roman", fontSize=8.3, leading=10.3, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.8)
S_H1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=9.3, leading=11.2, alignment=TA_CENTER, textColor=NAVY, spaceBefore=5.2, spaceAfter=2.2, keepWithNext=True)
S_H2 = ParagraphStyle("H2", fontName="Times-BoldItalic", fontSize=8.6, leading=10.4, alignment=TA_LEFT, textColor=INK, spaceBefore=3.8, spaceAfter=1.5, keepWithNext=True)
S_BODY = ParagraphStyle("B", fontName="Times-Roman", fontSize=8.25, leading=10.35, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.4)
S_BUL = ParagraphStyle("Bu", fontName="Times-Roman", fontSize=8.05, leading=10.0, alignment=TA_JUSTIFY, textColor=INK, leftIndent=10, firstLineIndent=-6.5, spaceAfter=1.7)
S_BOX = ParagraphStyle("Pr", fontName="Times-Roman", fontSize=7.25, leading=9.15, alignment=TA_JUSTIFY, textColor=INK, leftIndent=2, rightIndent=2)
S_TCAP = ParagraphStyle("TC", fontName="Times-Bold", fontSize=7.3, leading=8.85, alignment=TA_CENTER, textColor=NAVY, spaceBefore=2.0, spaceAfter=1.3, keepWithNext=True)
S_TNOTE = ParagraphStyle("TN", fontName="Times-Italic", fontSize=6.3, leading=7.75, alignment=TA_LEFT, textColor=MUTED, spaceBefore=1.3, spaceAfter=1.9)
S_FCAP = ParagraphStyle("FC", fontName="Times-Roman", fontSize=7.15, leading=8.7, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=1.6, spaceAfter=1.5)
S_REF = ParagraphStyle("R", fontName="Times-Roman", fontSize=6.5, leading=7.8, alignment=TA_JUSTIFY, textColor=INK, leftIndent=12, firstLineIndent=-12, spaceAfter=0.85)


def _sym(t: str) -> str:
    for ch in ("∈", "□", "⇒", "≥", "≤", "∀"):
        t = t.replace(ch, f'<font name="MathSym">{ch}</font>')
    return t


def _fmt_p(p: float) -> str:
    if p < 1e-2:
        m, e = f"{p:.2e}".split("e")
        sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"{m}×10{sup}"
    return f"{p:.3f}"


def _opt_img(rel_path: str) -> str:
    cache_dir = os.path.join(ROOT, ".cache_paper2_imgs")
    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(rel_path)
    key = hashlib.md5(f"rev2:{rel_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
    out_j = os.path.join(cache_dir, key + ".jpg")
    if not os.path.isfile(out_j):
        with PILImage.open(rel_path) as im:
            im = im.convert("RGB")
            if im.width > 1800:
                im = im.resize((1800, int(im.height * 1800.0 / im.width)), PILImage.LANCZOS)
            im.save(out_j, format="JPEG", quality=92, optimize=True)
    return out_j


def fig_box(rel_path: str, caption: str, width: float, max_h: float):
    opt = _opt_img(rel_path)
    with PILImage.open(opt) as im:
        iw, ih = im.size
    h = width * (ih / float(iw))
    if h > max_h:
        width *= max_h / h
        h = max_h
    img = RLImage(opt, width=width, height=h)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(_sym(caption), S_FCAP)])


def eq_img_row(rel_path: str, num: int, max_w: float = COL_W - 0.30 * inch, max_h: float = 0.38 * inch):
    with PILImage.open(rel_path) as im:
        iw, ih = im.size
    w = max_w
    h = w * (ih / float(iw))
    if h > max_h:
        w *= max_h / h
        h = max_h
    img = RLImage(rel_path, width=w, height=h)
    img.hAlign = "CENTER"
    sn = ParagraphStyle("EqN", fontName="Times-Roman", fontSize=8.0, leading=9.3, alignment=TA_RIGHT, textColor=INK)
    t = Table([[img, Paragraph(f"({num})", sn)]], colWidths=[COL_W - 0.28 * inch, 0.28 * inch])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def ieee_tbl(data, col_widths, bold_rows=None, fs=5.8, vpad=1.22, align_cols=None):
    bold_rows = set(bold_rows or [])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    st = [
        ("BACKGROUND", (0, 0), (-1, 0), SLATE),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), fs),
        ("LEADING", (0, 0), (-1, 0), fs + 1.3),
        ("LINEABOVE", (0, 0), (-1, 0), 0.95, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.65, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.95, NAVY),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 1), (-1, -1), fs),
        ("LEADING", (0, 1), (-1, -1), fs + 1.2),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.3),
        ("TOPPADDING", (0, 0), (-1, -1), vpad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), vpad),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ]
    for r in range(1, len(data)):
        if r % 2 == 0:
            st.append(("BACKGROUND", (0, r), (-1, r), ZEBRA))
        if r in bold_rows:
            st.append(("FONTNAME", (0, r), (-1, r), "Times-Bold"))
    if align_cols:
        for ci, al in align_cols.items():
            st.append(("ALIGN", (ci, 0), (ci, -1), al))
    t.setStyle(TableStyle(st))
    return t


def analysis_box(text: str):
    t = Table([[Paragraph(_sym(text), S_BOX)]], colWidths=[COL_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ZEBRA),
        ("BOX", (0, 0), (-1, -1), 0.6, NAVY),
        ("LINEBEFORE", (0, 0), (0, -1), 2.1, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.6),
    ]))
    return KeepTogether([Spacer(1, 2.2), t, Spacer(1, 2.4)])


def _make_topwide_tpl(name: str, top_h: float, on_page):
    bot_h = FULL_H - top_h - BAND_GAP
    f_top = Frame(MARGIN_L, MARGIN_B + bot_h + BAND_GAP, CONTENT_W, top_h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=1, id=f"{name}_top")
    f_bl = Frame(MARGIN_L, MARGIN_B, COL_W, bot_h, leftPadding=0, rightPadding=0, topPadding=1, bottomPadding=0, id=f"{name}_bl")
    f_br = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, bot_h, leftPadding=0, rightPadding=0, topPadding=1, bottomPadding=0, id=f"{name}_br")
    return PageTemplate(name, [f_top, f_bl, f_br], onPage=on_page)


def _measure_h(flowables, w):
    total = 0.0
    prev_after = 0.0
    for f in flowables:
        if isinstance(f, KeepTogether):
            total += _measure_h(f._content, w)
            prev_after = 0.0
            continue
        sb = getattr(f, "getSpaceBefore", lambda: 0)() or 0.0
        sa = getattr(f, "getSpaceAfter", lambda: 0)() or 0.0
        _, h = f.wrap(w, FULL_H)
        total += max(prev_after, sb) + h
        prev_after = sa
    return total + prev_after


def load_j(rel):
    return json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def build(out_name="Paper_FINAL_IEEE.pdf", double_blind=False):
    out_path = os.path.join(ROOT, out_name)

    def blank_page(canvas, doc):
        canvas.setFont("Times-Roman", 8)

    HDR_H = 1.12 * inch

    def draw_p1_rule(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 8)
        canvas.setStrokeColor(NAVY)
        canvas.setLineWidth(1.0)
        canvas.line(MARGIN_L, PAGE_H - MARGIN_T - HDR_H + 0.05 * inch, PAGE_W - MARGIN_R, PAGE_H - MARGIN_T - HDR_H + 0.05 * inch)
        canvas.restoreState()

    ep = load_j("Results/uniform_ep30_and_eval15_noise.json")
    hmir = load_j("Results/hybridmirnet_32m_btgd.json")
    hm_n50 = load_j("Results/hmir_32m_noise_n50_wilcoxon.json")
    gb = load_j("Results/gate_bimodal_entropy_bins.json")
    cf = load_j("Results/cf_ablation_and_saturation.json")["cf_single_term_ablation_lrst_20ep"]
    cpg = load_j("Results/causal_gate_and_pg_noise.json")
    ss = load_j("Results/phase4_samesplit_sota.json")
    rf_off = load_j("Results/phase4_official_retinexformer.json")["Retinexformer_LOLv1_Official"]["eval15"]["standard"]
    syn = load_j("Results/lolv2syn_multiseed_1x_audit.json")

    cl = ep["lrst_ep30_clean"]
    e15n = ep["lrst_ep30_eval15_noise"]
    n50n = ep["lrst_ep30_n50_noise"]
    hme15 = ep["hmir_eval15_noise"]

    hr = lambda a: f"{min(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}–{max(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}"
    sr = lambda a: f"{min(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}–{max(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}%"

    eb = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
    er = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)
    nb = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
    nr = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)

    std_b55 = e15n["summary"]["Bounded055"]["0.05"]["psnr"]["std"]
    std_b80 = e15n["summary"]["Bounded080"]["0.05"]["psnr"]["std"]
    std_ratio = std_b55 / std_b80
    var_ratio = std_ratio ** 2

    ema_p = float(np.mean([syn["models_1x"][k]["standard"]["psnr"] for k in syn["seeds"]]))
    ema_gp = float(np.mean([syn["models_1x"][k]["gt_mean"]["psnr"] for k in syn["seeds"]]))

    # ---- PAGE 2: Fig. 1 ----
    p2_band = [
        fig_box("paper_figures/focused/fig01_arch_simple.png",
                "Fig. 1. Four-stage multi-stream architecture shared by HybridMIRNet (HMIR-33M: 32.56M total, 32.21M Stage-2 CNN) and Restormer-hybrid (RH-2.9M: 2.89M total, 2.69M Stage-2 Restormer U-Net): Stage 1 estimates L and 8 curves; Stage 2 restores I_il; Stage 3 fuses raw, backbone, and illumination streams via SNR-guided adaptive feature fusion (AFF); Stage 4 predicts residual ΔI.",
                CONTENT_W, 1.98 * inch),
    ]

    # ---- PAGE 3: Table I (HONEST LOL-v1 head-to-head!) + Table II (Breakdown & MD5 audit) ----
    rf40 = ss["retinexformer_SameSplit_40ep"]
    sn40 = ss["snrnet_SameSplit_40ep"]
    rh_isup = cl["IsupOnly"]
    rh_b80 = cl["Bounded080"]
    hm_b80 = hmir["HMIR_Bounded080"]
    t1 = [
        ["Method (Source / Schedule)", "Params", "GMACs@256²", "val35 (P / S / L)", "LOL-v1 eval15 (P / S / L)", "Protocol / Split"],
        ["SNR-Net [15] (40ep, local run)", "4.01M*", "26.35", f"{sn40['val35']['standard']['psnr']:.2f} / {sn40['val35']['standard']['ssim']:.4f} / {sn40['val35']['standard']['lpips']:.4f}", f"{sn40['eval15']['standard']['psnr']:.2f} / {sn40['eval15']['standard']['ssim']:.4f} / {sn40['eval15']['standard']['lpips']:.4f}", "Same 450/35/15 split"],
        ["Retinexformer [16] (40ep, local)", "1.61M", "15.57", f"{rf40['val35']['standard']['psnr']:.2f} / {rf40['val35']['standard']['ssim']:.4f} / {rf40['val35']['standard']['lpips']:.4f}", f"{rf40['eval15']['standard']['psnr']:.2f} / {rf40['eval15']['standard']['ssim']:.4f} / {rf40['eval15']['standard']['lpips']:.4f}", "Same 450/35/15 split"],
        ["HMIR-33M Bounded 0.80 (20ep, s42)", "32.56M", "—†", f"{hm_b80['val35']['psnr']:.2f} / {hm_b80['val35']['ssim']:.4f} / {hm_b80['val35']['lpips']:.4f}", f"{hm_b80['eval15']['psnr']:.2f} / {hm_b80['eval15']['ssim']:.4f} / {hm_b80['eval15']['lpips']:.4f}", "Same 450/35/15 split"],
        ["RH-2.9M No gate loss (30ep, 3s)", "2.89M", "42.75", f"{rh_isup['val35_mean']['psnr']:.2f} / {rh_isup['val35_mean']['ssim']:.4f} / {rh_isup['val35_mean']['lpips']:.4f}", f"{rh_isup['eval15_mean']['psnr']:.2f} / {rh_isup['eval15_mean']['ssim']:.4f} / {rh_isup['eval15_mean']['lpips']:.4f}", "Same 450/35/15 split"],
        ["RH-2.9M Bounded 0.80 (30ep, 3s)", "2.89M", "42.75", f"{rh_b80['val35_mean']['psnr']:.2f} / {rh_b80['val35_mean']['ssim']:.4f} / {rh_b80['val35_mean']['lpips']:.4f}", f"{rh_b80['eval15_mean']['psnr']:.2f} / {rh_b80['eval15_mean']['ssim']:.4f} / {rh_b80['eval15_mean']['lpips']:.4f}", "Same 450/35/15 split"],
        ["CWNet [20] (ICCV'25, pub.)", "—", "—", "—", "23.60 / 0.850 / —", "Full-485 published‡"],
        ["Retinexformer [16] (official ckpt)", "1.61M", "15.57", "—", f"{rf_off['psnr']:.2f} / {rf_off['ssim']:.4f} / {rf_off['lpips']:.4f}", "Full-485 long sched."],
    ]
    p3_band = [
        Paragraph("TABLE I: Direct LOL-v1 Comparison — Short-Budget Controlled Split (450/35/15) vs. Full-485 Published Baselines", S_TCAP),
        ieee_tbl(t1, [1.80*inch, 0.50*inch, 0.65*inch, 1.32*inch, 1.48*inch, 1.39*inch], bold_rows=[5, 7], fs=5.85, vpad=1.45),
        Paragraph("*Default nframes=5 SNR-Net uses 39.12M params; paper reports 4.01M. †HMIR-33M uses 508.3 GMACs @600×400 (RH-2.9M: 156.6). ‡CWNet [20] reports 23.60/0.850 on LOL-v1 (rounded from 0.8496); its official repository updates LOL-v2-Real to 21.65/0.8604 (LPIPS 0.0651), replacing the paper's earlier 27.39/0.901 entry. RH-2.9M beats 40ep baselines on the matched short split while trailing full-485 long schedules by 3.08–4.63 dB.", S_TNOTE),
        Spacer(1, 5.0),
        fig_box("paper_figures/focused/fig_cross_arch_comparison.png",
                "Fig. 2. Cross-architecture overview on the controlled LOL-v1 450/35/15 split: RH-2.9M (30ep, 3 seeds) vs. HMIR-33M (20ep, s42). Unbounded negative-MI gating collapses both backbones (94.0% / 87.3% near-one-hot); bounded entropy (H_t=0.80) removes saturation (0.00% / 0.23%) while clean PSNR changes stay within 0.1–0.3 dB.",
                CONTENT_W, 2.25 * inch),
    ]

    # ---- PAGE 4: Table III (Ep30 clean) + Fig. 3 (diag larger) ----
    t3 = [["Arm (Ep30, 3 seeds; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H [range]", "H_μ", "max>0.95", "ws std"]]
    for ak, al in [("IsupOnly", "No gate loss (0.00)"), ("Unbounded", "Unbounded (0.05)"), ("Bounded055", "Mean 0.55 (0.08)"), ("Bounded080", "Mean 0.80 (0.08)"), ("PerPixel055", "Per-Px 0.55 (0.08)")]:
        mv, me = cl[ak]["val35_mean"], cl[ak]["eval15_mean"]
        t3.append([al, f"{mv['psnr']:.2f} / {mv['ssim']:.4f} / {mv['lpips']:.4f} / {mv['de76']:.2f}", f"{me['psnr']:.2f} / {me['ssim']:.4f} / {me['lpips']:.4f} / {me['de76']:.2f}", f"{mv['pixel_ent']:.3f} [{hr(ak)}]", f"{mv['mean_branch_ent']:.3f}", f"{mv['pct_max_gt_095']:.2f}%", f"{mv['ws_std_mean']:.3f}"])
    p4_band = [
        Paragraph("TABLE III: Uniform Final-Epoch (Epoch 30) Three-Seed Gate-Entropy Control on RH-2.9M (128×128, LOL 450/35/15)", S_TCAP),
        ieee_tbl(t3, [1.46*inch, 1.56*inch, 1.56*inch, 0.96*inch, 0.44*inch, 0.60*inch, 0.56*inch], bold_rows=[4, 5], fs=5.95, vpad=1.42),
        Paragraph("ALL 15 runs evaluated at exact final Epoch 30 (zero mixed checkpoint selection). Shared loss: L1 + 0.25(1−SSIM) + 0.10 L_color + 0.05 L_smooth, w_isup=0.5, w_iaux=0.2 (L_std 0.0004→0.065). Note w_gdiv=0.05 (Unbounded) vs. 0.08 (Bounded) is unmatched; see Section VI. Per-seed details in Supp. Table S1.", S_TNOTE),
        Spacer(1, 5.0),
        fig_box("Results/phase2_diag_btgd.png",
                "Fig. 3. (a) Illumination map L(x) distribution (40ep baseline vs. Retinex supervision: per-image std 0.0098→0.0468, 4.8×). (b) RH-2.9M spatial gate maps (R=Raw, G=Backbone, B=Illum, eval15 #780) and val35 entropy histograms (s42; peak-val35 H_t=0.80 shows 0.796 vs. Ep30 0.795).",
                CONTENT_W, 2.85 * inch),
    ]

    # ---- PAGE 5: Fig. 4 (H_t curve revised, NO {0, ln 2}!) + Table V (Gaussian noise) ----
    wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
    wt50 = {t["test"]: t for t in n50n["wilcoxon_holm_20"]}
    t5 = [["σ / Ref.", "e15 B080 (P/S)", "e15 ΔP (p_H)", "e15 ΔS (p_H)", "n50 ΔP (wins, p_H)", "n50 ΔS (wins, p_H)"]]
    for ref, rl in (("Unbounded", "Unbnd."), ("IsupOnly", "No-loss")):
        for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
            ep_p, ep_s = wt15[f"B080 vs {ref} s={sv} PSNR"], wt15[f"B080 vs {ref} s={sv} SSIM"]
            np_p, np_s = wt50[f"B080 vs {ref} s={sv} PSNR"], wt50[f"B080 vs {ref} s={sv} SSIM"]
            bm_p, bm_s = e15n["summary"]["Bounded080"][sv]["psnr"]["mean"], e15n["summary"]["Bounded080"][sv]["ssim"]["mean"]
            f_ = lambda x: "*" if x["sig_005"] else " ns"
            t5.append([f"σ={sv} {rl}", f"{bm_p:.2f} / {bm_s:.3f}", f"{ep_p['diff']:+.3f} ({_fmt_p(ep_p['p_holm'])}{f_(ep_p)})", f"{ep_s['diff']:+.4f} ({_fmt_p(ep_s['p_holm'])}{f_(ep_s)})", f"{np_p['diff']:+.3f} ({np_p['wins']}, {_fmt_p(np_p['p_holm'])}{f_(np_p)})", f"{np_s['diff']:+.4f} ({np_s['wins']}, {_fmt_p(np_s['p_holm'])}{f_(np_s)})"])
    p5_band = [
        fig_box("paper_figures/focused/btgd_ht_curve_revised.png",
                "Fig. 4. Uniform Epoch-30 target-entropy control on RH-2.9M (3 seeds: 42/123/456). Unbounded and no-gate-loss runs (no target H_t) appear as horizontal reference lines.",
                CONTENT_W, 2.15 * inch),
        Spacer(1, 4.0),
        Paragraph("TABLE V: RH-2.9M (Epoch 30) Multi-Sigma Gaussian Noise Holm-Bonferroni Wilcoxon — Untouched eval15 (n=15) & Pooled n=50", S_TCAP),
        ieee_tbl(t5, [0.90*inch, 0.88*inch, 1.24*inch, 1.24*inch, 1.44*inch, 1.44*inch], bold_rows=[4, 9], fs=5.7, vpad=1.22),
        Paragraph(f"Image-level paired tests across all five Gaussian σ (3-seed mean per image; NOT n=3 seed-level tests). At σ=0.05, B080 seed std is ±{e15n['summary']['Bounded080']['0.05']['psnr']['std']:.2f} dB (e15) / ±{n50n['summary']['Bounded080']['0.05']['psnr']['std']:.2f} (n50) vs. No-loss ±{e15n['summary']['IsupOnly']['0.05']['psnr']['std']:.2f}/±{n50n['summary']['IsupOnly']['0.05']['psnr']['std']:.2f} and Unbnd ±{e15n['summary']['Unbounded']['0.05']['psnr']['std']:.2f}/±{n50n['summary']['Unbounded']['0.05']['psnr']['std']:.2f}. Negative Δ at σ=0.01 (and n50 σ=0.02) SSIM favors No-loss. Full 20-test table in Supp. Table S2.", S_TNOTE),
    ]

    # ---- PAGE 6: Fig. 5 (multinoise revised) + Table VII (HMIR clean) + Table VIII (HMIR Gauss noise) ----
    t7 = [["HMIR-33M (Ep20, s42; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H (/1.099)", "H_μ", "max>0.95 (v/e)", "ws std"]]
    for ak, al in [("HMIR_IsupOnly", "No gate loss (0.00)"), ("HMIR_Unbounded", "Unbounded (0.05)"), ("HMIR_Bounded080", "Bounded 0.80 (0.08)")]:
        rv, re_ = hmir[ak]["val35"], hmir[ak]["eval15"]
        t7.append([al, f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f} / {rv['de76']:.2f}", f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f} / {re_['de76']:.2f}", f"{rv['pixel_ent']:.3f}", f"{rv['mean_branch_ent']:.3f}", f"{rv['pct_max_gt_095']:.2f}% / {re_['pct_max_gt_095']:.2f}%", f"{float(np.mean(rv['ws_std'])):.3f}"])
    t8 = [["Noise σ / Split", "No gate loss (P/S/L)", "Unbounded (P/S/L)", "Bounded 0.80 (P/S/L)", "B080 vs. Unbnd. (p_H)", "B080 vs. No-loss (p_H)"]]
    ht50 = {t["test"]: t for t in hm_n50["wilcoxon_holm"]}
    ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
    for sp_lbl, sm, hd in [("n=50", hm_n50["summary"], ht50), ("e15", hme15["summary"], ht15)]:
        for sv in ("0.0", "0.01", "0.03", "0.05"):
            fm = lambda a: f"{sm[a][sv]['psnr']:.2f} / {sm[a][sv]['ssim']:.3f} / {sm[a][sv]['lpips']:.3f}"
            tu = hd[f"B080 vs HMIR_Unbounded s={sv} SSIM"]
            ti = hd[f"B080 vs HMIR_IsupOnly s={sv} " + ("PSNR" if sv in ("0.0", "0.01") else "SSIM")]
            u_txt = f"{'B>U' if tu['diff']>0 else 'U>B'} S ({_fmt_p(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'})"
            i_lbl = "P" if sv in ("0.0", "0.01") else "S"
            i_txt = f"{'B>N' if ti['diff']>0 else 'N>B'} {i_lbl} ({_fmt_p(ti['p_holm'])}{'*' if ti['sig_005'] else ' ns'})"
            t8.append([f"σ={sv} ({sp_lbl})", fm("HMIR_IsupOnly"), fm("HMIR_Unbounded"), fm("HMIR_Bounded080"), u_txt, i_txt])
    p6_band = [
        fig_box("paper_figures/focused/fig_multinoise_revised.png",
                "Fig. 5. RH-2.9M (Epoch 30, 3-seed mean; shaded ±1 seed std for Bounded 0.80 vs. Unbounded) across Gaussian σ ∈ {0.01..0.08}. Blue stars: Bounded 0.80 > No-loss; grey stars: No-loss > Bounded 0.80 (σ=0.01/0.02 SSIM).",
                CONTENT_W, 1.90 * inch),
        Spacer(1, 3.0),
        Paragraph("TABLE VII: HybridMIRNet 32.56M (HMIR-33M) Clean Splits & Gate Statistics (Epoch 20, s42; val35 L_std=0.064)", S_TCAP),
        ieee_tbl(t7, [1.38*inch, 1.56*inch, 1.56*inch, 0.58*inch, 0.44*inch, 1.04*inch, 0.58*inch], bold_rows=[3], fs=5.8, vpad=1.28),
        Spacer(1, 3.0),
        Paragraph("TABLE VIII: HMIR-33M Multi-Sigma Gaussian Noise (n=50 & Untouched eval15 n=15; 24-Test Holm-Bonferroni)", S_TCAP),
        ieee_tbl(t8, [0.80*inch, 1.24*inch, 1.24*inch, 1.24*inch, 1.31*inch, 1.31*inch], bold_rows=[], fs=5.55, vpad=1.15),
        Paragraph("Heavy-noise reversal: Unbounded beats Bounded 0.80 at σ=0.03/0.05 on both splits (U>B*). Full 24-test table in Supp. Table S3.", S_TNOTE),
    ]

    # ---- PAGE 7: Fig. 6 (PG noise) + Fig. 7 (CAUSAL INTERVENTION!) + Table X & XI ----
    intv = cpg["intervention_eval15"]
    t10 = [["Model / Arm (eval15, σ=0.05)", "Learned", "Uniform", "Raw (1,0,0)", "Back. (0,1,0)", "Illum. (0,0,1)", "Spread"]]
    for lbl, src, ak in [
        ("HMIR-33M No gate loss", intv["hmir_ep20_s42"], "HMIR_IsupOnly"),
        ("HMIR-33M Bounded 0.80", intv["hmir_ep20_s42"], "HMIR_Bounded080"),
        ("HMIR-33M Unbounded", intv["hmir_ep20_s42"], "HMIR_Unbounded"),
        ("RH-2.9M No gate loss (s42)", intv["lrst_ep30_s42"], "IsupOnly"),
        ("RH-2.9M Bounded 0.80 (s42)", intv["lrst_ep30_s42"], "Bounded080"),
        ("RH-2.9M Unbounded (s42)", intv["lrst_ep30_s42"], "Unbounded"),
    ]:
        g = src[ak]["gauss_0.05"]
        singles = [g["force_raw"]["psnr"], g["force_backbone"]["psnr"], g["force_illum"]["psnr"]]
        t10.append([lbl, f"{g['natural']['psnr']:.2f}", f"{g['force_uniform']['psnr']:.2f}", f"{singles[0]:.2f}", f"{singles[1]:.2f}", f"{singles[2]:.2f}", f"{max(singles)-min(singles):.2f} dB"])

    t11 = [
        ["Architecture Control (15ep @ 128, 3 seeds)", "val35 (P / S / L)", "eval15 (P / S / L)", "Seed Spread", "vs. Full Hybrid (val35 LPIPS p_H)"],
        ["Backbone only (single stream)", "20.96 / 0.832 / 0.275", "19.26 / 0.780 / 0.288", "—", "8.15×10⁻¹⁰ * (34/35)"],
        ["Sequential (no adaptive fusion)", "20.37 / 0.822 / 0.250", "19.18 / 0.781 / 0.261", "2.19 dB range", "unstable baseline"],
        ["Full Hybrid (3-branch AFF)", "20.99 / 0.836 / 0.225", "19.23 / 0.789 / 0.244", "—", "— (reference)"],
        ["Curve-free + AFF", "21.23 / 0.837 / 0.234", "19.30 / 0.788 / 0.249", "±0.14 dB std", "1.27×10⁻³ * (26/35)"],
        ["Uniform 1/3 avg. fusion", "20.16 / 0.829 / 0.230", "18.60 / 0.784 / 0.251", "±0.56 dB std", "1.64×10⁻⁴ * (29/35)"],
        ["1×1 concat fusion", "19.95 / 0.826 / 0.237", "18.70 / 0.783 / 0.255", "±0.64 dB std", "1.15×10⁻⁸ * (34/35)"],
    ]
    p7_band = [
        fig_box("paper_figures/focused/fig_pg_noise_eval15.png",
                "Fig. 6. Realistic Poisson-Gaussian (shot + read) sensor noise on untouched eval15: (a) RH-2.9M (3-seed ± std) favors Bounded 0.80 over Unbounded across all regimes; (b) HMIR-33M (s42) replicates the reversal at PG-Med and PG-High (+0.52 dB).",
                CONTENT_W, 1.92 * inch),
        Spacer(1, 2.5),
        fig_box("paper_figures/focused/fig_causal_intervention.png",
                "Fig. 7. Causal forced-gate intervention on eval15 at σ=0.05 (forward hook overriding spatial gate logits). Hard-gated Unbounded keeps every individual branch strong (0.78 dB spread on HMIR-33M, 0.53 dB on RH-2.9M) and stays above Bounded/No-loss even under forced uniform gates, refuting the pure denoiser-routing hypothesis.",
                CONTENT_W, 2.02 * inch),
        Spacer(1, 2.5),
        Paragraph("TABLE X: Causal Forced-Gate Intervention (eval15, σ=0.05 PSNR [dB]; Spread = Unrounded Max − Min Single-Branch)", S_TCAP),
        ieee_tbl(t10, [1.80*inch, 0.76*inch, 0.76*inch, 0.92*inch, 0.96*inch, 0.96*inch, 0.98*inch], bold_rows=[3, 6], fs=5.7, vpad=1.15),
        Spacer(1, 2.5),
        Paragraph("TABLE XI: Controlled 15-Epoch Three-Seed Architectural Ablations (Pre-Fix Baseline; Holm-Bonferroni)", S_TCAP),
        ieee_tbl(t11, [1.96*inch, 1.24*inch, 1.24*inch, 0.96*inch, 1.74*inch], bold_rows=[3], fs=5.6, vpad=1.08),
        Paragraph("Full Hybrid vs. Backbone-only PSNR +0.04 dB (p_H=0.942, ns); beats Uniform 1/3 and 1×1 concat PSNR by +0.83/+1.04 dB (p_H≤1.04×10⁻⁴*). See Supp. Fig. S1.", S_TNOTE),
    ]

    # ---- PAGE 8: Fig. 8 (Qualitative) + Discussion + Conclusion + Ack + Refs [1..22] ----
    p8_band = [
        fig_box("paper_figures/focused/fig05_qualitative_clean.png",
                "Fig. 8. Zoomed qualitative comparisons on LOL eval15 (#146, #780) and zero-overlap LOL-v2 strict-14 (#00705): Raw Input, HMIR-33M, RH-2.9M, official Retinexformer (LOL-v1), and reference Ground Truth.",
                CONTENT_W, 2.52 * inch),
    ]

    hs = [(_measure_h(b, CONTENT_W) + 0.07 * inch) for b in (p2_band, p3_band, p4_band, p5_band, p6_band, p7_band, p8_band)]
    f_hdr = Frame(MARGIN_L, PAGE_H - MARGIN_T - HDR_H, CONTENT_W, HDR_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=3, id="hdr")
    f_p1l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0, id="p1l")
    f_p1r = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0, id="p1r")
    f_l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="l")
    f_r = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="r")

    doc = BaseDocTemplate(
        out_path, pagesize=A4,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title="Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement: When Bounded Entropy Helps—and When It Does Not",
        author="" if double_blind else "Vyom Dubey, Vijendra, and Gautam",
        subject="", keywords="", creator="",
        producer="" if double_blind else "ReportLab",
    )
    doc.addPageTemplates([
        PageTemplate("P1", [f_hdr, f_p1l, f_p1r], onPage=draw_p1_rule),
        _make_topwide_tpl("P2", hs[0], blank_page),
        _make_topwide_tpl("P3", hs[1], blank_page),
        _make_topwide_tpl("P4", hs[2], blank_page),
        _make_topwide_tpl("P5", hs[3], blank_page),
        _make_topwide_tpl("P6", hs[4], blank_page),
        _make_topwide_tpl("P7", hs[5], blank_page),
        _make_topwide_tpl("P8", hs[6], blank_page),
        PageTemplate("P9_EXTRA", [f_l, f_r], onPage=blank_page),
    ])

    story = []
    # ================== PAGE 1 ==================
    story.append(Paragraph("Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement:<br/>When Bounded Entropy Helps—and When It Does Not", S_TITLE))
    if double_blind:
        story.append(Paragraph("Anonymous Authors", S_AUTH))
        story.append(Paragraph("Double-blind review submission", S_AFF))
    else:
        story.append(Paragraph("Vyom Dubey, Vijendra, and Gautam", S_AUTH))
        story.append(Paragraph("Department of Computer Science and Engineering, IIIT Sonepat, Haryana, India | dubeyvyom26@gmail.com | https://github.com/devillikevd/sip1", S_AFF))
    story.append(FrameBreak())

    story.append(Paragraph(
        _sym("<b><i>Abstract</i>—Multi-stream low-light enhancement networks combine Retinex conditioning with deep restoration backbones via learned spatial fusion gates. "
             "When regularized with negative mutual information—an objective well known from clustering and mixture-of-experts routing to favor confident, balanced assignments—these gates collapse into near-binary switches, while unsupervised illumination maps flatten to scalars. "
             "We evaluate bounded target-entropy regularization against unbounded and unregularized baselines under uniform final-epoch rules across 15 three-seed Restormer-hybrid runs (2.89M params, Epoch 30) and a 32.56M CNN (Epoch 20), adding realistic Poisson-Gaussian noise and causal gate-intervention tests. "
             f"Target entropy <i>H</i><sub>t</sub>=0.80 drops near-one-hot saturation from 94.0%→0.00% and 87.3%→0.23%, winning {nb}/20 tests on <i>n</i>=50 and {eb}/20 on held-out <i>eval15</i> across all five Gaussian noise levels (and cutting heavy Poisson-Gaussian seed std to ±0.03 dB on the Transformer hybrid). "
             "However, clean PSNR varies by ≤0.1 dB, mild noise favors unregularized gates, and on the 32.56M CNN unbounded hard gating outperforms bounded entropy under heavy Gaussian and Poisson-Gaussian noise (+0.49 to +0.52 dB). "
             "Causal forced-gate interventions show hard gating induces training-time branch independence rather than pure denoiser routing, clarifying when gate saturation actually hurts versus helps.</b>"),
        S_ABS,
    ))
    story.append(Paragraph("<b><i>Index Terms</i>—Low-light enhancement, gate collapse, mutual information, entropy regularization, causal intervention.</b>", S_ABS))

    story.append(Paragraph("I. INTRODUCTION", S_H1))
    story.append(Paragraph(
        "Multi-stream low-light image enhancement (LLIE) architectures combine physical Retinex priors [1], [2] with deep restoration backbones [3], [4] to lift exposure while suppressing noise. "
        "Because auxiliary streams are typically supervised only indirectly via final reconstruction loss, two internal pathologies remain hidden behind competitive benchmark PSNR: auxiliary illumination maps flatten to nearly constant scalars, and adaptive fusion gates either stay nearly uniform or saturate into hard binary switches.",
        S_BODY,
    ))
    story.append(Paragraph(
        "Our initial gate diversity loss penalized negative mutual information between pixel location and branch selection. Consistent with prior results in discriminative clustering [5], [6] and mixture-of-experts (MoE) routing [7], [8], maximizing mutual information biases assignments toward confident, balanced one-hot switching. "
        "Even a small penalty weight (0.005) saturates 98.9% of pixels after prolonged training. This paper asks a focused empirical question: <i>when does preventing gate saturation actually improve restoration, and when does it hurt?</i>",
        S_BODY,
    ))
    story.append(Paragraph(
        "Rather than overclaiming universal gains from a new loss, we present a diagnostic study grounded in uniform final-epoch evaluation, MD5 leakage audits, realistic shot-and-read noise, and causal interventions. Our contributions are threefold:",
        S_BODY,
    ))
    story.append(Paragraph("• <b>Prior-art-grounded collapse analysis:</b> Connecting negative mutual-information gating to RIM [5], IMSAT [6], and MoE balancing [7], [8], we characterize its unique balanced one-hot optimum and verify optimum-manifold existence for bounded target-entropy objectives.", S_BUL))
    story.append(Paragraph("• <b>Controlled cross-architecture &amp; realistic-noise study:</b> Across 15 uniform-Epoch-30 runs on a 2.89M Restormer-hybrid, 3 Epoch-20 runs on a 32.56M CNN, Gaussian noise (σ=0.01–0.08), and Poisson-Gaussian shot+read noise, we show bounded entropy cuts saturation (94.0%→0.00%, 87.3%→0.23%) and stabilizes the compact Transformer hybrid under heavy noise while yielding mixed or reversed outcomes on clean/mild-noise inputs and the larger CNN.", S_BUL))
    story.append(Paragraph("• <b>Causal gate-intervention evidence:</b> Overriding spatial gate logits at inference refutes our initial correlational denoiser-routing explanation: hard gating keeps every individual branch standalone-robust (0.78 dB spread on the CNN vs. −5.95 dB single-branch collapse without gate loss), indicating a training-time branch-independence effect.", S_BUL))

    story.append(Paragraph("II. RELATED WORK", S_H1))
    story.append(Paragraph(
        "<i>Retinex &amp; Multi-Stream LLIE.</i> Retinex theory [1] and LIME [2] estimate illumination analytically, while RetinexNet [9], KinD [10], and URetinex-Net [11] learn decomposition or unfolding networks. Zero-DCE [12] and Zero-DCE++ [13] regress lightweight quadratic curves without multi-scale denoising. Modern backbones include MIRNet [3], MIRNet-v2 [14], Restormer [4], SNR-Net [15], Retinexformer [16], RetinexMamba [17], HVI-CIDNet [18], DarkIR [19], and CWNet [20]; generative baselines [21], [22] address unpaired enhancement.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Information-Theoretic &amp; Routing Regularizers.</i> Maximizing mutual information between inputs and discrete assignments—via marginal entropy minus conditional entropy—is classical in discriminative clustering (RIM [5], IMSAT [6]), where confident, balanced clusterings are desirable. Similarly, sparsely-gated MoE [7] and Switch Transformers [8] combine hard top-<i>k</i> routing with load-balancing penalties to prevent expert collapse. For continuous <i>image fusion</i>, however, confident one-hot switching can discard complementary features—yet, as our causal test reveals, it can also act as implicit branch-independence regularization.",
        S_BODY,
    ))

    story.append(Paragraph("III. METHOD AND COLLAPSE ANALYSIS", S_H1))
    story.append(Paragraph("<i>A. Dual Multi-Stream Architectures</i>", S_H2))
    story.append(Paragraph(
        _sym("Both networks share four-stage Retinex conditioning and three-branch adaptive feature fusion (AFF, Fig. 1): "
             "<b>HMIR-33M</b> (32,561,699 params; 32.21M Stage-2 MIRNet CNN [3], 74.3K Stage 1); and "
             "<b>RH-2.9M</b> (2,892,427 params, 11.3× smaller; 2.69M Stage-2 three-scale Restormer U-Net [4], 44.4K Stage 1, <i>dim</i>=48, blocks (2,3,4), heads (2,4,8)). "
             "Given <i>I</i> ∈ [0, 1]<sup>3×H×W</sup>, Stage 1 emits illumination <i>L</i> and eight quadratic curves, producing conditioned image <i>I<sub>il</sub></i> and 64-ch features <i>F<sub>il</sub></i>; Stage 2 restores <i>I<sub>il</sub></i> to (<i>I<sub>m</sub></i>, <i>F<sub>m</sub></i>); Stage 3 merges (<i>F<sub>o</sub></i>, <i>F<sub>m</sub></i>, <i>F<sub>il</sub></i>) via AFF softmax weights <i>W<sub>s</sub></i> ∈ [0, 1]<sup>3×H×W</sup> (Σ<sub>b</sub><i>W<sub>s,b</sub></i>=1); Stage 4 adds residual Δ<i>I</i> to <i>I<sub>m</sub></i>."),
        S_BODY,
    ))

    # ================== PAGE 2: FIG 1 + EQS + ANALYSIS 1 + IV. SETUP ==================
    story.append(NextPageTemplate("P2"))
    story.append(PageBreak())
    story.extend(p2_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Illumination Supervision and SNR Gate Prior</i>", S_H2))
    story.append(Paragraph(
        "Without explicit supervision, Stage 1 collapses <i>L</i> toward a near-constant scalar (<i>val35</i> std 0.0098). We add Retinex illumination supervision and an auxiliary curve anchor:",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq1_isup.png", 1, max_h=0.40 * inch))
    story.append(eq_img_row("paper_figures/focused/eq2_iaux_snr.png", 2, max_h=0.31 * inch))
    story.append(Paragraph("where <i>B</i><sub>9</sub> is a 9×9 reflect box blur (target detached) and <i>s</i> = <i>B</i><sub>5</sub>(<i>Y</i>)/(|<i>Y</i>−<i>B</i><sub>5</sub>(<i>Y</i>)|+10<sup>−3</sup>) supplies a local SNR prior to AFF.", S_BODY))

    story.append(Paragraph("<i>C. Negative-MI Gating and Bounded Entropy Objectives</i>", S_H2))
    story.append(Paragraph(
        "Our initial diversity loss <i>L</i><sub>gdiv</sub> = <i>E<sub>p</sub></i>[<i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)] − <i>H</i>(<i>μ<sub>W</sub></i>) is the negative mutual information of RIM [5]/IMSAT [6], where <i>μ<sub>W</sub></i> is the spatial-batch mean branch vector and <i>H</i> is Shannon entropy in nats (<i>W<sub>s</sub></i> clamped to [10<sup>−6</sup>, 1]). We compare it with bounded target-entropy <i>L</i><sub>btgd</sub> and per-pixel <i>L</i><sub>btgd,px</sub>:",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq3_btgd.png", 3, max_h=0.30 * inch))
    story.append(eq_img_row("paper_figures/focused/eq4_btgd_px.png", 4, max_h=0.30 * inch))

    story.append(analysis_box(
        "<b>Analysis 1 (Collapse Mechanism &amp; Optimum Manifold).</b> For <i>K</i>=3 softmax branches, recalling the classical negative-MI property [5], [6]:<br/>"
        "<i>(i) Unbounded optimum:</i> Since <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)≥0 (eq. iff one-hot) and <i>H</i>(<i>μ<sub>W</sub></i>)≤ln 3 (eq. iff <i>μ<sub>W</sub></i>=1/3 by Gibbs' inequality), <i>L</i><sub>gdiv</sub> attains its unique global minimum −ln 3 ≈ −1.099 strictly at 1/3-balanced one-hot gates (below 2-way 50/50 at −0.406 and uniform at 0.000), biasing optimization toward hard switching.<br/>"
        "<i>(ii) Bounded optimum &amp; existence:</i> For any target <i>H</i><sub>t</sub>∈[0, ln 3], both (<i>E<sub>p</sub></i>[<i>H</i>]−<i>H</i><sub>t</sub>)<sup>2</sup>≥0 and −<i>H</i>(<i>μ<sub>W</sub></i>)≥−ln 3 minimize at <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3, raising one-hot gates above the optimum (−0.796 at <i>H</i><sub>t</sub>=0.55; −0.459 at 0.80). By the Intermediate Value Theorem, there exists <i>p</i>*=(<i>a</i>,<i>b</i>,<i>b</i>) with <i>a</i>+2<i>b</i>=1 and <i>H</i>(<i>p</i>*)=<i>H</i><sub>t</sub>; cyclically permuting (<i>a</i>,<i>b</i>,<i>b</i>), (<i>b</i>,<i>a</i>,<i>b</i>), (<i>b</i>,<i>b</i>,<i>a</i>) over 3 equal pixel subsets achieves <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)=<i>H</i><sub>t</sub> ∀<i>p</i> and <i>μ<sub>W</sub></i>=1/3, so −ln 3 is genuinely attained for both <i>L</i><sub>btgd</sub> and <i>L</i><sub>btgd,px</sub>. □<br/>"
        "<i>Note:</i> Unlike mean-entropy <i>L</i><sub>btgd</sub> (which permits mixed high- and low-entropy pixels summing to <i>H</i><sub>t</sub>), per-pixel <i>L</i><sub>btgd,px</sub> penalizes every pixel directly. We make no distributional assumption (e.g., bimodal mixtures) and report empirical pixel-entropy histograms directly in Table IV."
    ))

    story.append(Paragraph("IV. EXPERIMENTAL SETUP AND PROTOCOLS", S_H1))
    story.append(Paragraph(
        "<i>Datasets &amp; MD5 Audit.</i> On <b>LOL-v1</b>, we split <i>our485</i> into 450 train / 35 validation (<i>val35</i>) and hold out <i>eval15</i>. MD5 auditing finds 86/100 <i>LOL-v2 Real</i> test pairs share exact files with <i>our485</i>, leaving <b>14 zero-overlap pairs (<i>strict-14</i>)</b>. Internally, <i>LOL-v2 Real</i> (689/100) and <i>LOL-v2 Synthetic</i> (900/100) have 0/100 overlap.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Controlled Recipes &amp; Weight Confound Disclosure.</i> All 15 <b>RH-2.9M</b> runs train 30 epochs @ 128×128 (bs=4×2, AdamW lr=3×10<sup>−4</sup>, cosine→10<sup>−6</sup>, 2ep warmup, FP16, seeds {42,123,456}) using <b>L1 (1.0) + 0.25(1−SSIM) + 0.10 <i>L</i><sub>color</sub> + 0.05 <i>L</i><sub>smooth</sub></b>, sharing <i>w</i><sub>isup</sub>=0.5, <i>w</i><sub>iaux</sub>=0.2, with gate weights <b><i>w</i><sub>gdiv</sub>=0.00 (No gate loss), 0.05 (Unbounded), and 0.08 (Bounded 0.55, 0.80, and Per-Pixel 0.55)</b>. <b>HMIR-33M</b> uses identical loss weights for 20 epochs @ 128×128 (bs=2×4, grad-ckpt, lr=2×10<sup>−4</sup>, s42). <i>Important caveat:</i> the gate weight differs between Unbounded (0.05) and Bounded (0.08), so a matched weight sweep remains open (Section VI).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Uniform Final-Epoch &amp; Statistical Unit.</i> All 15 RH-2.9M runs are evaluated at final <b>Epoch 30</b>, and all 3 HMIR-33M runs at final <b>Epoch 20</b> (identical to best). Pairwise comparisons use two-sided Wilcoxon signed-rank tests with family-wise Holm-Bonferroni correction (<i>p</i><sub>H</sub>) <b>across images</b> (3-seed mean per image). Because <i>n</i>=3 seeds is small, image-level <i>p</i><sub>H</sub> values do <i>not</i> imply seed-level significance; cross-seed ±std and per-seed numbers are reported explicitly.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Companion Supplement.</i> Per-seed breakdowns, full 20-/24-test tables, and the prolonged-training <i>LOL-v2 Synthetic</i> context (excluded here because its <i>w</i><sub>gdiv</sub>=0.005 checkpoints are 98.9% saturated) appear in <i>Paper_Focused_IEEE_supp.pdf</i> (Tables S1–S7, Figs. S1–S2).",
        S_BODY,
    ))

    # ================== PAGE 3: TABLE I (LOL-v1) + FIG 2 + V.A + TABLE II ==================
    story.append(NextPageTemplate("P3"))
    story.append(PageBreak())
    story.extend(p3_band)
    story.append(FrameBreak())

    story.append(Paragraph("V. EXPERIMENTAL RESULTS", S_H1))
    story.append(Paragraph("<i>A. LOL-v1 Benchmark Context &amp; Architecture Budget</i>", S_H2))
    story.append(Paragraph(
        f"Table I places our short-budget models directly alongside both same-split baselines and full-485 published leaders—with no omitted comparisons. "
        f"On the matched 450/35/15 split, RH-2.9M (30ep, 3-seed mean: {rh_b80['eval15_mean']['psnr']:.2f} dB / {rh_b80['eval15_mean']['ssim']:.4f} SSIM / {rh_b80['eval15_mean']['lpips']:.4f} LPIPS) outperforms 40ep Retinexformer [16] ({rf40['eval15']['standard']['psnr']:.2f} / {rf40['eval15']['standard']['ssim']:.4f} / {rf40['eval15']['standard']['lpips']:.4f}) and 40ep SNR-Net [15] ({sn40['eval15']['standard']['psnr']:.2f} / {sn40['eval15']['standard']['ssim']:.4f} / {sn40['eval15']['standard']['lpips']:.4f}) on all three metrics, while requiring 2.7× more GMACs than Retinexformer (42.75 vs. 15.57 @256²). "
        f"Against full-485 long-schedule models, RH-2.9M trails official Retinexformer ({rf_off['psnr']:.2f} / {rf_off['ssim']:.4f}) by 4.63 dB and ICCV'25 CWNet [20] (23.60 / 0.850) by 3.08 dB.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Why LOL-v2 Synthetic Is Moved to the Supplement.</i> Our strongest 3-seed <i>LOL-v2 Synthetic</i> model "
        f"({ema_p:.2f} dB standard / {ema_gp:.2f} dB GT-mean, 1×) was trained with unbounded <i>w</i><sub>gdiv</sub>=0.005 and audited at <b>98.91–98.95% saturation</b> (<i>H</i>=0.0059–0.0061). "
        "Presenting a saturated run as headline evidence would contradict a paper evaluating saturation fixes; we therefore report it solely in Supp. Table S4 (and note a 10ep post-hoc bounded fine-tune at lr=2×10<sup>−5</sup> moved <i>H</i> only 0.0058→0.0123 and saturation 98.96%→97.80%, leaving early-stage training as the practical regime).",
        S_BODY,
    ))
    story.append(FrameBreak())
    story.append(Paragraph("TABLE II: Stage-by-Stage Model Breakdown &amp; MD5 Split Audit", S_TCAP))
    t2 = [
        ["Component / Split", "HMIR-33M", "RH-2.9M", "Ratio / Audit"],
        ["Stage 1 (Illum. + 8 curves)", "74,317", "44,417", "1.67× smaller"],
        ["Stage 2 (Denoising backbone)", "32,212,944", "2,692,484", "11.96× smaller"],
        ["Stage 3 (AFF + SNR fusion)", "198,723", "112,563", "1.77× smaller"],
        ["Stage 4 (Refinement head)", "75,715", "42,963", "1.76× smaller"],
        ["Total Parameters", "32,561,699", "2,892,427", "11.26× smaller"],
        ["Compute @ 256² (GMACs)", "—", "42.75", "2.7× vs. Retinexf."],
        ["Compute @ 600×400 (GMACs)", "508.3", "156.6", "3.25× lower"],
        ["LOL-v1 (our485 / eval15)", "450 tr / 35 val", "15 test", "0/15 MD5 overlap"],
        ["LOL-v2 Real vs. our485", "86/100 overlap", "strict-14", "14 zero-overlap"],
        ["LOL-v2 Real (internal)", "689 train", "100 test", "0/100 MD5 overlap"],
        ["LOL-v2 Syn (internal)", "850 tr / 50 val", "100 test", "0/100 MD5 overlap"],
    ]
    story.append(ieee_tbl(t2, [1.32*inch, 0.72*inch, 0.72*inch, 0.70*inch], bold_rows=[5, 9], fs=5.4, vpad=1.45))
    story.append(Paragraph("Exact module counts measured directly from instantiated networks. Internal LOL-v2 splits have zero exact MD5 input/GT overlap; LOL-v1→LOL-v2 Real shares 86/100 pairs.", S_TNOTE))
    story.append(Paragraph(
        "<i>Summary of the Diagnostic Tension (Fig. 2).</i> Across both architectures, unbounded negative-MI gating produces severe saturation (94.0% on RH-2.9M, 87.3% on HMIR-33M), whereas <i>H</i><sub>t</sub>=0.80 removes saturation (0.00%, 0.23%). Yet clean accuracy barely shifts (<i>val35</i> PSNR within 0.06 dB on RH-2.9M; 0.21 dB on HMIR-33M). The remaining sections test when eliminating saturation helps—and when it unexpectedly backfires.",
        S_BODY,
    ))

    # ================== PAGE 4: TABLE III + FIG 3 + V.B + TABLE IV ==================
    story.append(NextPageTemplate("P4"))
    story.append(PageBreak())
    story.extend(p4_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Gate-Collapse Diagnosis &amp; Uniform Epoch-30 Control</i>", S_H2))
    story.append(Paragraph(
        f"Table III and Figs. 3–4 evaluate Analysis 1 at uniform final Epoch 30. Every seed of unbounded <i>L</i><sub>gdiv</sub> (<i>w</i><sub>gdiv</sub>=0.05) collapses to near-binary switching (<b><i>H</i>={hr('Unbounded')}</b>, max&gt;0.95={sr('Unbounded')}), reducing mean SSIM (−0.0067 <i>val35</i>, −0.0058 <i>eval15</i>) and raising LPIPS (+0.0090/+0.0070) relative to no gate loss. Conversely, leaving gates unregularized stays nearly uniform on every seed (<b><i>H</i>={hr('IsupOnly')}</b>, 0.00% sat, <i>ws</i> std 0.016).",
        S_BODY,
    ))
    story.append(Paragraph(
        f"Bounded <i>L</i><sub>btgd</sub> tracks <i>H</i><sub>t</sub> accurately across seeds (Mean 0.55: <b>{hr('Bounded055')}</b>; Mean 0.80: <b>{hr('Bounded080')}</b>, <i>H<sub>μ</sub></i>=1.098). Empirically (Table IV(a)), Mean 0.55 places 16.6% of pixels at <i>H</i>&lt;0.05 and 24.2% below <i>H</i>=0.23, whereas Mean 0.80 eliminates near-one-hot pixels (0.00%) and Per-Pixel 0.55 concentrates 98.0% inside [0.23, 0.80) at a −0.11 dB clean <i>val35</i> trade-off. Clean PSNR across all five arms differs by at most 0.17 dB (<i>val35</i>) and 0.09 dB (<i>eval15</i>).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Illumination Supervision Caveat (Table IV(b)).</i> Supervising <i>L</i> against a non-flat target naturally raises <i>L</i><sub>std</sub> (0.0004→0.0681); this does not by itself prove broad utility. In our single-seed 20ep probe (s42), adding illumination supervision improved PSNR (+0.26 dB) and LPIPS (−0.0128) while slightly lowering SSIM (−0.0009). Multi-seed verification of illumination supervision remains future work.",
        S_BODY,
    ))
    story.append(FrameBreak())
    ep30b = gb["lrst_val35_3seed_ep30"]
    t_bins = [["Arm (Ep30, 8.4M px/s)", "H<.05", "H<.23", "[.23,.55)", "[.55,.80)", "[.80,1)", "≥1.00"]]
    for bk, bl in [("IsupOnly", "No gate loss"), ("Unbounded", "Unbounded"), ("Mean055", "Mean 0.55"), ("Mean080", "Mean 0.80"), ("PerPixel055", "Per-Px 0.55")]:
        b = ep30b[bk]
        t_bins.append([bl, f"{b['pct_H_lt_005']:.1f}%", f"{b['pct_H_lt_023']:.1f}%", f"{b['pct_H_023_055']:.1f}%", f"{b['pct_H_055_080']:.1f}%", f"{b['pct_H_080_100']:.1f}%", f"{b['pct_H_ge_100']:.1f}%"])
    story.append(Paragraph("TABLE IV: (a) Ep30 val35 Entropy Bins &amp; (b) 20ep Single-Term Probe", S_TCAP))
    story.append(ieee_tbl(t_bins, [0.92*inch, 0.42*inch, 0.42*inch, 0.46*inch, 0.46*inch, 0.42*inch, 0.36*inch], bold_rows=[3, 4, 5], fs=5.2, vpad=1.3))
    t_cf = [["20ep RH-2.9M Single-Term (s42)", "val35 P / S / L", "L_std", "H (nats)", "max>.95"]]
    for ck, cl_lbl in [("CF_0_Base", "0: Base (no extra terms)"), ("CF_1_IsupOnly", "1: +Illum. sup. (L_isup, L_iaux)"), ("CF_2_SNR_AttnOnly", "2: +SNR attn. only"), ("CF_3_GDivOnly", "3: +Unbounded L_gdiv*"), ("CF_4_Full", "4: All terms combined*")]:
        cv = cf[ck]
        t_cf.append([cl_lbl, f"{cv['psnr']:.2f} / {cv['ssim']:.4f} / {cv['lpips']:.4f}", f"{cv['L_std']:.4f}", f"{cv['pixel_ent']:.3f}", f"{cv['pct_max_gt_095']:.1f}%"])
    story.append(Spacer(1, 3.5))
    story.append(ieee_tbl(t_cf, [1.22*inch, 0.96*inch, 0.42*inch, 0.44*inch, 0.42*inch], bold_rows=[2], fs=5.15, vpad=1.3))
    story.append(Paragraph("*Single-seed s42 probe used a milder L_gdiv weight than Table III (H=0.85/1.095 vs. 0.034 at w_gdiv=0.05). Table IV(a) reports observed pixel distributions without assuming a bimodal mixture.", S_TNOTE))

    # ================== PAGE 5: FIG 4 + TABLE V + V.C + TABLE VI ==================
    story.append(NextPageTemplate("P5"))
    story.append(PageBreak())
    story.extend(p5_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>C. Additive Gaussian Noise: eval15 &amp; n=50</i>", S_H2))
    story.append(Paragraph(
        _sym("Because pooled <i>n</i>=50 contains <i>val35</i>, Table V and Fig. 5 report <b>untouched <i>eval15</i> (<i>n</i>=15)</b> separately across all five Gaussian levels σ ∈ {0.01, 0.02, 0.03, 0.05, 0.08}. "
             f"Across all five σ on <i>eval15</i>, {eb+er}/20 image-level Holm-Bonferroni tests survive: <b>{eb} favor Bounded 0.80</b> (all σ=0.05/0.08 PSNR/SSIM plus σ=0.01–0.03 SSIM vs. Unbounded; e.g., σ=0.05: +0.491 dB vs. Unbounded, <i>p</i><sub>H</sub>=3.05×10<sup>−3</sup>; +0.251 dB vs. No-loss, <i>p</i><sub>H</sub>=0.048, 14/15; SSIM 15/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>), while <b>{er} favors No-loss</b> (σ=0.01 SSIM: −0.0074, 0/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>). "
             f"On pooled <i>n</i>=50, {nb+nr}/20 survive: <b>{nb} favor Bounded 0.80</b> and <b>{nr} favor No-loss</b> (σ=0.01 &amp; 0.02 SSIM)."),
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Cross-seed caveat.</i> Although Bounded 0.80 achieves the lowest seed std at σ=0.05 (±0.21 dB <i>eval15</i>, ±0.23 dB <i>n</i>=50), its +0.25/+0.30 dB gain over No-loss remains smaller than No-loss's own seed std (±0.36/±0.38 dB; overlapping <i>eval15</i> seeds [13.92–14.33] vs. [13.46–14.13] dB). Gains are therefore consistent across <i>images</i> at σ≥0.05, but modest relative to training-seed noise.",
        S_BODY,
    ))
    story.append(FrameBreak())
    t_s05 = [["Arm (Ep30, 3s; sat%)", "e15 P±std", "e15 S / L / ΔE", "n50 P±std", "n50 S / L"]]
    for ak, al in [("IsupOnly", "No-loss (0.0%)"), ("Unbounded", "Unbnd. (94.0%)"), ("Bounded055", "Mean 0.55 (24.2%)"), ("Bounded080", "Mean 0.80 (0.0%)"), ("PerPixel055", "Per-Px 0.55 (0.03%)")]:
        de = e15n["summary"][ak]["0.05"]
        dn = n50n["summary"][ak]["0.05"]
        t_s05.append([al, f"{de['psnr']['mean']:.2f}±{de['psnr']['std']:.2f}", f"{de['ssim']['mean']:.4f}/{de['lpips']['mean']:.3f}/{de['de76']['mean']:.2f}", f"{dn['psnr']['mean']:.2f}±{dn['psnr']['std']:.2f}", f"{dn['ssim']['mean']:.4f}/{dn['lpips']['mean']:.3f}"])
    story.append(Paragraph("TABLE VI: All-5-Arm Heavy-Noise Snapshot at σ=0.05 (RH-2.9M Ep30, 3 Seeds)", S_TCAP))
    story.append(ieee_tbl(t_s05, [0.95*inch, 0.62*inch, 0.81*inch, 0.60*inch, 0.48*inch], bold_rows=[4], fs=5.15, vpad=1.35))
    story.append(Paragraph("Per-seed eval15 σ=0.05 PSNR [s42,s123,s456]: No-loss [13.46,14.13,14.03]; Unbnd [14.07,13.41,13.41]; Mean 0.55 [13.97,14.74,13.74]; Mean 0.80 [14.33,14.11,13.92]; Per-Px 0.55 [13.78,13.34,14.29].", S_TNOTE))
    story.append(Paragraph(
        f"<i>All-Five-Arm Trade-Offs.</i> Mean 0.55 slightly edges Mean 0.80 on mean PSNR at σ=0.05 (14.15 vs. 14.12 dB <i>eval15</i>; 13.842 vs. 13.836 dB <i>n</i>=50) but keeps 24.2% saturation, a <b>{std_ratio:.1f}× larger seed std</b> (<b>{var_ratio:.1f}× larger variance</b>: ±0.53 vs. ±0.21 dB <i>eval15</i>). Per-Px 0.55 removes saturation (0.03%) but drops −0.32 dB below Mean 0.80 (13.80 vs. 14.12 dB). Mean 0.80 thus balances low saturation with tight cross-seed stability—though not the highest single-seed peak (14.74 dB, Mean 0.55 s123).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Mild-Noise Pattern.</i> At σ=0.01, unregularized averaging slightly smooths weak noise, beating Mean 0.80 on SSIM (−0.0074 <i>eval15</i>, 0/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>).",
        S_BODY,
    ))

    # ================== PAGE 6: FIG 5 + TABLES VII & VIII + V.D + TABLE IX ==================
    story.append(NextPageTemplate("P6"))
    story.append(PageBreak())
    story.extend(p6_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>D. 32.56M CNN &amp; Realistic Poisson-Gaussian Noise</i>", S_H2))
    story.append(Paragraph(
        "Tables VII–VIII replicate three arms on 32.56M HMIR-33M CNN (Epoch 20, s42). Unbounded gating collapses <b>87.31% (<i>val35</i>) / 88.59% (<i>eval15</i>)</b> of pixels (<i>H</i>=0.071); Bounded 0.80 cuts saturation to <b>0.23% / 0.07%</b> (<i>H</i>=0.904). Yet on clean <i>val35</i>, No-gate-loss beats Bounded 0.80 on SSIM (0.8464 vs. 0.8448) and LPIPS (0.2095 vs. 0.2168), and on σ=0.01 LPIPS (<i>n</i>=50: 0.342 vs. 0.351, <i>p</i><sub>H</sub>=1.60×10<sup>−3</sup>*).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<b>Heavy-noise reversal replicates on realistic noise (Table IX &amp; Fig. 6).</b> Under additive Gaussian σ=0.05 (Table VIII), Unbounded beats Bounded 0.80 by +0.49 dB (<i>eval15</i>: 16.88 vs. 16.39, 0/15 SSIM, <i>p</i><sub>H</sub>=1.46×10<sup>−3</sup>). Adding realistic heteroscedastic Poisson-Gaussian noise <i>y</i> = clip(Poisson(<i>x</i>/<i>a</i>)·<i>a</i> + N(0,<i>b</i>²), 0, 1) confirms the exact same architecture split: on <b>RH-2.9M</b> (3 seeds), Bounded 0.80 beats Unbounded across all three regimes (PG-High: <b>15.07±0.03 vs. 14.66±0.30 dB</b>, 13/15, <i>p</i><sub>H</sub>=0.014*; SSIM/LPIPS 15/15, <i>p</i><sub>H</sub>=1.10×10<sup>−3</sup>*), with 19× tighter seed std than No-loss (±0.03 vs. ±0.56 dB). On <b>HMIR-33M</b> (s42), Unbounded again <i>reverses</i> to beat Bounded 0.80 at PG-Med and PG-High (+0.52 dB PSNR, 0/15 SSIM <i>p</i><sub>H</sub>=1.10×10<sup>−3</sup>*, 0/15 LPIPS <i>p</i><sub>H</sub>=9.80×10<sup>−3</sup>*).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Measured Stage-2 branch mass (val35, clean→σ=0.05).</i> On RH-2.9M, Stage-2 mass shifts 0.30→0.35 (No-loss), 0.31→0.29 (Unbounded), and 0.33→0.33 (Bounded 0.80). On HMIR-33M, Unbounded surges 0.390→0.471 (+0.082) while Bounded 0.80 (0.359→0.264) and No-loss (0.347→0.264) drop. While tempting to interpret as denoiser routing, Section V-E tests this causally.",
        S_BODY,
    ))
    story.append(FrameBreak())
    lpg = cpg["lrst_ep30_pg_eval15"]["summary"]
    hpg = cpg["hmir_ep20_pg_eval15"]["summary"]
    lpt = {t["test"]: t for t in cpg["lrst_ep30_pg_eval15"]["wilcoxon_holm_18"]}
    hpt = {t["test"]: t for t in cpg["hmir_ep20_pg_eval15"]["wilcoxon_holm_18"]}
    t9 = [["Model / PG Regime", "No-loss (P/S)", "Unbnd. (P/S)", "B080 (P/S)", "B080 vs. Unbnd. (p_H)"]]
    for rk, rl in [("PG_low", "Low"), ("PG_med", "Med"), ("PG_high", "High")]:
        tu = lpt[f"B080 vs Unbounded {rk} SSIM"]
        t9.append([f"RH-2.9M {rl}", f"{lpg['IsupOnly'][rk]['psnr']:.2f}/{lpg['IsupOnly'][rk]['ssim']:.3f}", f"{lpg['Unbounded'][rk]['psnr']:.2f}/{lpg['Unbounded'][rk]['ssim']:.3f}", f"{lpg['Bounded080'][rk]['psnr']:.2f}/{lpg['Bounded080'][rk]['ssim']:.3f}", f"B>U S ({_fmt_p(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'})"])
    for rk, rl in [("PG_low", "Low"), ("PG_med", "Med"), ("PG_high", "High")]:
        tu = hpt[f"B080 vs HMIR_Unbounded {rk} SSIM"]
        dir_ = "B>U" if tu["diff"] > 0 else "U>B"
        t9.append([f"HMIR-33M {rl}", f"{hpg['HMIR_IsupOnly'][rk]['psnr']:.2f}/{hpg['HMIR_IsupOnly'][rk]['ssim']:.3f}", f"{hpg['HMIR_Unbounded'][rk]['psnr']:.2f}/{hpg['HMIR_Unbounded'][rk]['ssim']:.3f}", f"{hpg['HMIR_Bounded080'][rk]['psnr']:.2f}/{hpg['HMIR_Bounded080'][rk]['ssim']:.3f}", f"{dir_} S ({_fmt_p(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'})"])
    story.append(Paragraph("TABLE IX: Realistic Poisson-Gaussian Noise (eval15; 18-Test Holm)", S_TCAP))
    story.append(ieee_tbl(t9, [0.80*inch, 0.62*inch, 0.62*inch, 0.62*inch, 0.80*inch], bold_rows=[3, 6], fs=5.05, vpad=1.35))
    story.append(Paragraph("Low: (a=.002, b=.008); Med: (a=.008, b=.015); High: (a=.020, b=.025). RH-2.9M PG-High seed std: No-loss ±0.56, Unbnd ±0.30, Mean 0.55 ±0.42 (15.28 dB), B080 ±0.03 (15.07 dB), Per-Px 0.55 ±0.41 (14.92 dB). Full 18-test tables saved in Results/causal_gate_and_pg_noise.json.", S_TNOTE))
    story.append(Paragraph(
        "<i>Consistency Across Noise Physics.</i> Notice how the cross-backbone split holds identically under both synthetic Gaussian and heteroscedastic shot+read noise: bounded entropy stabilizes RH-2.9M (beating Unbounded on SSIM/LPIPS at all three PG levels, 15/15 images), whereas Unbounded dominates the 32.56M CNN under strong noise (PG-Med &amp; PG-High). Note that RH-2.9M Mean 0.55 again achieves a slightly higher PG-High mean (15.28 dB) with 14× higher seed std (±0.42 vs. ±0.03 dB).",
        S_BODY,
    ))

    # ================== PAGE 7: FIG 6 (PG) + FIG 7 (CAUSAL INTV) + TABLES X & XI ==================
    story.append(NextPageTemplate("P7"))
    story.append(PageBreak())
    story.extend(p7_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>E. Causal Gate Intervention Refutes Denoiser-Routing Claim</i>", S_H2))
    story.append(Paragraph(
        "Because HMIR-33M Unbounded shifted Stage-2 mass from 0.39→0.47 under heavy noise, it was tempting to attribute its +0.49 dB lead purely to routing noisy pixels into the 32.21M denoiser. Table X and Fig. 7 test that claim causally by hooking the spatial-gate layer and forcing fixed weights at inference on <i>eval15</i> (σ=0.05). <b>The routing hypothesis is refuted:</b> "
        "(1) forcing HMIR-33M Unbounded to <i>uniform</i> (1/3,1/3,1/3) weights yields <b>16.63 dB</b>—only −0.25 dB below its learned gate and still +0.39 dB above both Bounded 0.80 and No-gate-loss (16.24 dB); "
        "(2) forcing <i>pure backbone</i> (0,1,0) actually performs <i>worse</i> than pure raw (16.49 vs. 16.88 dB).",
        S_BODY,
    ))
    story.append(FrameBreak())
    story.append(Paragraph("<i>Training-Time Branch Independence &amp; Architectural Controls</i>", S_H2))
    story.append(Paragraph(
        "Across <i>both</i> backbones, the causal pattern is monotonic in gate sharpness: <b>single-branch spread</b> at σ=0.05 falls from <b>4.99 dB</b> (No-loss: 10.27–15.26, a −5.95 dB collapse on pure backbone!) → <b>3.70 dB</b> (Bounded 0.80) → <b>0.78 dB</b> (Unbounded) on HMIR-33M, and from <b>2.45 dB</b> → <b>1.13 dB</b> → <b>0.53 dB</b> on RH-2.9M. Hard one-hot gating forces each individual branch to become standalone-predictive during training, reducing fragile co-adaptation.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Why Multi-Stream Fusion If PSNR Ties Backbone-Only?</i> In Table XI, Full Hybrid ties single-stream backbone-only on PSNR (+0.04 dB, <i>p</i><sub>H</sub>=0.942, ns) but lowers LPIPS substantially (0.275→0.225, 34/35, <i>p</i><sub>H</sub>=8.15×10<sup>−10</sup>*), raises <i>eval15</i> SSIM (0.780→0.789), and beats uniform 1/3 and 1×1 concat by +0.83/+1.04 dB. Its measured benefit is perceptual/structural quality rather than raw PSNR.",
        S_BODY,
    ))

    # ================== PAGE 8: FIG 8 + DISCUSSION + CONCLUSION + ACK + REFS [1..22] ==================
    story.append(NextPageTemplate("P8"))
    story.append(PageBreak())
    story.extend(p8_band)
    story.append(FrameBreak())

    story.append(Paragraph("VI. DISCUSSION AND LIMITATIONS", S_H1))
    story.append(Paragraph(
        "<b>Takeaway: When Fixing Gate Collapse Helps—and Hurts.</b> Our evidence does <i>not</i> support the blanket rule that gate saturation is always harmful. "
        "On the compact Transformer hybrid (RH-2.9M), bounded entropy (<i>H</i><sub>t</sub>=0.80) eliminates saturation, lowers cross-seed variance sharply under heavy Gaussian (±0.21 vs. ±0.36 dB) and Poisson-Gaussian (±0.03 vs. ±0.56 dB) noise, and wins image-level tests over Unbounded across σ=0.05–0.08 and PG-Low/Med/High. "
        "On the 32.56M CNN (HMIR-33M), however, Unbounded hard gating wins heavy Gaussian (+0.49 dB) and PG-High (+0.52 dB) noise—not via inference-time denoiser routing, but via training-time branch independence (Fig. 7). "
        "A natural follow-up is <i>noise-aware or branch-dropout regularization</i> that retains standalone branch robustness without forcing near-binary switching on clean pixels.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<b>Limitations.</b> (1) <i>Unmatched gate weights:</i> Unbounded used <i>w</i><sub>gdiv</sub>=0.05 while Bounded used 0.08; a matched sweep across multiple weights and 3–4 <i>H</i><sub>t</sub> values is needed to remove this confound. "
        "(2) <i>Single-seed CNN &amp; illumination probe:</i> HMIR-33M and the Table IV(b) single-term probe used one seed (s42); multi-seed CNN replication is needed to confirm seed-level significance of the reversal. "
        "(3) <i>Modest effect sizes &amp; statistical unit:</i> Wilcoxon tests pair images (3-seed means), not seeds (<i>n</i>=3); clean PSNR shifts are ≤0.1 dB, and RH-2.9M's +0.25 dB σ=0.05 gain is smaller than No-loss seed std (±0.36 dB). "
        "(4) <i>No real-camera noisy test set:</i> Poisson-Gaussian improves realism over Gaussian but remains synthetic; real raw-noisy benchmarks (e.g., SID) are untested. "
        "(5) <i>Short-budget LOL-v1 &amp; compute:</i> RH-2.9M trails full-485 Retinexformer/CWNet (Table I) and uses 2.7× more GMACs than Retinexformer. "
        "(6) <i>Prolonged-training saturation:</i> our <i>LOL-v2 Synthetic</i> context (Supp. Table S4) remains 98.9% saturated; retraining overlap-free <i>LOL-v2 Real</i> (689 pairs) and <i>Synthetic</i> with bounded entropy is ongoing.",
        S_BODY,
    ))

    story.append(Paragraph("VII. CONCLUSION", S_H1))
    story.append(Paragraph(
        "Connecting negative mutual-information gating to RIM, IMSAT, and MoE routing, we audited illumination and fusion-gate collapse under uniform final-epoch protocols, realistic Poisson-Gaussian noise, and causal forced-gate interventions. "
        "Bounded target-entropy regularization (<i>H</i><sub>t</sub>=0.80) removes saturation (94.0%→0.00% on RH-2.9M; 87.3%→0.23% on HMIR-33M) and stabilizes the compact Transformer hybrid under heavy Gaussian and shot+read noise. "
        "Equally important, clean and mild-noise gains are absent or reversed, and unbounded hard gating outperforms bounded entropy on the 32.56M CNN under heavy noise because it acts as training-time branch-independence regularization—refuting our earlier denoiser-routing claim. Future work should separate branch-dropout robustness from gate-entropy control across matched weight sweeps and multi-seed CNN runs.",
        S_BODY,
    ))

    story.append(Paragraph("ACKNOWLEDGMENT &amp; AI TOOL DISCLOSURE", S_H1))
    ai = "<b>Use of AI Tools.</b> <i>Google Gemini / Antigravity</i> assisted with prose editing, PDF/LaTeX formatting, and evaluation/plotting scripts. <i>Anthropic Claude</i> provided simulated peer-review critique of earlier drafts. All experiments, code, equations, and claims were verified by the authors."
    story.append(Paragraph(ai if double_blind else "<b>Acknowledgment.</b> Compute was provided by CSE Dept., IIIT Sonepat, India. " + ai, S_BODY))

    story.append(FrameBreak())
    story.append(Paragraph("REFERENCES", S_H1))
    refs = [
        '[1] E. H. Land, "The Retinex theory of color vision," <i>Sci. Am.</i>, 237(6):108–129, 1977.',
        '[2] X. Guo et al., "LIME: Low-light image enhancement via illumination map estimation," <i>IEEE TIP</i>, 26(2):982–993, 2017.',
        '[3] S. W. Zamir et al., "Learning enriched features for real image restoration and enhancement," <i>ECCV</i>, 2020.',
        '[4] S. W. Zamir et al., "Restormer: Efficient Transformer for high-resolution image restoration," <i>CVPR</i>, 2022.',
        '[5] A. Krause, P. Perona, and R. G. Gomes, "Discriminative clustering by regularized information maximization," <i>NIPS</i>, 23:775–783, 2010.',
        '[6] W. Hu et al., "Learning discrete representations via information maximizing self-augmented training," <i>ICML</i>, PMLR 70:1558–1567, 2017.',
        '[7] N. Shazeer et al., "Outrageously large neural networks: The sparsely-gated mixture-of-experts layer," <i>ICLR</i>, 2017.',
        '[8] W. Fedus, B. Zoph, and N. Shazeer, "Switch Transformers: Scaling to trillion parameter models with simple and efficient sparsity," <i>JMLR</i>, 23(120):1–39, 2022.',
        '[9] C. Wei et al., "Deep Retinex decomposition for low-light enhancement," <i>BMVC</i>, 2018.',
        '[10] Y. Zhang et al., "Kindling the darkness: A practical low-light image enhancer," <i>ACM MM</i>, 2019.',
        '[11] W. Wu et al., "URetinex-Net: Retinex-based deep unfolding network," <i>CVPR</i>, 2022.',
        '[12] C. Guo et al., "Zero-reference deep curve estimation for low-light image enhancement," <i>CVPR</i>, 2020.',
        '[13] C. Li et al., "Learning to enhance low-light image via zero-reference deep curve estimation," <i>IEEE TPAMI</i>, 44(8):4225–4238, 2022.',
        '[14] S. W. Zamir et al., "Learning enriched features for fast image restoration," <i>IEEE TPAMI</i>, 45(2):1934–1948, 2023.',
        '[15] X. Xu et al., "SNR-aware low-light image enhancement," <i>CVPR</i>, 2022.',
        '[16] Y. Cai et al., "Retinexformer: One-stage Retinex-based Transformer," <i>ICCV</i>, 2023.',
        '[17] J. Bai et al., "RetinexMamba: Retinex-based Mamba for low-light enhancement," <i>arXiv:2405.03349</i>, 2024.',
        '[18] Q. Yan et al., "HVI: A new color space for low-light image enhancement," <i>CVPR</i>, 2025.',
        '[19] D. Feijoo et al., "DarkIR: Robust low-light image restoration," <i>CVPR</i>, 2025.',
        '[20] T. Zhang et al., "CWNet: Causal wavelet network for low-light image enhancement," <i>ICCV</i>, 2025.',
        '[21] Y. Jiang et al., "EnlightenGAN: Deep light enhancement without paired supervision," <i>IEEE TIP</i>, 30:2340–2349, 2021.',
        '[22] J. Hou et al., "Global structure-aware diffusion process for low-light enhancement," <i>NeurIPS</i>, 2023.',
    ]
    for r in refs:
        story.append(Paragraph(r, S_REF))

    doc.build(story)
    print(f"Built {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | pages={doc.page} | double_blind={double_blind}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Paper_FINAL_IEEE.pdf")
    ap.add_argument("--double-blind", action="store_true")
    args = ap.parse_args()
    build(args.out, args.double_blind)
