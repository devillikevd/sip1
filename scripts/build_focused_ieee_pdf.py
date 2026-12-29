"""Build Paper_Focused_IEEE.pdf: Complete 8-Page Focused IEEE Conference Diagnostic Study.

Fits comfortably within a 10-page IEEE conference limit with ZERO unrelated sprawl.
- Clean A4 IEEE conference style (no custom running headers, rules, or page numbers).
- 400-DPI Computer-Modern LaTeX equations (1)-(4) + complete Proof of Proposition 1.
- 7 large print-readable figures (Fig. 1-7) & 8 dynamic JSON-loaded tables (Tables I-VIII):
    * Table I   : Unified 256x256 GMACs & LOL-v2 Syn supporting context (w_gdiv disclosed)
    * Table II  : 15-run 3-seed gate-entropy control summary on L_RST (2.89M)
    * Table III : Complete 15-run per-seed breakdown (full transparency)
    * Table IV  : n=50 multi-sigma Gaussian noise Holm-Bonferroni Wilcoxon (L_RST, 20 tests)
    * Table V   : Cross-architecture 32.56M HybridMIRNet CNN + n=50 Wilcoxon (honest reversal)
    * Table VI  : LOL-v2 Syn gate-saturation audit + direct L_btgd vs w_gdiv=0.005 A/B
    * Table VII : 15ep 3-seed architectural controls (B-G) + Holm-Bonferroni
    * Table VIII: Exact reproducible architecture & training specs
- Named AI disclosure (Gemini/Antigravity + Claude), scrubbed double-blind metadata.
"""
import argparse
import hashlib
import json
import os

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab.rl_config as _rlc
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
    ("Helvetica", "arial.ttf"),
]:
    pdfmetrics.registerFont(TTFont(alias, os.path.join(_FONTS_DIR, fn)))
pdfmetrics.registerFontFamily(
    "Times-Roman",
    normal="Times-Roman",
    bold="Times-Bold",
    italic="Times-Italic",
    boldItalic="Times-BoldItalic",
)
pdfmetrics.registerFont(TTFont("MathSym", os.path.join(_FONTS_DIR, "seguisym.ttf")))
_rlc.canvas_basefontname = "Times-Roman"

PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 0.625 * inch
MARGIN_T = 0.72 * inch
MARGIN_B = 0.78 * inch
GUTTER = 0.20 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R
COL_W = (CONTENT_W - GUTTER) / 2.0
FULL_H = PAGE_H - MARGIN_T - MARGIN_B
BAND_GAP = 0.14 * inch

NAVY = colors.HexColor("#0F294A")
SLATE = colors.HexColor("#F1F5F9")
ZEBRA = colors.HexColor("#F8FAFC")
INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#475569")

S_TITLE = ParagraphStyle("Title", fontName="Times-Bold", fontSize=15.6, leading=18.4, alignment=TA_CENTER, textColor=INK, spaceAfter=4)
S_AUTH = ParagraphStyle("Auth", fontName="Times-Roman", fontSize=10.2, leading=12.4, alignment=TA_CENTER, textColor=INK, spaceAfter=2)
S_AFF = ParagraphStyle("Aff", fontName="Times-Italic", fontSize=8.3, leading=10.1, alignment=TA_CENTER, textColor=MUTED, spaceAfter=2)
S_ABS = ParagraphStyle("Abs", fontName="Times-Roman", fontSize=8.65, leading=10.45, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=3.0)
S_H1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=9.7, leading=11.7, alignment=TA_CENTER, textColor=NAVY, spaceBefore=6.2, spaceAfter=2.6, keepWithNext=True)
S_H2 = ParagraphStyle("H2", fontName="Times-BoldItalic", fontSize=9.0, leading=10.8, alignment=TA_LEFT, textColor=INK, spaceBefore=4.4, spaceAfter=1.8, keepWithNext=True)
S_BODY = ParagraphStyle("Body", fontName="Times-Roman", fontSize=8.85, leading=10.55, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.4)
S_BUL = ParagraphStyle("Bul", fontName="Times-Roman", fontSize=8.6, leading=10.25, alignment=TA_JUSTIFY, textColor=INK, leftIndent=11, firstLineIndent=-7, spaceAfter=1.7)
S_PROP = ParagraphStyle("Prop", fontName="Times-Roman", fontSize=7.5, leading=8.95, alignment=TA_JUSTIFY, textColor=INK, leftIndent=2, rightIndent=2)
S_TCAP = ParagraphStyle("TCap", fontName="Times-Bold", fontSize=7.65, leading=9.15, alignment=TA_CENTER, textColor=NAVY, spaceBefore=2.0, spaceAfter=1.8, keepWithNext=True)
S_TNOTE = ParagraphStyle("TNote", fontName="Times-Italic", fontSize=6.7, leading=7.95, alignment=TA_LEFT, textColor=MUTED, spaceBefore=1.4, spaceAfter=2.2)
S_FCAP = ParagraphStyle("FCap", fontName="Times-Roman", fontSize=7.55, leading=9.1, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=2.0, spaceAfter=2.0)
S_REF = ParagraphStyle("Ref", fontName="Times-Roman", fontSize=7.45, leading=8.95, alignment=TA_JUSTIFY, textColor=INK, leftIndent=13, firstLineIndent=-13, spaceAfter=1.35)


def _sym(t: str) -> str:
    for ch in ("∈", "□", "⇒", "≥", "≤"):
        t = t.replace(ch, f'<font name="MathSym">{ch}</font>')
    return t


def _fmt_p(p: float) -> str:
    if p < 1e-3:
        m, e = f"{p:.2e}".split("e")
        sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"{m}×10{sup}"
    return f"{p:.3f}"


def _opt_img(rel_path: str) -> str:
    cache_dir = os.path.join(ROOT, ".cache_paper2_imgs")
    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(rel_path)
    key = hashlib.md5(f"f8:{rel_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
    out_j = os.path.join(cache_dir, key + ".jpg")
    if not os.path.isfile(out_j):
        with PILImage.open(rel_path) as im:
            im = im.convert("RGB")
            if im.width > 1800:
                nh = int(im.height * (1800.0 / im.width))
                im = im.resize((1800, nh), PILImage.LANCZOS)
            im.save(out_j, format="JPEG", quality=92, optimize=True)
    return out_j


def fig_box(rel_path: str, caption: str, width: float, max_h: float):
    opt = _opt_img(rel_path)
    with PILImage.open(opt) as im:
        iw, ih = im.size
    h = width * (ih / float(iw))
    if h > max_h:
        width = width * (max_h / h)
        h = max_h
    img = RLImage(opt, width=width, height=h)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(_sym(caption), S_FCAP)])


def eq_img_row(rel_path: str, num: int, max_w: float = COL_W - 0.34 * inch, max_h: float = 0.43 * inch):
    with PILImage.open(rel_path) as im:
        iw, ih = im.size
    w = max_w
    h = w * (ih / float(iw))
    if h > max_h:
        w = w * (max_h / h)
        h = max_h
    img = RLImage(rel_path, width=w, height=h)
    img.hAlign = "CENTER"
    sn = ParagraphStyle("EqN", fontName="Times-Roman", fontSize=8.3, leading=10.0, alignment=TA_RIGHT, textColor=INK)
    t = Table([[img, Paragraph(f"({num})", sn)]], colWidths=[COL_W - 0.30 * inch, 0.30 * inch])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def ieee_tbl(data, col_widths, bold_rows=None, font_size=6.35, vpad=1.55, align_cols=None):
    bold_rows = set(bold_rows or [])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    st = [
        ("BACKGROUND", (0, 0), (-1, 0), SLATE),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), font_size),
        ("LEADING", (0, 0), (-1, 0), font_size + 1.4),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, NAVY),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 1), (-1, -1), font_size),
        ("LEADING", (0, 1), (-1, -1), font_size + 1.3),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.8),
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


def prop_box(text: str):
    t = Table([[Paragraph(_sym(text), S_PROP)]], colWidths=[COL_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ZEBRA),
        ("BOX", (0, 0), (-1, -1), 0.65, NAVY),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.8),
    ]))
    return KeepTogether([Spacer(1, 2.2), t, Spacer(1, 2.6)])


def load_json(rel):
    p = os.path.join(ROOT, rel)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def _make_topwide_tpl(name: str, top_h: float, on_page):
    bot_h = FULL_H - top_h - BAND_GAP
    f_top = Frame(MARGIN_L, MARGIN_B + bot_h + BAND_GAP, CONTENT_W, top_h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=2, id=f"{name}_top")
    f_bl = Frame(MARGIN_L, MARGIN_B, COL_W, bot_h, leftPadding=0, rightPadding=0, topPadding=2, bottomPadding=0, id=f"{name}_bl")
    f_br = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, bot_h, leftPadding=0, rightPadding=0, topPadding=2, bottomPadding=0, id=f"{name}_br")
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


def build(out_name: str = "Paper_Focused_IEEE.pdf", double_blind: bool = False):
    out_path = os.path.join(ROOT, out_name)

    def blank_page(canvas, doc):
        pass

    HDR_H = 1.24 * inch

    def draw_p1_rule(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(NAVY)
        canvas.setLineWidth(1.0)
        canvas.line(MARGIN_L, PAGE_H - MARGIN_T - HDR_H + 0.06 * inch, PAGE_W - MARGIN_R, PAGE_H - MARGIN_T - HDR_H + 0.06 * inch)
        canvas.restoreState()

    bt_a = load_json("Results/btgd_gate_ablation.json")
    bt_f = load_json("Results/btgd_followup_sweep.json")
    bt_p = load_json("Results/btgd_perpixel_ablation.json")
    tr_r = load_json("Results/btgd_transfer_robustness_3seed.json")
    mn_l = load_json("Results/btgd_multinoise_n50_wilcoxon.json")
    hmir = load_json("Results/hybridmirnet_32m_btgd.json")
    hm_n = load_json("Results/hmir_32m_noise_n50_wilcoxon.json")
    sab = load_json("Results/lrst_lolv2syn_btgd_ab.json")
    syn = load_json("Results/lolv2syn_multiseed_1x_audit.json")
    mtta = load_json("Results/matched_tta_comparison.json")

    s_l = syn["models_1x"]
    ema_p = float(np.mean([s_l[k]["standard"]["psnr"] for k in syn["seeds"]]))
    ema_s = float(np.mean([s_l[k]["standard"]["ssim"] for k in syn["seeds"]]))
    ema_lp = float(np.mean([s_l[k]["standard"]["lpips"] for k in syn["seeds"]]))
    ema_gp = float(np.mean([s_l[k]["gt_mean"]["psnr"] for k in syn["seeds"]]))
    n_s = syn["n_seeds"]

    rf8 = mtta["lolv2_syn"]["Retinexformer_LOLv2Syn_Off"]["8x"]
    lrst8 = mtta["lolv2_syn"]["L_RST_Syn384_Ep40_Raw"]["8x"]

    # ---- PAGE 2: Fig. 1 ----
    fig1_band = [
        fig_box(
            "paper_figures/focused/fig01_arch_simple.png",
            "Fig. 1. Four-stage multi-stream architecture shared by HybridMIRNet (32.56M MIRNet CNN) and compact L_RST (2.89M Restormer U-Net): Stage 1 estimates illumination map L and 8 quadratic curves (74.3K params, 12.15 GMACs @ 600×400); Stage 2 restores I_il; Stage 3 fuses raw, backbone, and illumination streams via SNR-guided AFF; Stage 4 predicts residual ΔI.",
            width=CONTENT_W, max_h=2.05 * inch,
        ),
    ]

    # ---- PAGE 3: Tables I, II, III ----
    t1_data = [
        ["Method (Venue / Source)", "Params", "GMACs @256²", "LOL-v2 Syn (PSNR / SSIM / LPIPS)", "GT-PSNR", "Gate Loss / Note"],
        ["SNR-Net [11] (CVPR'22, pub.)", "4.01M*", "26.35", "24.14 / 0.928 / —", "—", "Published arch."],
        ["Retinexformer [12] (ICCV'23, off. 1×)", "1.61M", "15.57", "25.67 / 0.929 / 0.059", "29.03", "Verified 1× eval"],
        ["Retinexformer [12] (off. 8× TTA)", "1.61M", "15.57×8", f"{rf8['standard']['psnr']:.2f} / {rf8['standard']['ssim']:.3f} / {rf8['standard']['lpips']:.3f}", f"{rf8['gt_mean']['psnr']:.2f}", "Verified 8× TTA"],
        ["DarkIR-m [15] (CVPR'25, pub.)", "3.31M", "7.25", "25.54 / 0.934 / —", "—", "Published value"],
        ["HVI-CIDNet [14] (CVPR'25, pub.)", "1.88M", "7.57", "25.71 / 0.942 / —", "29.56", "CIDNet-oP pub."],
        [f"L_RST EMA (ours, {n_s}-seed, 1×)‡", "2.89M", "42.75†", f"{ema_p:.2f} / {ema_s:.3f} / {ema_lp:.3f}", f"{ema_gp:.2f}", "val50; w_gdiv=0.005"],
        ["L_RST s42 Raw (ours, 8× TTA)‡", "2.89M", "42.75×8†", f"{lrst8['standard']['psnr']:.2f} / {lrst8['standard']['ssim']:.3f} / {lrst8['standard']['lpips']:.3f}", f"{lrst8['gt_mean']['psnr']:.2f}", "val50; w_gdiv=0.005"],
        ["HybridMIRNet D (ours, 1×)", "32.56M", "508.34†", "15.62 / 0.736 / 0.255", "—", "LOL-v1→Syn"],
    ]

    def g_stats(rows, sp, k):
        vs = [r[sp][k] for r in rows]
        return float(np.mean(vs)), float(np.std(vs, ddof=1))

    g_defs = [
        ("IsupOnly (unreg.)", [bt_a["BTGD_0_IsupOnly"], bt_f["BTGD_0_IsupOnly_s123"], bt_f["BTGD_0_IsupOnly_s456"]]),
        ("Unbounded L_gdiv", [bt_a["BTGD_1_Unbounded"], bt_f["BTGD_1_Unbounded_s123"], bt_f["BTGD_1_Unbounded_s456"]]),
        ("L_btgd Mean 0.55", [bt_a["BTGD_2_Bounded055"], bt_f["BTGD_2_Bounded055_s123"], bt_f["BTGD_2_Bounded055_s456"]]),
        ("L_btgd Mean 0.80*", [bt_f["BTGD_3_Bounded080_s42"], bt_f["BTGD_3_Bounded080_s123"], bt_f["BTGD_3_Bounded080_s456_ep30"]]),
        ("L_btgd,px Per-Px 0.55", [bt_p[f"BTGD_PerPixel055_s{s}"] for s in ("42", "123", "456")]),
    ]
    t2_rows = [["Arm (30ep, 3 seeds: 42/123/456)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H (/1.099)", "H_μ", "max>0.95", "ws std"]]
    t3_seed_rows = [["Arm / Seed", "val35 P / S / L", "eval15 P / S / L", "H (v35)", "max>0.95 (v35)", "L_std"]]
    for lbl, rows in g_defs:
        vp, vs, vl, vde = [g_stats(rows, "val35", k)[0] for k in ("psnr", "ssim", "lpips", "de76")]
        ep, es, el, ede = [g_stats(rows, "eval15", k)[0] for k in ("psnr", "ssim", "lpips", "de76")]
        hm, _ = g_stats(rows, "val35", "pixel_ent")
        hmu, _ = g_stats(rows, "val35", "mean_branch_ent")
        sat, _ = g_stats(rows, "val35", "pct_max_gt_095")
        ws = float(np.mean([np.mean(r["val35"]["ws_std"]) for r in rows]))
        t2_rows.append([lbl, f"{vp:.2f} / {vs:.4f} / {vl:.4f} / {vde:.2f}", f"{ep:.2f} / {es:.4f} / {el:.4f} / {ede:.2f}",
                        f"{hm:.3f}", f"{hmu:.3f}", f"{sat:.2f}%", f"{ws:.3f}"])
        short = lbl.replace(" (unreg.)", "").replace("L_btgd ", "").replace("L_btgd,px ", "")
        for s_lbl, rec in zip(("s42", "s123", "s456"), rows):
            rv, re_ = rec["val35"], rec["eval15"]
            t3_seed_rows.append([
                f"{short} ({s_lbl})",
                f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f}",
                f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f}",
                f"{rv['pixel_ent']:.3f}", f"{rv['pct_max_gt_095']:.2f}%", f"{rv['L_std']:.4f}",
            ])

    tbl123_band = [
        Paragraph("TABLE I: Supporting Multi-Stream Backbone Benchmark (Matched 256×256 GMACs, Zero-Leakage LOL-v2 Synthetic)", S_TCAP),
        ieee_tbl(t1_data, [2.02 * inch, 0.56 * inch, 0.78 * inch, 1.76 * inch, 0.66 * inch, 1.24 * inch], bold_rows=[6, 7], font_size=6.35, vpad=1.95),
        Paragraph("*SNR-Net default nframes=5 uses 39.12M params; paper reports 4.01M. †thop at 256×256 (600×400 counts: 156.6 L_RST, 1,861.6 D). ‡Supporting context only: trained with unbounded w_gdiv=0.005 (audited at H=0.0061, 98.9% max>0.95; Table VI). CWNet [16] (ICCV'25) reports 27.39/0.901 (LOL-v1) and 21.65/0.860 (LOL-v2 Real).", S_TNOTE),
        Spacer(1, 5.5),
        Paragraph("TABLE II: Matched Three-Seed Gate-Entropy Control Summary on L_RST (30 Epochs @ 128×128, LOL-split/train)", S_TCAP),
        ieee_tbl(t2_rows, [1.58 * inch, 1.56 * inch, 1.56 * inch, 0.62 * inch, 0.48 * inch, 0.64 * inch, 0.58 * inch], bold_rows=[4, 5], font_size=6.35, vpad=1.95),
        Paragraph("All arms share w_isup=0.5, w_iaux=0.2 (val35 L_std 0.0004→0.065). *s456 uses converged ep. 30 (peak-PSNR selected noisy ep. 10: 21.90 dB / 0.824 SSIM / H=1.087, 0.0% sat). Per-pixel 0.55 reaches 0.01% max>0.95 on eval15.", S_TNOTE),
        Spacer(1, 5.5),
        Paragraph("TABLE III: Complete Per-Seed Breakdown of All 15 Controlled L_RST Runs (30 Epochs @ 128×128)", S_TCAP),
        ieee_tbl(t3_seed_rows, [1.50 * inch, 1.52 * inch, 1.52 * inch, 0.78 * inch, 0.94 * inch, 0.76 * inch], bold_rows=[10, 11, 12], font_size=6.15, vpad=1.65),
    ]

    # ---- PAGE 4: Figs. 2 & 3 ----
    # Add slightly larger top-frame spacing for page 4 figs
    fig23_band = [
        fig_box(
            "Results/phase2_diag_btgd.png",
            "Fig. 2. (a) Illumination map L(x) distribution (40ep baseline vs. Retinex supervision: per-image spatial std 0.0098→0.0468, 4.8×). (b) L_RST spatial gate weight maps (R=Raw, G=Backbone, B=Illum, eval15 #780) and val35 pixel-entropy histograms (s42): IsupOnly stays nearly flat grey; unbounded L_gdiv posterizes toward binary; mean H_t=0.55 splits near {0, ln 2}; mean H_t=0.80 yields continuous three-branch routing.",
            width=CONTENT_W, max_h=2.82 * inch,
        ),
        Spacer(1, 7),
        fig_box(
            "paper_figures/focused/btgd_ht_curve_clean.png",
            "Fig. 3. Three-seed target-entropy control on L_RST (30ep, seeds 42/123/456). Only arms with an explicit target H_t (Mean 0.55, Mean 0.80*, Per-pixel 0.55) are plotted against H_t; Unbounded L_gdiv and IsupOnly (no target) appear as horizontal reference lines. (a) Measured H follows ideal H=H_t; (b) saturation is close to the idealized {0, ln 2} estimate 1−H_t/ln 2; (c) clean PSNR remains within seed noise.",
            width=CONTENT_W, max_h=2.15 * inch,
        ),
    ]

    # ---- PAGE 5: Fig. 4 + Table IV (n=50 multi-sigma Wilcoxon + transfer) ----
    mn_sum = mn_l["summary"]
    mn_tests = {(t["test"]): t for t in mn_l["wilcoxon_holm"]}
    t4_rows = [["Noise σ / Ref. (n=50, 3-seed avg)", "Mean 0.80 (P / S)", "Ref. (P / S)", "ΔP (wins, p_H)", "ΔS (wins, p_H)"]]
    for ref, ref_lbl in (("Unbounded", "Unbnd."), ("IsupOnly", "Isup.")) :
        for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
            tp = mn_tests[f"B080 vs {ref} s={sv} PSNR"]
            ts = mn_tests[f"B080 vs {ref} s={sv} SSIM"]
            m_p, m_s = mn_sum["Bounded080"][sv]["psnr"]["mean"], mn_sum["Bounded080"][sv]["ssim"]["mean"]
            r_p, r_s = mn_sum[ref][sv]["psnr"]["mean"], mn_sum[ref][sv]["ssim"]["mean"]
            sp_flag = "*" if tp["sig_005"] else " ns"
            ss_flag = "*" if ts["sig_005"] else " ns"
            t4_rows.append([
                f"σ={sv} vs. {ref_lbl}",
                f"{m_p:.2f} / {m_s:.4f}",
                f"{r_p:.2f} / {r_s:.4f}",
                f"{tp['diff']:+.3f} ({tp['wins']}, {_fmt_p(tp['p_holm'])}{sp_flag})",
                f"{ts['diff']:+.4f} ({ts['wins']}, {_fmt_p(ts['p_holm'])}{ss_flag})",
            ])
    tr = tr_r["summary_3seed"]
    p5_band = [
        fig_box(
            "paper_figures/focused/fig_multinoise_n50.png",
            "Fig. 4. Multi-sigma Gaussian sensor-noise robustness on n=50 (val35+eval15, 3-seed mean; shaded ±1 seed std for Mean 0.80 vs. Unbounded). Stars mark Holm-Bonferroni significance vs. IsupOnly (*p_H<0.05, ***p_H<0.001; exact 20-test values in Table IV).",
            width=CONTENT_W, max_h=2.45 * inch,
        ),
        Spacer(1, 5),
        Paragraph("TABLE IV: n=50 Multi-Sigma Gaussian Noise Holm-Bonferroni Wilcoxon Tests on L_RST (20 Tests Jointly Corrected)", S_TCAP),
        ieee_tbl(t4_rows, [1.30 * inch, 1.00 * inch, 0.96 * inch, 1.88 * inch, 1.88 * inch], bold_rows=[4, 5, 8, 9], font_size=6.15, vpad=1.45),
        Paragraph(
            f"Clean transfer summary (3-seed): strict-14 (n=14): IsupOnly {tr['IsupOnly']['strict14']['psnr']['mean']:.2f}/.{int(round(tr['IsupOnly']['strict14']['ssim']['mean']*1000)):03d}/.{int(round(tr['IsupOnly']['strict14']['lpips']['mean']*1000)):03d}, "
            f"Unbnd {tr['Unbounded']['strict14']['psnr']['mean']:.2f}/.{int(round(tr['Unbounded']['strict14']['ssim']['mean']*1000)):03d}, "
            f"Mean 0.55 {tr['Bounded055']['strict14']['psnr']['mean']:.2f}/.{int(round(tr['Bounded055']['strict14']['ssim']['mean']*1000)):03d}, "
            f"Mean 0.80 {tr['Bounded080_ep30s456']['strict14']['psnr']['mean']:.2f}/.{int(round(tr['Bounded080_ep30s456']['strict14']['ssim']['mean']*1000)):03d}. "
            f"At σ=0.05 (n=50), Mean 0.80 ({mn_sum['Bounded080']['0.05']['psnr']['mean']:.2f}±{mn_sum['Bounded080']['0.05']['psnr']['std']:.2f} dB / {mn_sum['Bounded080']['0.05']['ssim']['mean']:.4f} SSIM) has 2.2–3.4× lower seed std than IsupOnly (±{mn_sum['IsupOnly']['0.05']['psnr']['std']:.2f}), Unbnd (±{mn_sum['Unbounded']['0.05']['psnr']['std']:.2f}), and Per-Px 0.55 ({mn_sum['PerPixel055']['0.05']['psnr']['mean']:.2f}±{mn_sum['PerPixel055']['0.05']['psnr']['std']:.2f} dB / {mn_sum['PerPixel055']['0.05']['ssim']['mean']:.4f} / {mn_sum['PerPixel055']['0.05']['lpips']['mean']:.4f} LPIPS / {mn_sum['PerPixel055']['0.05']['de76']['mean']:.2f} ΔE).",
            S_TNOTE,
        ),
    ]

    # ---- PAGE 6: Fig. 5 (Cross-arch) + Table V (HMIR 32M + Wilcoxon) + Table VI (Syn A/B) ----
    hn_s = hm_n["summary"]
    t5_rows = [["HybridMIRNet 32.56M (20ep, s42)", "val35 (P / S / L)", "eval15 (P / S / L)", "H (/1.099)", "H_μ", "max>0.95 (v/e)", "ws_std"]]
    for k, lbl in [("HMIR_IsupOnly", "HMIR IsupOnly (unreg.)"), ("HMIR_Unbounded", "HMIR Unbounded L_gdiv"), ("HMIR_Bounded080", "HMIR L_btgd Mean 0.80")]:
        rv, re_ = hmir[k]["val35"], hmir[k]["eval15"]
        t5_rows.append([
            lbl,
            f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f}",
            f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f}",
            f"{rv['pixel_ent']:.3f}", f"{rv['mean_branch_ent']:.3f}",
            f"{rv['pct_max_gt_095']:.2f}% / {re_['pct_max_gt_095']:.2f}%",
            f"{float(np.mean(rv['ws_std'])):.3f}",
        ])
    t5_rows.append(["n=50 σ=0.00 (Isup / Unbnd / B080)", f"{hn_s['HMIR_IsupOnly']['0.0']['psnr']:.2f}/.{int(round(hn_s['HMIR_IsupOnly']['0.0']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Unbounded']['0.0']['psnr']:.2f}/.{int(round(hn_s['HMIR_Unbounded']['0.0']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Bounded080']['0.0']['psnr']:.2f}/.{int(round(hn_s['HMIR_Bounded080']['0.0']['ssim']*1000)):03d}",
                    "B vs I P:", "p_H=6.83e-4*", "35/50"])
    t5_rows.append(["n=50 σ=0.01 (Isup / Unbnd / B080)", f"{hn_s['HMIR_IsupOnly']['0.01']['psnr']:.2f}/.{int(round(hn_s['HMIR_IsupOnly']['0.01']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Unbounded']['0.01']['psnr']:.2f}/.{int(round(hn_s['HMIR_Unbounded']['0.01']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Bounded080']['0.01']['psnr']:.2f}/.{int(round(hn_s['HMIR_Bounded080']['0.01']['ssim']*1000)):03d}",
                    "B vs U S:", "p_H=8.09e-12*", "47/50"])
    t5_rows.append(["n=50 σ=0.03 (Isup / Unbnd / B080)", f"{hn_s['HMIR_IsupOnly']['0.03']['psnr']:.2f}/.{int(round(hn_s['HMIR_IsupOnly']['0.03']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Unbounded']['0.03']['psnr']:.2f}/.{int(round(hn_s['HMIR_Unbounded']['0.03']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Bounded080']['0.03']['psnr']:.2f}/.{int(round(hn_s['HMIR_Bounded080']['0.03']['ssim']*1000)):03d}",
                    "U > B (rev.)*", "p_H≤0.041*", "rev."])
    t5_rows.append(["n=50 σ=0.05 (Isup / Unbnd / B080)", f"{hn_s['HMIR_IsupOnly']['0.05']['psnr']:.2f}/.{int(round(hn_s['HMIR_IsupOnly']['0.05']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Unbounded']['0.05']['psnr']:.2f}/.{int(round(hn_s['HMIR_Unbounded']['0.05']['ssim']*1000)):03d}",
                    f"{hn_s['HMIR_Bounded080']['0.05']['psnr']:.2f}/.{int(round(hn_s['HMIR_Bounded080']['0.05']['ssim']*1000)):03d}",
                    "B > I S/L*", "U > B rev.*", "50/50"])

    sa = mn_l["lolv2_syn_gate_audit"]
    t6_rows = [
        ["LOL-v2 Syn Model (n=100, 1×)", "Clean P / S / L", "Gauss σ=0.05 P / S", "H (/1.099)", "H_μ", "max>0.95", "L_std"],
        ["s42 EMA (384², w_gdiv=0.005)", f"{s_l['s42_ema']['standard']['psnr']:.2f} / {s_l['s42_ema']['standard']['ssim']:.4f} / {s_l['s42_ema']['standard']['lpips']:.4f}",
         "—", f"{sa['s42_ema']['pixel_ent']:.4f}", f"{sa['s42_ema']['mean_branch_ent']:.4f}", f"{sa['s42_ema']['pct_max_gt_095']:.2f}%", f"{sa['s42_ema']['L_std']:.3f}"],
        ["s123 EMA (384², w_gdiv=0.005)", f"{s_l['s123_ema']['standard']['psnr']:.2f} / {s_l['s123_ema']['standard']['ssim']:.4f} / {s_l['s123_ema']['standard']['lpips']:.4f}",
         "—", f"{sa['s123_ema']['pixel_ent']:.4f}", f"{sa['s123_ema']['mean_branch_ent']:.4f}", f"{sa['s123_ema']['pct_max_gt_095']:.2f}%", f"{sa['s123_ema']['L_std']:.3f}"],
        ["A/B Ctrl: w_gdiv=0.005 (10ep, 256²)", f"{sab['Ctrl_wgdiv_0005']['clean_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['ssim']:.4f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['lpips']:.4f}",
         f"{sab['Ctrl_wgdiv_0005']['gauss005_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_005' if False else 'Ctrl_wgdiv_0005']['gauss005_1x']['ssim']:.4f}",
         f"{sab['Ctrl_wgdiv_0005']['gate_audit']['pixel_ent']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['mean_branch_ent']:.4f}",
         f"{sab['Ctrl_wgdiv_0005']['gate_audit']['pct_max_gt_095']:.2f}%", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['L_std']:.3f}"],
        ["A/B Treat: L_btgd 0.80 (10ep, ep10)", f"{sab['Treat_Lbtgd_080_ep10']['clean_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['ssim']:.4f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['lpips']:.4f}",
         f"{sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['ssim']:.4f}",
         f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pixel_ent']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['mean_branch_ent']:.4f}",
         f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pct_max_gt_095']:.2f}%", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['L_std']:.3f}"],
    ]

    p6_band = [
        fig_box(
            "paper_figures/focused/fig_cross_arch_comparison.png",
            "Fig. 5. Cross-architecture comparison on identical LOL_split/train→val35: L_RST (2.89M Restormer U-Net, 3 seeds) vs. HybridMIRNet (32.56M MIRNet CNN, s42). Unbounded L_gdiv collapses both architectures (94.0% / 87.3%) and degrades SSIM; L_btgd (H_t=0.80) drops saturation to 0.00% / 0.23% and recovers structural fidelity on both backbones.",
            width=CONTENT_W, max_h=2.35 * inch,
        ),
        Spacer(1, 4),
        Paragraph("TABLE V: Cross-Architecture Validation on 32.56M HybridMIRNet CNN &amp; n=50 Multi-Sigma Noise Audit", S_TCAP),
        ieee_tbl(t5_rows, [1.78 * inch, 1.05 * inch, 1.05 * inch, 0.72 * inch, 0.62 * inch, 1.00 * inch, 0.80 * inch], bold_rows=[3], font_size=5.85, vpad=1.35),
        Paragraph("Top 3 rows: val35/eval15 clean splits + gate stats (L_std=0.063–0.064). Bottom 4 rows: n=50 (val35+eval15) multi-sigma PSNR/SSIM with 24-test Holm-Bonferroni flags. Heavy-noise reversal: HMIR_Unbounded beats B080 at σ=0.03/0.05 (e.g., 17.46 vs. 16.75 dB, p_H=8.07×10⁻⁵); B080 beats IsupOnly on σ=0.05 SSIM/LPIPS 50/50 (p_H=4.26×10⁻¹⁴).", S_TNOTE),
        Spacer(1, 3.5),
        Paragraph("TABLE VI: LOL-v2 Synthetic Gate-Saturation Audit &amp; Post-Hoc L_btgd Fine-Tuning A/B (n=100, 1×)", S_TCAP),
        ieee_tbl(t6_rows, [1.80 * inch, 1.38 * inch, 1.02 * inch, 0.66 * inch, 0.60 * inch, 0.88 * inch, 0.68 * inch], bold_rows=[4], font_size=5.85, vpad=1.35),
        Paragraph("Post-hoc 10ep @ lr=2e-5 starting from an already-saturated (98.96%) checkpoint doubles H (0.0058→0.0123) and slightly edges clean PSNR (+0.04 dB) & σ=0.05 noise (+0.06 dB), showing gentle fine-tuning cannot undo hardened logits—entropy bounding must be enabled early.", S_TNOTE),
    ]

    # ---- PAGE 7: Table VII + Fig. 6 + Table VIII ----
    t7_rows = [
        ["Config (15ep @ 128, 3 seeds: 42/123/456)", "val35 (P / S / L)", "eval15 (P / S / L)", "Seed Spread", "vs. D (val35 LPIPS p_H)"],
        ["B: MIRNet backbone only", "20.96 / 0.832 / 0.275", "19.26 / 0.780 / 0.288", "—", "8.15×10⁻¹⁰ * (34/35)"],
        ["C: Sequential (no AFF)", "20.37 / 0.822 / 0.250", "19.18 / 0.781 / 0.261", "2.19 dB range", "unstable baseline"],
        ["D: Full Hybrid (with AFF)", "20.99 / 0.836 / 0.225", "19.23 / 0.789 / 0.244", "—", "— (reference)"],
        ["E: Curve-free + AFF", "21.23 / 0.837 / 0.234", "19.30 / 0.788 / 0.249", "±0.14 dB std", "1.27×10⁻³ * (26/35)"],
        ["F: Uniform 1/3 Avg. fusion", "20.16 / 0.829 / 0.230", "18.60 / 0.784 / 0.251", "±0.56 dB std", "1.64×10⁻⁴ * (29/35)"],
        ["G: 1×1 Concat fusion", "19.95 / 0.826 / 0.237", "18.70 / 0.783 / 0.255", "±0.64 dB std", "1.15×10⁻⁸ * (34/35)"],
    ]
    p7_band = [
        Paragraph("TABLE VII: Controlled 15-Epoch Three-Seed Architectural Ablations (Pre-CF Baseline; Holm-Bonferroni Tests)", S_TCAP),
        ieee_tbl(t7_rows, [1.88 * inch, 1.24 * inch, 1.24 * inch, 0.96 * inch, 1.70 * inch], bold_rows=[3], font_size=6.35, vpad=1.55),
        Paragraph("Two-sided Holm-Bonferroni p_H on 3-seed image-averaged n=35 val35 pairs. D vs. B PSNR p_H=0.942 (ns); D beats F/G PSNR by +0.83/+1.04 dB (p_H≤1.04×10⁻⁴).", S_TNOTE),
        Spacer(1, 5),
        fig_box(
            "paper_figures/focused/fig11_ablation_clean.png",
            "Fig. 6. Controlled 15-epoch three-seed ablations (B–G): (a) PSNR and (b) LPIPS on val35 and eval15 showing adaptive AFF outperforms uniform 1/3 averaging and 1×1 concatenation. Overlap-affected LOL-v2 Real bars are excluded; unbiased transfer is reported on strict-14 in Table IV notes.",
            width=CONTENT_W, max_h=2.35 * inch,
        ),
    ]

    # ---- PAGE 8: Fig. 7 (Qualitative, huge!) + AI Disclosure + Refs ----
    p8_band = [
        fig_box(
            "paper_figures/focused/fig05_qualitative_clean.png",
            "Fig. 7. Zoomed qualitative comparisons on LOL eval15 (#146, #780) and zero-overlap LOL-v2 strict-14 (#00705): Raw Input, HybridMIRNet (32.56M), L_RST (2.89M), official Retinexformer (LOL-v1), and reference Ground Truth.",
            width=CONTENT_W, max_h=3.15 * inch,
        ),
    ]

    h_fig1 = _measure_h(fig1_band, CONTENT_W) + 0.10 * inch
    h_p3 = _measure_h(tbl123_band, CONTENT_W) + 0.10 * inch
    h_f23 = _measure_h(fig23_band, CONTENT_W) + 0.10 * inch
    h_p5 = _measure_h(p5_band, CONTENT_W) + 0.10 * inch
    h_p6 = _measure_h(p6_band, CONTENT_W) + 0.10 * inch
    h_p7 = _measure_h(p7_band, CONTENT_W) + 0.10 * inch
    h_p8 = _measure_h(p8_band, CONTENT_W) + 0.10 * inch

    f_hdr = Frame(MARGIN_L, PAGE_H - MARGIN_T - HDR_H, CONTENT_W, HDR_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=4, id="hdr")
    f_p1l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=6, bottomPadding=0, id="p1l")
    f_p1r = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=6, bottomPadding=0, id="p1r")
    f_l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="l")
    f_r = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="r")

    pdf_title = "Diagnosing and Fixing Illumination-Map and Fusion-Gate Collapse in Multi-Stream Low-Light Enhancement"
    doc = BaseDocTemplate(
        out_path, pagesize=A4,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title=pdf_title,
        author="" if double_blind else "Vyom Dubey, Vijendra, and Gautam",
        subject="", keywords="", creator="",
        producer="" if double_blind else "ReportLab",
    )
    doc.addPageTemplates([
        PageTemplate("P1", [f_hdr, f_p1l, f_p1r], onPage=draw_p1_rule),
        _make_topwide_tpl("P2_FIG1", h_fig1, blank_page),
        _make_topwide_tpl("P3_T123", h_p3, blank_page),
        _make_topwide_tpl("P4_FIG23", h_f23, blank_page),
        _make_topwide_tpl("P5_NOISE", h_p5, blank_page),
        _make_topwide_tpl("P6_HMIR", h_p6, blank_page),
        _make_topwide_tpl("P7_ABL", h_p7, blank_page),
        _make_topwide_tpl("P8_QUAL", h_p8, blank_page),
        PageTemplate("P9_EXTRA", [f_l, f_r], onPage=blank_page),
    ])

    tt = {t["test"]: t for t in syn["wilcoxon_holm_ema_vs_rf"]}
    k_p = [v for k, v in tt.items() if "std psnr" in k][0]
    k_s = [v for k, v in tt.items() if "std ssim" in k][0]
    k_l = [v for k, v in tt.items() if "std lpips" in k][0]
    k_de = [v for k, v in tt.items() if "std de76" in k][0]
    k_gp = [v for k, v in tt.items() if "gt psnr" in k][0]
    k_gs = [v for k, v in tt.items() if "gt ssim" in k][0]
    ko = mn_l["branch_knockout_val35_s42"]

    story = []

    # ================== PAGE 1 ==================
    story.append(Paragraph(
        "Diagnosing and Fixing Illumination-Map and Fusion-Gate Collapse<br/>in Multi-Stream Low-Light Image Enhancement",
        S_TITLE,
    ))
    if double_blind:
        story.append(Paragraph("Anonymous Authors", S_AUTH))
        story.append(Paragraph("Double-blind review submission", S_AFF))
    else:
        story.append(Paragraph("Vyom Dubey, Vijendra, and Gautam", S_AUTH))
        story.append(Paragraph(
            "Department of Computer Science and Engineering, Indian Institute of Information Technology (IIIT) Sonepat, Haryana, India<br/>"
            "Contact: dubeyvyom26@gmail.com | Code &amp; Reproducibility: https://github.com/devillikevd/sip1",
            S_AFF,
        ))
    story.append(FrameBreak())

    story.append(Paragraph(
        "<b><i>Abstract</i>—Multi-stream Retinex enhancement networks frequently exhibit two silent internal failure modes: "
        "auxiliary illumination maps collapse to flat scalars, and adaptive fusion gates either remain nearly uniform or saturate into near-binary switches under negative mutual-information diversity penalties. "
        "We diagnose both pathologies analytically and prove that unbounded mutual-information gating places its unique global minimum at one-hot gates, biasing optimization toward saturation. "
        "We introduce a bounded target-entropy regularizer (<i>L</i><sub>btgd</sub>) alongside explicit Retinex illumination supervision, evaluated across 15 matched three-seed runs on lightweight Restormer-hybrid <i>L_RST</i> (2.89M) and replicated cross-architecture on 32.56M HybridMIRNet CNN. "
        "Illumination supervision expands per-image spatial variance 4.8×, while setting target entropy above ln 2 drops near-one-hot saturation from 94.0%→0.00% on <i>L_RST</i> and 87.3%→0.23% on HybridMIRNet. "
        "Across <i>n</i>=50 noisy images, <i>L</i><sub>btgd</sub> statistically outperforms both unbounded gating and unregularized <i>IsupOnly</i> on <i>L</i><sub>RST</sub> (<i>p</i><sub>H</sub>≤4.22×10<sup>−11</sup> at σ=0.05), while revealing an architecture-dependent heavy-noise reversal on the 32.56M CNN denoiser.</b>",
        S_ABS,
    ))
    story.append(Paragraph(
        "<b><i>Index Terms</i>—Low-light image enhancement, illumination supervision, gate regularization, entropy control, Retinex.</b>",
        S_ABS,
    ))

    story.append(Paragraph("I. INTRODUCTION", S_H1))
    story.append(Paragraph(
        "Multi-stream low-light image enhancement (LLIE) architectures combine physical Retinex priors [1], [2] with deep restoration backbones [3], [4] to lift exposure while suppressing ISO noise. "
        "In practice, auxiliary branches are commonly supervised only indirectly through the final reconstruction loss. "
        "This leaves two distinct internal failure modes hidden behind respectable PSNR numbers.",
        S_BODY,
    ))
    story.append(Paragraph(
        "First, learned illumination maps <i>L</i> collapse to nearly constant scalars, depriving downstream gating and curve modulation of spatial structure. "
        "Second, our initial negative mutual-information gate diversity loss (<i>L</i><sub>gdiv</sub>) places its optimum at near-binary one-hot branch weights, biasing optimization toward hard switching. "
        "Even a small weight (<i>w</i><sub>gdiv</sub>=0.005) drives 98.9% of pixels to near-one-hot saturation after prolonged training.",
        S_BODY,
    ))
    story.append(Paragraph(
        "Rather than bundling unrelated post-processing, weight-merging, or downstream detection pipelines, this diagnostic study focuses strictly on analyzing and controlling these internal collapse mechanisms under leakage-free protocols across two distinct multi-branch architectures. Our contributions are threefold:",
        S_BODY,
    ))
    story.append(Paragraph("• <b>Collapse diagnosis and Proposition 1 (with proof):</b> We prove that unbounded <i>L</i><sub>gdiv</sub> attains its unique global minimum at 1/3-balanced one-hot gates (favoring saturation), and derive the idealized {0, ln 2} estimate 1−<i>H</i><sub>t</sub>/ln 2 for mean-entropy targeting.", S_BUL))
    story.append(Paragraph("• <b>Cross-architecture bounded entropy control (<i>L</i><sub>btgd</sub>):</b> Evaluated across 15 matched three-seed runs on Restormer-hybrid <i>L_RST</i> (2.89M, incl. causal per-pixel probe <i>L</i><sub>btgd,px</sub>) and replicated on 32.56M HybridMIRNet CNN, <i>H</i><sub>t</sub>=0.80 drops saturation from 94.0%→0.00% and 87.3%→0.23% respectively, recovering structural fidelity on both.", S_BUL))
    story.append(Paragraph("• <b>Leakage-free statistical evaluation &amp; trade-offs:</b> Using MD5 overlap auditing, unified 256×256 GMAC tables (incl. 2025 baselines), <i>n</i>=50 multi-σ Holm-Bonferroni Wilcoxon tests, causal branch-knockout, and post-hoc fine-tuning A/B tests, we document both significant gains and an architecture-dependent heavy-noise reversal.", S_BUL))

    story.append(Paragraph("II. RELATED WORK", S_H1))
    story.append(Paragraph(
        "<i>Classical and Paired Retinex Methods.</i> Retinex theory [1] and LIME [2] separate illumination from reflectance analytically, while RetinexNet [5], KinD [6], and URetinex-Net [7] learn decomposition or unfolding networks. "
        "Curve predictors such as Zero-DCE [8] and Zero-DCE++ [9] regress pixel-wise quadratic exposure curves efficiently but omit multi-scale spatial denoising.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Transformers, State-Space, and 2025–26 Backbones.</i> MIRNet [3] and MIRNet-v2 [10] exchange multi-resolution context via dual attention, whereas Restormer [4] models global channel dependencies efficiently. "
        "Domain-specific networks pair physical priors with modern backbones: SNR-Net [11] incorporates signal-to-noise priors, Retinexformer [12] embeds illumination-guided attention in a one-stage Transformer, and RetinexMamba [13] substitutes linear-complexity state-space blocks. "
        "Recent 2025 advances decouple color and intensity in HVI space (HVI-CIDNet [14]), combine multi-task restoration efficiently (DarkIR [15], 3.31M), or apply causal wavelet decomposition (CWNet [16]). "
        "Unpaired and generative baselines [17], [18] expand zero-reference applicability.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Positioning.</i> Prior work reports final PSNR/SSIM under heterogeneous schedules, rarely auditing whether auxiliary illumination maps or adaptive fusion gates collapse internally. "
        "Our study isolates those internal dynamics directly using reproducible multi-seed controls and statistical tests.",
        S_BODY,
    ))

    story.append(Paragraph("III. METHOD AND COLLAPSE ANALYSIS", S_H1))
    story.append(Paragraph("<i>A. Dual Multi-Stream Architectures</i>", S_H2))
    story.append(Paragraph(
        _sym("We examine two multi-stream architectures sharing identical four-stage Retinex conditioning and adaptive three-branch fusion (Fig. 1): "
             "<b>HybridMIRNet</b> (32.56M parameters, Config D), pairing dilated quadratic curves with a multi-scale residual CNN backbone [3]; and "
             "<b>L_RST</b> (2,892,427 parameters, 11.3× smaller), substituting a lightweight three-scale Restormer U-Net [4] (channel width <i>dim</i>=48, blocks (2, 3, 4), attention heads (2, 4, 8), MDTA+GDFN blocks)."),
        S_BODY,
    ))
    story.append(Paragraph(
        _sym("Given low-light input <i>I</i> ∈ [0, 1]<sup>3×H×W</sup>, Stage 1 estimates illumination map <i>L</i> and eight quadratic curve maps {<i>A<sub>k</sub></i>}<sub>k=1..8</sub>, applying iterative curve expansion with BT.601 chromaticity anchoring to emit conditioned image <i>I<sub>il</sub></i> and 64-channel features <i>F<sub>il</sub></i>. "
             "Stage 2 restores <i>I<sub>il</sub></i> via the backbone into <i>I<sub>m</sub></i> and <i>F<sub>m</sub></i>. "
             "Stage 3 merges raw-input descriptors <i>F<sub>o</sub></i>, backbone features <i>F<sub>m</sub></i>, and illumination features <i>F<sub>il</sub></i> via spatio-channel Adaptive Feature Fusion (AFF) with softmax branch weights <i>W<sub>s</sub></i> ∈ [0, 1]<sup>3×H×W</sup> (Σ<sub>b</sub> <i>W<sub>s,b</sub></i>=1). "
             "Stage 4 predicts a bounded RGB residual Δ<i>I</i> added to <i>I<sub>m</sub></i>."),
        S_BODY,
    ))

    # ================== PAGE 2: FIG 1 + EQNS + PROP 1 + SETUP ==================
    story.append(NextPageTemplate("P2_FIG1"))
    story.append(PageBreak())
    story.extend(fig1_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Illumination Supervision and SNR Gate Prior</i>", S_H2))
    story.append(Paragraph(
        "Without explicit supervision, Stage 1 collapses <i>L</i> toward a near-constant scalar (per-image spatial std 0.0098 on <i>val35</i>) because Stage 2 can absorb exposure lifting alone. "
        "We add a self-consistent Retinex illumination loss and an auxiliary curve-output anchor:",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq1_isup.png", 1, max_h=0.43 * inch))
    story.append(eq_img_row("paper_figures/focused/eq2_iaux_snr.png", 2, max_h=0.34 * inch))
    story.append(Paragraph(
        "where <i>B</i><sub>9</sub> denotes a 9×9 reflect-padded box blur and <i>s</i> = <i>B</i><sub>5</sub>(<i>Y</i>)/(|<i>Y</i>−<i>B</i><sub>5</sub>(<i>Y</i>)|+10<sup>−3</sup>) estimates local signal-to-noise ratio appended to the AFF gate input.",
        S_BODY,
    ))

    story.append(Paragraph("<i>C. Gate-Collapse Mechanism and Bounded Entropy Fix</i>", S_H2))
    story.append(Paragraph(
        "To discourage uniform 1/3–1/3–1/3 gate averaging, our initial formulation applied an unbounded negative mutual-information diversity loss <i>L</i><sub>gdiv</sub> = <i>E<sub>p</sub></i>[<i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)] − <i>H</i>(<i>μ<sub>W</sub></i>), where <i>μ<sub>W</sub></i> is the spatial-batch mean branch vector and <i>H</i>(·) is Shannon entropy in nats. "
        "We replace it with bounded target-entropy regularization (<i>L</i><sub>btgd</sub>) and its per-pixel causal probe (<i>L</i><sub>btgd,px</sub>):",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq3_btgd.png", 3, max_h=0.33 * inch))
    story.append(eq_img_row("paper_figures/focused/eq4_btgd_px.png", 4, max_h=0.33 * inch))

    story.append(prop_box(
        "<b>Proposition 1 (One-Hot Optimum &amp; Idealized Bimodal Estimate).</b> For <i>K</i>=3 softmax branches:<br/>"
        "<i>(i)</i> Unbounded <i>L</i><sub>gdiv</sub> attains its unique global minimum −ln 3 ≈ −1.099 strictly at 1/3-balanced one-hot gates (<i>H</i>=0, <i>μ<sub>W</sub></i>=1/3), strictly below 2-way 50/50 (−0.406) and uniform (0.000), favoring binary switching.<br/>"
        "<i>(ii)</i> Bounded <i>L</i><sub>btgd</sub> attains −ln 3 on the interior manifold <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3, raising one-hot above the optimum (−0.796 at <i>H</i><sub>t</sub>=0.55; −0.459 at 0.80).<br/>"
        "<i>(iii)</i> For an <i>exact</i> {0, ln 2} bimodal mixture under mean-entropy <i>L</i><sub>btgd</sub>, the one-hot fraction is <i>α</i>=1−<i>H</i><sub>t</sub>/ln 2 (20.7% at <i>H</i><sub>t</sub>=0.55). This formula applies strictly to exact {0, ln 2} mixtures (continuous softmax pixels and max&gt;0.95 thresholds, which include <i>H</i>(<i>p</i>)≤0.23 nats, can exceed it slightly; {0, ln 3} mixtures also remain mathematically feasible). Per-pixel <i>L</i><sub>btgd,px</sub> penalizes every pixel directly, eliminating {0, ln 2} mixing even below ln 2.<br/>"
        "<b>Proof.</b> <i>(i)</i> Since <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)≥0 (equality iff one-hot) and <i>H</i>(<i>μ<sub>W</sub></i>)≤ln 3 (equality iff <i>μ<sub>W</sub></i>=1/3 by Gibbs' inequality), <i>L</i><sub>gdiv</sub>≥−ln 3 with equality iff every pixel is one-hot and branch frequencies equal 1/3; any smoothing strictly raises <i>E<sub>p</sub></i>[<i>H</i>]&gt;0. "
        "<i>(ii)</i> Both (<i>E<sub>p</sub></i>[<i>H</i>]−<i>H</i><sub>t</sub>)<sup>2</sup>≥0 and −<i>H</i>(<i>μ<sub>W</sub></i>)≥−ln 3 minimize simultaneously at <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3; at one-hot gates, <i>L</i><sub>btgd</sub>=<i>H</i><sub>t</sub><sup>2</sup>−ln 3&gt;−ln 3 for all <i>H</i><sub>t</sub>&gt;0. "
        "<i>(iii)</i> For fraction <i>α</i> at <i>H</i>=0 and 1−<i>α</i> at <i>H</i>=ln 2, matching mean entropy gives (1−<i>α</i>)ln 2=<i>H</i><sub>t</sub> ⇒ <i>α</i>=1−<i>H</i><sub>t</sub>/ln 2 (≤0 for <i>H</i><sub>t</sub>&gt;ln 2). "
        "Under <i>L</i><sub>btgd,px</sub>, both <i>H</i>=0 and <i>H</i>=ln 2 incur strictly positive squared penalties when 0&lt;<i>H</i><sub>t</sub>&lt;ln 2, uniquely favoring interior pixels with <i>H</i>(<i>p</i>)=<i>H</i><sub>t</sub>. □"
    ))

    story.append(Paragraph("IV. EXPERIMENTAL SETUP AND PROTOCOLS", S_H1))
    story.append(Paragraph(
        "<i>Datasets and MD5 Leakage Audit.</i> On <b>LOL-v1</b>, we hold out 35 pairs from <i>our485</i> as validation (<i>val35</i>; 450 train) and evaluate on <i>eval15</i> solely after freezing hyperparameters. "
        "MD5 auditing reveals that 86/100 <i>LOL-v2 Real</i> test pairs share exact input or ground-truth files with LOL-v1 <i>our485</i>; we therefore isolate the <b>14 zero-overlap pairs (<i>strict-14</i>)</b> for unbiased transfer and note its small sample size. "
        "Internally, <i>LOL-v2 Real</i> Train (689) and Test (100) have <b>0/100</b> overlap, as does <i>LOL-v2 Synthetic</i> (900 Train / 100 Test; split 850 train / 50 fixed-seed <i>val50</i>).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Controlled Gate-Ablation Recipes.</i> All 15 controlled gate-entropy runs train <i>L_RST</i> for <b>30 epochs</b> at 128×128 crops (batch 4, grad-accum 2, AdamW lr=3×10<sup>−4</sup>, cosine decay to 10<sup>−6</sup>, 2-epoch warmup, AMP FP16) with Charbonnier+SSIM, <i>w</i><sub>isup</sub>=0.5, <i>w</i><sub>iaux</sub>=0.2, and seeds {42, 123, 456}. "
        "Cross-architecture replication trains 32.56M <b>HybridMIRNet</b> Config D for <b>20 epochs</b> at 128×128 (batch 2, grad-accum 4, gradient checkpointing, lr=2×10<sup>−4</sup>, seed 42) on the identical split.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Exact Supporting LOL-v2 Synthetic Lineage.</i> Prior to <i>LOL-v2 Synthetic</i> fine-tuning, <i>L_RST</i> was pretrained on LOL-v1 <i>LOL_split/train</i> (450 pairs, zero <i>eval15</i>/<i>LOL-v2 Syn</i> data; 128→256² @ 180ep + 120ep, Charbonnier+SSIM, <i>w</i><sub>color</sub>=0), fine-tuned on <i>LOL-v2 Syn</i> 850/50 at 256² (250ep, lr=2×10<sup>−4</sup>, batch 4×2), and further fine-tuned for <b>10 epochs</b> at lr=2×10<sup>−5</sup>→10<sup>−6</sup> (best <i>val50</i> ep. 2: 24.95 dB). "
        "Final 384×384 zero-crop DDP runs (batch 2×2 on 2×T4, lr=5×10<sup>−5</sup>, EMA=0.995, <i>w</i><sub>isup</sub>=0.1, <i>w</i><sub>iaux</sub>=0.05, <b><i>w</i><sub>gdiv</sub>=0.005, NOT <i>L</i><sub>btgd</sub></b>) ran <b>109 epochs</b> for seed 42 (best raw ep. 40, best EMA ep. 80) and <b>65 epochs</b> for seed 123 (best raw ep. 20, best EMA ep. 25), strictly selected on <i>val50</i>.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Metrics and Statistics.</i> Alongside PSNR, SSIM, AlexNet LPIPS, and CIELAB ΔE<sub>76</sub>, we log illumination std <i>L</i><sub>std</sub>, mean pixel entropy <i>H</i>, global branch entropy <i>H<sub>μ</sub></i>, near-one-hot fraction (max<sub>b</sub> <i>W<sub>s,b</sub></i>&gt;0.95), and mean branch spatial std (<i>ws</i> std). "
        "All pairwise comparisons use two-sided Wilcoxon signed-rank tests with family-wise Holm-Bonferroni correction (<i>p</i><sub>H</sub>).",
        S_BODY,
    ))

    # ================== PAGE 3: TABLES I, II, III + RESULTS A & B ==================
    story.append(NextPageTemplate("P3_T123"))
    story.append(PageBreak())
    story.extend(tbl123_band)
    story.append(FrameBreak())

    story.append(Paragraph("V. EXPERIMENTAL RESULTS", S_H1))
    story.append(Paragraph("<i>A. Supporting Multi-Stream Backbone Context (LOL-v2 Syn)</i>", S_H2))
    story.append(Paragraph(
        f"Table I places compact <i>L_RST</i> (2.89M) alongside official Retinexformer [12] and published 2025 architectures [14], [15] on the matched 256×256 GMAC scale. "
        f"Retinexformer (15.57 GMACs), DarkIR-m (7.25 GMACs), and HVI-CIDNet (7.57 GMACs) are lighter in FLOPs than <i>L_RST</i> (42.75 GMACs). "
        f"In accuracy, <i>L_RST</i> EMA ({n_s}-seed 1× mean: {ema_p:.2f} dB / {ema_s:.4f} SSIM / {ema_lp:.4f} LPIPS) exceeds published DarkIR-m (25.54 / 0.934) and HVI-CIDNet (25.71 / 0.942, GT-PSNR 29.56 vs. {ema_gp:.2f}).",
        S_BODY,
    ))
    story.append(Paragraph(
        f"Under exact matched 1× single-pass inference (<i>n</i>=100, {n_s} seeds), <i>L_RST</i> EMA beats official Retinexformer on <b>4/6 Holm-Bonferroni tests</b>: "
        f"SSIM ({k_s['ours']:.4f} vs. {k_s['ref']:.4f}, <i>p</i><sub>H</sub>={_fmt_p(k_s['p_holm'])}, {k_s['wins']}), "
        f"LPIPS ({k_l['ours']:.4f} vs. {k_l['ref']:.4f}, <i>p</i><sub>H</sub>={_fmt_p(k_l['p_holm'])}, {k_l['wins']}), "
        f"GT-PSNR ({k_gp['ours']:.2f} vs. {k_gp['ref']:.2f} dB, <i>p</i><sub>H</sub>={_fmt_p(k_gp['p_holm'])}, {k_gp['wins']}), and "
        f"GT-SSIM ({k_gs['ours']:.4f} vs. {k_gs['ref']:.4f}, <i>p</i><sub>H</sub>={_fmt_p(k_gs['p_holm'])}, {k_gs['wins']}). "
        f"Standard PSNR (+{k_p['ours']-k_p['ref']:.2f} dB, <i>p</i><sub>H</sub>={_fmt_p(k_p['p_holm'])}, ns) and ΔE<sub>76</sub> (<i>p</i><sub>H</sub>={_fmt_p(k_de['p_holm'])}, ns) are non-significant.",
        S_BODY,
    ))

    story.append(Paragraph("<i>B. Gate-Collapse Diagnosis and 15-Run Entropy Control</i>", S_H2))
    story.append(Paragraph(
        "Tables II–III and Figs. 2–3 test Proposition 1 across 15 matched three-seed runs on <i>L_RST</i>. "
        "Illumination supervision alone cures flat <i>L</i> maps: on 40-epoch HybridMIRNet, per-image spatial std expands 4.8× (0.0098→0.0468, Fig. 2(a)); on 20-epoch single-term ablations on <i>L_RST</i> (s42), <i>L</i><sub>isup</sub>+<i>L</i><sub>iaux</sub> accounts for the full recovery (0.0004→0.0681), whereas SNR+attention without illumination supervision leaves <i>L</i> flat (0.0006).",
        S_BODY,
    ))
    story.append(Paragraph(
        "Every single seed of unbounded <i>L</i><sub>gdiv</sub> collapses to near-binary one-hot switches (Table III: <i>H</i>=0.030–0.036, max&gt;0.95 = 93.3–94.9%), degrading mean SSIM (−0.0094 on <i>val35</i>) and LPIPS (+0.0086) relative to <i>IsupOnly</i>. "
        "Conversely, unregularized <i>IsupOnly</i> remains flat on every seed (<i>H</i>=1.076–1.094, 0.00% sat, <i>ws</i> std 0.016)—confirming both collapse extremes arise reproducibly.",
        S_BODY,
    ))

    # ================== PAGE 4: FIGS. 2 & 3 + V.B cont. + KNOCKOUT + V.C intro ==================
    story.append(NextPageTemplate("P4_FIG23"))
    story.append(PageBreak())
    story.extend(fig23_band)
    story.append(FrameBreak())

    story.append(Paragraph(
        _sym("Bounded <i>L</i><sub>btgd</sub> follows target <i>H</i><sub>t</sub> accurately across all seeds (Fig. 3(a)) while keeping global branch balance near optimal (<i>H<sub>μ</sub></i>=1.095–1.098 vs. ln 3=1.099). "
             "At <i>H</i><sub>t</sub>=0.55 (&lt;ln 2), empirical pixel-entropy bins (<i>val35</i>, 8.4M px/seed) confirm Proposition 1(iii): 15.4% sit near <i>H</i>&lt;0.05, <b>23.6% below <i>H</i>=0.23</b> (matching max&gt;0.95=23.5% vs. idealized {0, ln 2} 20.7%), 58.2% cluster in [0.55, 0.80) around ln 2, and 5.1% spill above <i>H</i>=1.00 (vs. 100.0% at <i>H</i>≥1.00 for <i>IsupOnly</i>; 90.4% at <i>H</i>&lt;0.05 for <i>Unbounded</i>). "
             "Raising <i>H</i><sub>t</sub>=0.80 (&gt;ln 2) yields <b>0.00% near-one-hot saturation on all three seeds</b> (0.00% at <i>H</i>&lt;0.23, <i>ws</i> std 0.209). "
             "Per-pixel <i>L</i><sub>btgd,px</sub> (0.55) cuts max&gt;0.95 by 783× (23.54%→0.03%; 0.00% at <i>H</i>&lt;0.05, 0.06% at <i>H</i>&lt;0.23), trading ~0.18 dB clean PSNR relative to mean-entropy <i>L</i><sub>btgd</sub>."),
        S_BODY,
    ))
    # Also check: wrap Table IV/V/VI notes with _sym so ≤ never breaks
    story.append(Paragraph(
        _sym("<i>Checkpoint-Selection Note.</i> On seed 456 of <i>H</i><sub>t</sub>=0.80, peak-PSNR selection picked a transient noisy Epoch 10 spike (21.90 dB / 0.824 SSIM / <i>H</i>=1.087) before entropy converged; Tables II–III report converged Epoch 30 (<i>H</i>=0.814, 0.00% sat), matching seeds 42 and 123."),
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Causal Branch-Knockout Check (val35, s42).</i> Zeroing one AFF input stream at inference confirms that the backbone stream dominates restoration across all three regimes (ΔPSNR: "
        f"<i>IsupOnly</i> {ko['IsupOnly_s42']['delta_psnr']['backbone']:+.2f} dB, <i>Unbounded</i> {ko['Unbounded_s42']['delta_psnr']['backbone']:+.2f} dB, <i>L</i><sub>btgd</sub> 0.80 {ko['Bounded080_s42']['delta_psnr']['backbone']:+.2f} dB). "
        f"Notably, zeroing the raw branch slightly <i>improves</i> PSNR under <i>L</i><sub>btgd</sub> 0.80 ({ko['Bounded080_s42']['delta_psnr']['raw']:+.3f} dB vs. {ko['Unbounded_s42']['delta_psnr']['raw']:+.3f} dB for <i>Unbounded</i> and {ko['IsupOnly_s42']['delta_psnr']['raw']:+.3f} dB for <i>IsupOnly</i>), reflecting that the raw branch primarily carries high-frequency detail alongside raw sensor noise.",
        S_BODY,
    ))

    story.append(Paragraph("<i>C. n=50 Multi-Sigma Sensor-Noise Robustness (L_RST)</i>", S_H2))
    story.append(Paragraph(
        _sym("Earlier <i>n</i>=15 (<i>eval15</i>-only) tests left the +0.23 dB gap between <i>L</i><sub>btgd</sub> 0.80 and <i>IsupOnly</i> inside seed variance without significance testing. "
             "We therefore evaluate all 15 checkpoints across <b>five Gaussian noise levels σ ∈ {0.01, 0.02, 0.03, 0.05, 0.08}</b> on <b><i>n</i>=50 images (<i>val35</i> + <i>eval15</i>)</b> using three-seed image-averaged two-sided Wilcoxon tests with joint 20-test Holm-Bonferroni correction (Fig. 4 and Table IV)."),
        S_BODY,
    ))
    story.append(Paragraph(
        "On <i>L_RST</i>, <b>15 of 20 Holm-Bonferroni tests survive</b>. "
        "Against <b>Unbounded <i>L</i><sub>gdiv</sub></b>, Mean 0.80 wins SSIM on <b>50/50 images at every σ</b> (<i>p</i><sub>H</sub>=3.55×10<sup>−14</sup>) and wins PSNR by +0.614 dB (σ=0.03, 37/50, <i>p</i><sub>H</sub>=5.56×10<sup>−5</sup>), +0.659 dB (σ=0.05, 49/50, <i>p</i><sub>H</sub>=2.74×10<sup>−13</sup>), and +0.513 dB (σ=0.08, 50/50, <i>p</i><sub>H</sub>=3.55×10<sup>−14</sup>). "
        "Against <b>unregularized <i>IsupOnly</i></b>, Mean 0.80 wins <b>7/10 tests</b>—including SSIM on <b>50/50 images at σ=0.03, 0.05, 0.08</b> (<i>p</i><sub>H</sub>=3.55×10<sup>−14</sup>) and PSNR at σ=0.03 (+0.300 dB, 41/50, <i>p</i><sub>H</sub>=1.39×10<sup>−6</sup>) and σ=0.05 (+0.230 dB, 44/50, <i>p</i><sub>H</sub>=4.22×10<sup>−11</sup>)—with <b>2.2× lower cross-seed std</b> at σ=0.05 (±0.30 vs. ±0.65 dB <i>IsupOnly</i> and ±0.76 dB <i>Unbounded</i>). "
        "At mild noise (σ=0.01, and σ=0.02 PSNR), differences remain non-significant (<i>p</i><sub>H</sub>=0.172–0.449, ns), consistent with clean-split parity.",
        S_BODY,
    ))

    # ================== PAGE 5: FIG. 4 + TABLE IV + V.D intro ==================
    story.append(NextPageTemplate("P5_NOISE"))
    story.append(PageBreak())
    story.extend(p5_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>D. Cross-Architecture Replication on 32.56M HybridMIRNet</i>", S_H2))
    story.append(Paragraph(
        "To test whether Proposition 1 generalizes beyond Restormer attention blocks, we replicate the three core arms (<i>IsupOnly</i>, <i>Unbounded L_gdiv</i>, and <i>L_btgd</i> Mean 0.80) on the 11.3× larger <b>32.56M HybridMIRNet CNN</b> backbone (Table V and Fig. 5, 20ep @ 128×128, s42).",
        S_BODY,
    ))
    story.append(Paragraph(
        "On clean splits, the exact same collapse and recovery pattern emerges. "
        "<i>HMIR_IsupOnly</i> stays flat (<i>H</i>=1.085, 0.00% sat, <i>L</i><sub>std</sub>=0.0642). "
        "<i>HMIR_Unbounded</i> collapses <b>87.31% (<i>val35</i>) and 88.59% (<i>eval15</i>)</b> of pixels to near-one-hot (<i>H</i>=0.071 / 1.099, 61.1% &lt;0.02, 27.8% &gt;0.98), degrading <i>val35</i> SSIM by −0.0180 (0.8464→0.8284) and LPIPS by +0.0283 (0.2095→0.2378). "
        "<b><i>HMIR_Bounded080</i></b> cuts saturation <b>380× on <i>val35</i> (0.23%) and 1,266× on <i>eval15</i> (0.07%)</b> with active routing (<i>ws</i> std 0.180, <i>H</i>=0.904, <i>H<sub>μ</sub></i>=1.097), achieving the <b>best <i>val35</i> PSNR (21.63 vs. 21.42 / 21.44 dB) and ΔE<sub>76</sub> (11.86 vs. 12.08 / 12.01)</b> and winning <b>all 4/4 <i>eval15</i> metrics vs. <i>IsupOnly</i></b> (19.74 / 0.7947 / 0.2260 / 15.65 vs. 19.45 / 0.7946 / 0.2280 / 16.07).",
        S_BODY,
    ))
    story.append(Paragraph(
        "On the pooled <b><i>n</i>=50 multi-σ noise audit</b> (Table V, 24-test Holm-Bonferroni), <i>HMIR_Bounded080</i> outperforms <i>HMIR_IsupOnly</i> on clean PSNR (+0.233 dB, 35/50, <i>p</i><sub>H</sub>=6.83×10<sup>−4</sup>), all 3 metrics at σ=0.03 (<i>p</i><sub>H</sub>≤7.16×10<sup>−4</sup>), and SSIM/LPIPS on <b>50/50 images at σ=0.05</b> (<i>p</i><sub>H</sub>=4.26×10<sup>−14</sup>). "
        "Against <i>HMIR_Unbounded</i>, <i>Bounded080</i> leads strongly on clean (σ=0.0 SSIM +0.0144, 48/50, <i>p</i><sub>H</sub>=1.78×10<sup>−13</sup>) and light noise (σ=0.01 SSIM +0.0176, 47/50, <i>p</i><sub>H</sub>=8.09×10<sup>−12</sup>), but exhibits a clear <b>architecture-dependent reversal at heavy noise</b> (σ=0.03/0.05): <i>HMIR_Unbounded</i> beats <i>Bounded080</i> (σ=0.05: 17.46 vs. 16.75 dB, 0.3174 vs. 0.2949 SSIM, 0.7711 vs. 0.8552 LPIPS, <i>p</i><sub>H</sub>≤8.07×10<sup>−5</sup>).",
        S_BODY,
    ))
    story.append(Paragraph(
        "Why does the heavy-noise behavior reverse between architectures? Direct gate-mass measurements at σ=0.05 (<i>val35</i>, 8.4M px) expose the mechanism: "
        "on 32.56M HybridMIRNet, <b><i>HMIR_Unbounded</i> surges mass onto the 32.2M CNN denoiser</b> (backbone <i>ws</i><sub>mean</sub>: 0.390→<b>0.471</b>) while suppressing the noisy raw input (0.324→<b>0.240</b>). "
        "Conversely, both <i>HMIR_Bounded080</i> (0.359→<b>0.264</b>) and <i>HMIR_IsupOnly</i> (0.347→0.264) shed backbone mass under σ=0.05 (1.79× less denoiser routing than <i>Unbounded</i>; <i>Bounded080</i> raw rises 0.311→0.367), while compact 2.6M Restormer <i>L_RST</i> stays near 0.29–0.33 backbone mass in both arms. "
        "Bounded entropy (<i>H</i><sub>t</sub>=0.80) therefore offers a superior clean/light-noise trade-off across both backbones, whereas heavy-noise optimality depends on backbone denoising capacity.",
        S_BODY,
    ))

    # ================== PAGE 6: FIG. 5 + TABLES V & VI + V.E ==================
    story.append(NextPageTemplate("P6_HMIR"))
    story.append(PageBreak())
    story.extend(p6_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>E. LOL-v2 Synthetic Gate Audit &amp; Post-Hoc L_btgd A/B</i>", S_H2))
    story.append(Paragraph(
        "Table VI directly audits the <i>LOL-v2 Synthetic</i> checkpoints from Table I (trained with <i>w</i><sub>gdiv</sub>=0.005). "
        "Despite the tiny regularization weight, both independent seeds collapsed identically: <b><i>s42_ema</i> hit <i>H</i>=0.0061, 98.92% max&gt;0.95</b> and <b><i>s123_ema</i> hit <i>H</i>=0.0061, 98.91% max&gt;0.95</b> (with near-uniform global branch entropy <i>H<sub>μ</sub></i>=1.097–1.098, exactly as Proposition 1(i) predicts).",
        S_BODY,
    ))
    story.append(Paragraph(
        "To test whether bounded entropy can be applied <i>post-hoc</i> without retraining from scratch, we started from the exact same 256² checkpoint as our 10-epoch control (<i>Ctrl_wgdiv_0005</i>, 98.96% sat) and changed <i>only</i> the gate loss to <i>L</i><sub>btgd</sub> (<i>w</i><sub>gdiv</sub>=0.08, <i>H</i><sub>t</sub>=0.80) for 10 epochs at lr=2×10<sup>−5</sup>. "
        "At epoch 10, <i>Treat_Lbtgd_080</i> preserved and slightly edged clean PSNR (25.80 vs. 25.76 dB) and σ=0.05 noise (14.48 / 0.3291 vs. 14.43 / 0.3259), and <b>more than doubled mean pixel entropy (0.0058→0.0123)</b>, yet reduced max&gt;0.95 only modestly (98.96%→97.80%).",
        S_BODY,
    ))
    story.append(Paragraph(
        "This reveals a practical optimization constraint: once softmax gate logits have hardened under prolonged unbounded <i>L</i><sub>gdiv</sub>, their vanishing softmax gradients resist gentle post-hoc entropy recovery. "
        "Consequently, <b><i>L</i><sub>btgd</sub> must be enabled from the start of training</b> (where it holds saturation at 0.00% on <i>L_RST</i> and 0.07–0.23% on HybridMIRNet) rather than added retroactively.",
        S_BODY,
    ))

    story.append(Paragraph("<i>F. Multi-Stream Architectural Controls (15ep, 3 Seeds)</i>", S_H2))
    story.append(Paragraph(
        "Table VII and Fig. 6 isolate the multi-stream architectural components prior to entropy regularization (15 epochs, seeds {42, 123, 456}). "
        "Full Hybrid D lowers <i>val35</i> LPIPS relative to MIRNet-only B (0.225 vs. 0.275, <i>p</i><sub>H</sub>=8.15×10<sup>−10</sup>, 34/35 wins) while tying PSNR (20.99 vs. 20.96 dB, <i>p</i><sub>H</sub>=0.942, ns). "
        "Replacing adaptive AFF with uniform 1/3 averaging (Config F) or 1×1 concatenation (Config G) degrades PSNR (−0.83 / −1.04 dB, <i>p</i><sub>H</sub>≤1.04×10<sup>−4</sup>) and LPIPS (<i>p</i><sub>H</sub>≤1.64×10<sup>−4</sup>). "
        "Sequential Config C without AFF shows high seed instability (2.19 dB range), while curve-free Config E trades LPIPS (0.234 vs. 0.225, <i>p</i><sub>H</sub>=1.27×10<sup>−3</sup>) for slightly higher PSNR (21.23 dB).",
        S_BODY,
    ))

    # ================== PAGE 7: TABLE VII + FIG. 6 + TABLE VIII + DISCUSSION + CONCLUSION ==================
    story.append(NextPageTemplate("P7_ABL"))
    story.append(PageBreak())
    story.extend(p7_band)
    story.append(FrameBreak())

    t8_rows = [
        ["Component", "Exact Reproducible Spec"],
        ["L_RST Backbone", "3-scale Restormer U-Net; dim=48; blocks (2,3,4); heads (2,4,8)"],
        ["LOL-v1 Pretrain", "450 tr / 35 val35; 128→256² (180+120ep); w_gdiv=0.005"],
        ["LOL-v2 Syn FT", "850/50; 256² 250+10ep@2e-5; 384² (109/65ep)"],
        ["Gate Ablations", "450 tr / 35 val35; 128²; bs=4×2; 30ep; lr=3e-4; 3 seeds"],
        ["HMIR 32M Check", "Config D (32.56M); 128²; bs=2×4; grad-ckpt; 20ep; lr=2e-4"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE VIII: Architecture Specs &amp; Exact Training Recipes", S_TCAP),
        ieee_tbl(t8_rows, [0.98 * inch, COL_W - 0.98 * inch], bold_rows=[], font_size=6.05, vpad=1.55, align_cols={1: "LEFT"}),
        Paragraph("All controlled gate ablations share LOL_split/train (450 pairs) and fixed validation selection.", S_TNOTE),
    ]))

    story.append(Paragraph("VI. DISCUSSION AND LIMITATIONS", S_H1))
    story.append(Paragraph(
        "<b>Diagnostic takeaway.</b> Treating internal branch health separately from clean PSNR reveals a clear picture across two distinct architectures: "
        "(1) Retinex illumination supervision fixes flat <i>L</i> maps (4.8× spatial std); "
        "(2) unbounded negative-MI gating collapses both compact Transformers (94.0–98.9%) and large CNNs (87.3–88.6%) toward one-hot switches; "
        "(3) bounded entropy <i>L</i><sub>btgd</sub> (<i>H</i><sub>t</sub>=0.80) prevents collapse when enabled early (0.00% / 0.07–0.23% sat), improves clean-split PSNR on HybridMIRNet (+0.233 dB, <i>p</i><sub>H</sub>=6.83×10<sup>−4</sup>), and significantly beats both <i>IsupOnly</i> and <i>Unbounded</i> on <i>L_RST</i> across <i>n</i>=50 noisy images (<i>p</i><sub>H</sub>≤4.22×10<sup>−11</sup> at σ=0.05).",
        S_BODY,
    ))
    story.append(Paragraph("<b>Limitations.</b> Six explicit boundaries govern our claims:", S_BODY))
    story.append(Paragraph("1) <i>Heavy-noise CNN reversal:</i> On 32.56M HybridMIRNet, <i>Unbounded</i> outperforms <i>L</i><sub>btgd</sub> 0.80 at σ=0.03/0.05 (Table V, <i>p</i><sub>H</sub>≤0.041), showing optimal gate entropy depends on backbone denoising capacity.", S_BUL))
    story.append(Paragraph("2) <i>Clean-split trade-offs &amp; single-seed CNN:</i> On <i>L_RST</i>, clean PSNR matches <i>IsupOnly</i> within 0.11 dB (non-significant at σ=0.01); HybridMIRNet replication used one seed (s42) due to 3.5-hour local compute cost.", S_BUL))
    story.append(Paragraph("3) <i>Post-hoc stickiness on LOL-v2 Syn:</i> Table I's 26.04 dB models used <i>w</i><sub>gdiv</sub>=0.005 (98.9% sat), and a gentle 10ep post-hoc <i>L</i><sub>btgd</sub> fine-tune only reached <i>H</i>=0.012; full from-scratch <i>L</i><sub>btgd</sub> training on <i>LOL-v2 Syn</i> remains future work.", S_BUL))
    story.append(Paragraph("4) <i>Small strict-14 sample:</i> With <i>n</i>=14 zero-overlap pairs, real-world cross-dataset transfer is preliminary; full retraining on the overlap-free 689-pair <i>LOL-v2 Real</i> split (0/100 internal overlap) is needed for firmer conclusions.", S_BUL))
    story.append(Paragraph("5) <i>Compute efficiency gap:</i> At matched 256×256 resolution, <i>L_RST</i> (42.75 GMACs) uses 2.7–5.9× more FLOPs than Retinexformer (15.57), HVI-CIDNet (7.57), and DarkIR-m (7.25).", S_BUL))
    story.append(Paragraph("6) <i>Short-budget scope:</i> Clean LOL-v1 scores trail long-schedule Transformers and ICCV 2025 CWNet [16]; Table I standard PSNR and ΔE<sub>76</sub> vs. Retinexformer are statistically non-significant.", S_BUL))

    story.append(Paragraph("VII. CONCLUSION", S_H1))
    story.append(Paragraph(
        "We diagnosed illumination-map collapse and fusion-gate saturation in multi-stream low-light enhancement, proving in Proposition 1 that unbounded negative mutual-information diversity places its unique global minimum at 1/3-balanced one-hot gates, biasing optimization toward binary switching. "
        "Replacing it with bounded target-entropy control (<i>L</i><sub>btgd</sub>, <i>H</i><sub>t</sub>=0.80) sits close to the idealized {0, ln 2} estimate 1−<i>H</i><sub>t</sub>/ln 2, drops near-one-hot saturation to 0.00% on <i>L_RST</i> (15 three-seed runs) and 0.07–0.23% on 32.56M HybridMIRNet CNN, and yields statistically significant <i>n</i>=50 robustness and structural gains (up to <i>p</i><sub>H</sub>=3.55×10<sup>−14</sup>). "
        "We also document post-hoc un-saturation stickiness on 98.9%-saturated <i>LOL-v2 Synthetic</i> checkpoints and an architecture-dependent heavy-noise reversal on the 32.56M CNN denoiser—providing an actionable diagnostic framework for auditing auxiliary modules alongside headline restoration metrics.",
        S_BODY,
    ))

    # ================== PAGE 8: FIG. 7 (Qualitative) + AI DISCLOSURE + REFS ==================
    story.append(NextPageTemplate("P8_QUAL"))
    story.append(PageBreak())
    story.extend(p8_band)
    story.append(FrameBreak())

    story.append(Paragraph("ACKNOWLEDGMENT &amp; AI TOOL DISCLOSURE", S_H1))
    ai_txt = (
        "<b>Use of AI Tools.</b> <i>Google Gemini / Antigravity</i> assisted with drafting and editing prose across Sections I–VII, "
        "formatting PDF/LaTeX layouts, and writing plotting/evaluation scripts (<i>scripts/</i>). "
        "<i>Anthropic Claude</i> was used for simulated peer-review critique of earlier manuscript drafts. "
        "All research objectives, experimental configurations, training executions, mathematical checks, and final claims were reviewed and verified by the authors."
    )
    if double_blind:
        story.append(Paragraph(ai_txt, S_BODY))
    else:
        story.append(Paragraph(
            "<b>Acknowledgment.</b> Computing facilities were provided by the Department of Computer Science and Engineering, IIIT Sonepat, Haryana, India.<br/>" + ai_txt,
            S_BODY,
        ))

    story.append(Paragraph("REFERENCES", S_H1))
    refs = [
        '[1] E. H. Land, "The Retinex theory of color vision," <i>Sci. Am.</i>, vol. 237, no. 6, pp. 108–129, 1977.',
        '[2] X. Guo, Y. Li, and H. Ling, "LIME: Low-light image enhancement via illumination map estimation," <i>IEEE Trans. Image Process.</i>, vol. 26, no. 2, pp. 982–993, 2017.',
        '[3] S. W. Zamir et al., "Learning enriched features for real image restoration and enhancement," in <i>Proc. ECCV</i>, 2020, pp. 492–511.',
        '[4] S. W. Zamir et al., "Restormer: Efficient Transformer for high-resolution image restoration," in <i>Proc. CVPR</i>, 2022, pp. 5728–5739.',
        '[5] C. Wei et al., "Deep Retinex decomposition for low-light enhancement," in <i>Proc. BMVC</i>, 2018.',
        '[6] Y. Zhang, J. Zhang, and X. Guo, "Kindling the darkness: A practical low-light image enhancer," in <i>Proc. ACM MM</i>, 2019, pp. 1632–1640.',
        '[7] W. Wu et al., "URetinex-Net: Retinex-based deep unfolding network for low-light image enhancement," in <i>Proc. CVPR</i>, 2022, pp. 5901–5910.',
        '[8] C. Guo et al., "Zero-reference deep curve estimation for low-light image enhancement," in <i>Proc. CVPR</i>, 2020, pp. 1780–1789.',
        '[9] C. Li, C. Guo, and C. C. Loy, "Learning to enhance low-light image via zero-reference deep curve estimation," <i>IEEE TPAMI</i>, vol. 44, no. 8, pp. 4225–4238, 2022.',
        '[10] S. W. Zamir et al., "Learning enriched features for fast image restoration and enhancement," <i>IEEE TPAMI</i>, vol. 45, no. 2, pp. 1934–1948, 2023.',
        '[11] X. Xu et al., "SNR-aware low-light image enhancement," in <i>Proc. CVPR</i>, 2022, pp. 17714–17724.',
        '[12] Y. Cai et al., "Retinexformer: One-stage Retinex-based Transformer for low-light image enhancement," in <i>Proc. ICCV</i>, 2023, pp. 12504–12513.',
        '[13] J. Bai, Y. Yin, Q. He, Y. Li, and X. Zhang, "RetinexMamba: Retinex-based Mamba for low-light image enhancement," <i>arXiv:2405.03349</i>, 2024.',
        '[14] Q. Yan et al., "HVI: A new color space for low-light image enhancement," in <i>Proc. CVPR</i>, 2025.',
        '[15] D. Feijoo, J. C. Benito, Á. García, and M. V. Conde, "DarkIR: Robust low-light image restoration," in <i>Proc. CVPR</i>, 2025.',
        '[16] T. Zhang et al., "CWNet: Causal wavelet network for low-light image enhancement," in <i>Proc. ICCV</i>, 2025.',
        '[17] Y. Jiang et al., "EnlightenGAN: Deep light enhancement without paired supervision," <i>IEEE TIP</i>, vol. 30, pp. 2340–2349, 2021.',
        '[18] J. Hou et al., "Global structure-aware diffusion process for low-light image enhancement," in <i>Proc. NeurIPS</i>, 2023.',
    ]
    for i, r in enumerate(refs):
        story.append(Paragraph(r, S_REF))
        if i == 5:
            story.append(FrameBreak())

    doc.build(story)
    print(f"Built {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | pages={doc.page} | double_blind={double_blind}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Paper_Focused_IEEE.pdf")
    ap.add_argument("--double-blind", action="store_true")
    args = ap.parse_args()
    build(args.out, args.double_blind)
