"""Build Paper_Focused_IEEE.pdf: Focused 6-Page IEEE Conference Diagnostic Study.

Clean A4 IEEE conference style (no custom running header/footer/page numbers), 400-DPI
Computer-Modern LaTeX equations, Proof of Proposition 1, large print-readable figures
(Fig. 1 minimal, Fig. 3 reference-line plot, Fig. 4 2-panel, Fig. 5 5-col without L_MIR),
exact reproducible recipes, named-tool AI disclosure, scrubbed double-blind metadata,
and --no-table4 flag to omit Table IV cleanly when cross-architecture runs are pending.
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

S_TITLE = ParagraphStyle("Title", fontName="Times-Bold", fontSize=15.5, leading=18.2, alignment=TA_CENTER, textColor=INK, spaceAfter=4)
S_AUTH = ParagraphStyle("Auth", fontName="Times-Roman", fontSize=10.2, leading=12.4, alignment=TA_CENTER, textColor=INK, spaceAfter=2)
S_AFF = ParagraphStyle("Aff", fontName="Times-Italic", fontSize=8.3, leading=10.1, alignment=TA_CENTER, textColor=MUTED, spaceAfter=2)
S_ABS = ParagraphStyle("Abs", fontName="Times-Roman", fontSize=8.6, leading=10.35, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.8)
S_H1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=9.6, leading=11.6, alignment=TA_CENTER, textColor=NAVY, spaceBefore=6.0, spaceAfter=2.5, keepWithNext=True)
S_H2 = ParagraphStyle("H2", fontName="Times-BoldItalic", fontSize=8.9, leading=10.7, alignment=TA_LEFT, textColor=INK, spaceBefore=4.3, spaceAfter=1.8, keepWithNext=True)
S_BODY = ParagraphStyle("Body", fontName="Times-Roman", fontSize=8.75, leading=10.35, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.15)
S_BUL = ParagraphStyle("Bul", fontName="Times-Roman", fontSize=8.55, leading=10.1, alignment=TA_JUSTIFY, textColor=INK, leftIndent=11, firstLineIndent=-7, spaceAfter=1.6)
S_PROP = ParagraphStyle("Prop", fontName="Times-Roman", fontSize=7.45, leading=8.85, alignment=TA_JUSTIFY, textColor=INK, leftIndent=2, rightIndent=2)
S_TCAP = ParagraphStyle("TCap", fontName="Times-Bold", fontSize=7.65, leading=9.15, alignment=TA_CENTER, textColor=NAVY, spaceBefore=2.0, spaceAfter=2.0, keepWithNext=True)
S_TNOTE = ParagraphStyle("TNote", fontName="Times-Italic", fontSize=6.75, leading=8.0, alignment=TA_LEFT, textColor=MUTED, spaceBefore=1.5, spaceAfter=2.4)
S_FCAP = ParagraphStyle("FCap", fontName="Times-Roman", fontSize=7.55, leading=9.1, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=2.0, spaceAfter=2.0)
S_REF = ParagraphStyle("Ref", fontName="Times-Roman", fontSize=7.35, leading=8.85, alignment=TA_JUSTIFY, textColor=INK, leftIndent=13, firstLineIndent=-13, spaceAfter=1.2)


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
    key = hashlib.md5(f"f4:{rel_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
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


def eq_img_row(rel_path: str, num: int, max_w: float = COL_W - 0.34 * inch, max_h: float = 0.42 * inch):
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
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def ieee_tbl(data, col_widths, bold_rows=None, font_size=6.55, vpad=1.75, align_cols=None):
    bold_rows = set(bold_rows or [])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    st = [
        ("BACKGROUND", (0, 0), (-1, 0), SLATE),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), font_size),
        ("LEADING", (0, 0), (-1, 0), font_size + 1.5),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, NAVY),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 1), (-1, -1), font_size),
        ("LEADING", (0, 1), (-1, -1), font_size + 1.4),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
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
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.8),
    ]))
    return KeepTogether([Spacer(1, 2.2), t, Spacer(1, 2.5)])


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


def build(out_name: str = "Paper_Focused_IEEE.pdf", double_blind: bool = False, include_table4: bool = True):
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
    syn = load_json("Results/lolv2syn_multiseed_1x_audit.json")
    mtta = load_json("Results/matched_tta_comparison.json")
    hmir = load_json("Results/hybridmirnet_32m_btgd.json")
    hmir_done = bool(hmir and all(k in hmir for k in ("HMIR_IsupOnly", "HMIR_Unbounded", "HMIR_Bounded080")))
    show_t4 = include_table4 and hmir_done  # Never emit an 'in progress' Table IV in submit mode!
    show_t4_note = include_table4 and not hmir_done

    # Clean, print-readable assets
    fig1_band = [
        fig_box(
            "paper_figures/focused/fig01_arch_simple.png",
            "Fig. 1. Four-stage multi-stream architecture shared by HybridMIRNet (32.56M MIRNet CNN) and compact L_RST (2.89M Restormer U-Net): Stage 1 estimates illumination map L and 8 quadratic curves (74.3K params, 12.15 GMACs @ 600×400); Stage 2 restores I_il; Stage 3 fuses raw, backbone, and illumination streams via SNR-guided AFF; Stage 4 predicts residual ΔI.",
            width=CONTENT_W, max_h=2.05 * inch,
        ),
    ]

    s_l = syn["models_1x"]
    ema_p = float(np.mean([s_l[k]["standard"]["psnr"] for k in syn["seeds"]]))
    ema_s = float(np.mean([s_l[k]["standard"]["ssim"] for k in syn["seeds"]]))
    ema_lp = float(np.mean([s_l[k]["standard"]["lpips"] for k in syn["seeds"]]))
    ema_gp = float(np.mean([s_l[k]["gt_mean"]["psnr"] for k in syn["seeds"]]))
    n_s = syn["n_seeds"]

    rf8 = mtta["lolv2_syn"]["Retinexformer_LOLv2Syn_Off"]["8x"]
    lrst8 = mtta["lolv2_syn"]["L_RST_Syn384_Ep40_Raw"]["8x"]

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
    for lbl, rows in g_defs:
        vp, vs, vl, vde = [g_stats(rows, "val35", k)[0] for k in ("psnr", "ssim", "lpips", "de76")]
        ep, es, el, ede = [g_stats(rows, "eval15", k)[0] for k in ("psnr", "ssim", "lpips", "de76")]
        hm, _ = g_stats(rows, "val35", "pixel_ent")
        hmu, _ = g_stats(rows, "val35", "mean_branch_ent")
        sat, _ = g_stats(rows, "val35", "pct_max_gt_095")
        ws = float(np.mean([np.mean(r["val35"]["ws_std"]) for r in rows]))
        t2_rows.append([
            lbl,
            f"{vp:.2f} / {vs:.4f} / {vl:.4f} / {vde:.2f}",
            f"{ep:.2f} / {es:.4f} / {el:.4f} / {ede:.2f}",
            f"{hm:.3f}", f"{hmu:.3f}", f"{sat:.2f}%", f"{ws:.3f}",
        ])

    tbl12_band = [
        Paragraph("TABLE I: Supporting Multi-Stream Backbone Benchmark (Matched 256×256 GMACs, Zero-Leakage LOL-v2 Synthetic)", S_TCAP),
        ieee_tbl(t1_data, [2.02 * inch, 0.56 * inch, 0.78 * inch, 1.76 * inch, 0.66 * inch, 1.24 * inch], bold_rows=[6, 7], font_size=6.5, vpad=1.7),
        Paragraph("*SNR-Net repo default nframes=5 uses 39.12M params; paper reports 4.01M. †thop at 256×256 (matching DarkIR/HVI/RF resolution); 600×400 counts are 156.6 (L_RST) and 1,861.6 (D) GMACs. ‡Supporting context only: trained with our earlier unbounded w_gdiv=0.005 (NOT L_btgd); train_gate_reg drifted to −1.040 (val −1.005 vs. −ln 3=−1.099). CWNet [16] (ICCV'25) reports 27.39/0.901 on LOL-v1 and 21.65/0.860 on LOL-v2 Real.", S_TNOTE),
        Spacer(1, 5),
        Paragraph("TABLE II: Matched Three-Seed Gate-Entropy Control on L_RST (30 Epochs @ 128×128, LOL-split/train)", S_TCAP),
        ieee_tbl(t2_rows, [1.58 * inch, 1.56 * inch, 1.56 * inch, 0.62 * inch, 0.48 * inch, 0.64 * inch, 0.58 * inch], bold_rows=[4, 5], font_size=6.5, vpad=1.7),
        Paragraph("All arms share w_isup=0.5, w_iaux=0.2 (val35 L std 0.0004→0.065). *s456 uses converged ep. 30 (peak-PSNR selected noisy ep. 10: 21.90 dB / 0.824 SSIM / H=1.087, 0.0% sat). Per-pixel 0.55 reaches 0.01% max>0.95 on eval15.", S_TNOTE),
    ]

    fig23_band = [
        fig_box(
            "Results/phase2_diag_btgd.png",
            "Fig. 2. (a) Illumination map L(x) distribution (40ep baseline vs. Retinex supervision: per-image spatial std 0.0098→0.0468, 4.8×). (b) L_RST spatial gate weight maps (R=Raw, G=Backbone, B=Illum, eval15 #780) and val35 pixel-entropy histograms (s42): IsupOnly stays nearly flat grey; unbounded L_gdiv posterizes toward binary; mean H_t=0.55 splits near {0, ln 2}; mean H_t=0.80 yields continuous three-branch routing.",
            width=CONTENT_W, max_h=2.70 * inch,
        ),
        Spacer(1, 6),
        fig_box(
            "paper_figures/focused/btgd_ht_curve_clean.png",
            "Fig. 3. Three-seed target-entropy control on L_RST (30ep, seeds 42/123/456). Only arms with an explicit target H_t (Mean 0.55, Mean 0.80*, Per-pixel 0.55) are plotted against H_t; Unbounded L_gdiv and unregularized IsupOnly (which have no target) appear as horizontal reference lines. (a) Measured H follows ideal H=H_t; (b) saturation is close to the idealized {0, ln 2} estimate 1−H_t/ln 2; (c) clean PSNR remains within seed noise.",
            width=CONTENT_W, max_h=2.05 * inch,
        ),
    ]

    tr = tr_r["summary_3seed"]
    t3_rows = [["Arm (30ep, 3 seeds)", "strict-14 (P / S / L)", "LOL-v2 Syn (P / S)", "eval15 Gauss σ=0.05 (P±std / S / L / ΔE)", "eval15 Dark ×0.5 (P / S)"]]
    for key, lbl in [
        ("IsupOnly", "IsupOnly (unreg.)"),
        ("Unbounded", "Unbounded L_gdiv"),
        ("Bounded055", "L_btgd Mean 0.55"),
        ("Bounded080_ep30s456", "L_btgd Mean 0.80*"),
        ("PerPixel055", "L_btgd,px Per-Px 0.55"),
    ]:
        a = tr[key]
        t3_rows.append([
            lbl,
            f"{a['strict14']['psnr']['mean']:.2f} / {a['strict14']['ssim']['mean']:.4f} / {a['strict14']['lpips']['mean']:.4f}",
            f"{a['lolv2_syn']['psnr']['mean']:.2f} / {a['lolv2_syn']['ssim']['mean']:.4f}",
            f"{a['eval15_gauss005']['psnr']['mean']:.2f}±{a['eval15_gauss005']['psnr']['std']:.2f} / {a['eval15_gauss005']['ssim']['mean']:.4f} / {a['eval15_gauss005']['lpips']['mean']:.4f} / {a['eval15_gauss005']['de76']['mean']:.2f}",
            f"{a['eval15_dark05']['psnr']['mean']:.2f} / {a['eval15_dark05']['ssim']['mean']:.4f}",
        ])

    t3_note = (
        "Fixed-seed Gaussian noise (σ=0.05) and 0.5× darkening on eval15 (n=15). Per-Px 0.55 edges Gauss PSNR (14.31 vs. 14.30 dB, 2.3× higher seed std), "
        "while Mean 0.80 leads SSIM (0.2070), LPIPS (1.0419), ΔE₇₆ (29.08), and lowest seed std (±0.35 dB). "
        "One IsupOnly seed (14.62 dB) exceeds all three Mean 0.80 seeds (13.92–14.61 dB); +0.23 dB vs. IsupOnly lies within seed variation."
    )

    ab_tbl_num = "V" if show_t4 else "IV"
    spec_tbl_num = "VI" if show_t4 else "V"

    t5_rows = [
        ["Config (15ep @ 128, 3 seeds: 42/123/456)", "val35 (P / S / L)", "eval15 (P / S / L)", "Seed Spread", "vs. D (val35 LPIPS p_H)"],
        ["B: MIRNet backbone only", "20.96 / 0.832 / 0.275", "19.26 / 0.780 / 0.288", "—", "8.15×10⁻¹⁰ * (34/35)"],
        ["C: Sequential (no AFF)", "20.37 / 0.822 / 0.250", "19.18 / 0.781 / 0.261", "2.19 dB range", "unstable baseline"],
        ["D: Full Hybrid (with AFF)", "20.99 / 0.836 / 0.225", "19.23 / 0.789 / 0.244", "—", "— (reference)"],
        ["E: Curve-free + AFF", "21.23 / 0.837 / 0.234", "19.30 / 0.788 / 0.249", "±0.14 dB std", "1.27×10⁻³ * (26/35)"],
        ["F: Uniform 1/3 Avg. fusion", "20.16 / 0.829 / 0.230", "18.60 / 0.784 / 0.251", "±0.56 dB std", "1.64×10⁻⁴ * (29/35)"],
        ["G: 1×1 Concat fusion", "19.95 / 0.826 / 0.237", "18.70 / 0.783 / 0.255", "±0.64 dB std", "1.15×10⁻⁸ * (34/35)"],
    ]

    tbl345_band = [
        Paragraph("TABLE III: Three-Seed Transfer and Corruption Robustness (All Trained on LOL-split/train, 30 Epochs)", S_TCAP),
        ieee_tbl(t3_rows, [1.34 * inch, 1.24 * inch, 0.94 * inch, 2.34 * inch, 1.16 * inch], bold_rows=[4], font_size=6.45, vpad=1.6),
        Paragraph(t3_note, S_TNOTE),
    ]
    if show_t4:
        t4_rows = [["HybridMIRNet Config D (20ep @ 128, s42)", "val35 (P / S / L)", "eval15 (P / S / L)", "L_std", "H (/1.099)", "max>0.95", "ws std"]]
        for k, lbl in [("HMIR_IsupOnly", "HMIR IsupOnly (unreg.)"), ("HMIR_Unbounded", "HMIR Unbounded L_gdiv"), ("HMIR_Bounded080", "HMIR L_btgd Mean 0.80")]:
            rec = hmir[k]
            rec_use = hmir.get(f"{k}_ep20", rec) if (k == "HMIR_Bounded080" and rec["val35"]["pixel_ent"] > 0.95 and f"{k}_ep20" in hmir) else rec
            rv, re_ = rec_use["val35"], rec_use["eval15"]
            ws = float(np.mean(rv["ws_std"]))
            t4_rows.append([
                lbl,
                f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f}",
                f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f}",
                f"{rv['L_std']:.4f}", f"{rv['pixel_ent']:.3f}", f"{rv['pct_max_gt_095']:.2f}%", f"{ws:.3f}",
            ])
        tbl345_band.extend([
            Spacer(1, 5),
            Paragraph("TABLE IV: Cross-Architecture Check on Full 32.56M HybridMIRNet CNN (20 Epochs @ 128×128, s42)", S_TCAP),
            ieee_tbl(t4_rows, [1.86 * inch, 1.26 * inch, 1.26 * inch, 0.66 * inch, 0.66 * inch, 0.68 * inch, 0.64 * inch], bold_rows=[3], font_size=6.45, vpad=1.6),
            Paragraph("Tests identical illumination supervision and L_btgd terms on the 11.3× larger MIRNet CNN backbone (Config D, lr=2e-4, batch 2×4, grad-checkpointing) on LOL-split/train→val35.", S_TNOTE),
        ])

    tbl345_band.extend([
        Spacer(1, 5),
        Paragraph(f"TABLE {ab_tbl_num}: Controlled 15-Epoch Three-Seed Architectural Ablations (Pre-CF Baseline; Holm-Bonferroni Tests)", S_TCAP),
        ieee_tbl(t5_rows, [1.88 * inch, 1.24 * inch, 1.24 * inch, 0.96 * inch, 1.70 * inch], bold_rows=[3], font_size=6.45, vpad=1.6),
        Paragraph("Two-sided Holm-Bonferroni p_H on 3-seed image-averaged n=35 val35 pairs. D vs. B PSNR p_H=0.942 (ns); D beats F/G PSNR by +0.83/+1.04 dB (p_H≤1.04×10⁻⁴).", S_TNOTE),
    ])

    fig45_band = [
        fig_box(
            "paper_figures/focused/fig11_ablation_clean.png",
            "Fig. 4. Controlled 15-epoch three-seed ablations (B–G): (a) PSNR and (b) LPIPS on val35 and eval15 showing adaptive AFF outperforms uniform 1/3 averaging and 1×1 concatenation. Overlap-affected LOL-v2 Real bars are excluded; unbiased transfer is reported on strict-14 in Table III.",
            width=CONTENT_W, max_h=2.55 * inch,
        ),
        Spacer(1, 6),
        fig_box(
            "paper_figures/focused/fig05_qualitative_clean.png",
            "Fig. 5. Zoomed qualitative comparisons on LOL eval15 (#146, #780) and zero-overlap LOL-v2 strict-14 (#00705): Raw Input, HybridMIRNet (32.56M), L_RST (2.89M), official Retinexformer (LOL-v1), and reference Ground Truth.",
            width=CONTENT_W, max_h=2.95 * inch,
        ),
    ]

    h_fig1 = _measure_h(fig1_band, CONTENT_W) + 0.10 * inch
    h_t12 = _measure_h(tbl12_band, CONTENT_W) + 0.10 * inch
    h_f23 = _measure_h(fig23_band, CONTENT_W) + 0.10 * inch
    h_t345 = _measure_h(tbl345_band, CONTENT_W) + 0.10 * inch
    h_f45 = _measure_h(fig45_band, CONTENT_W) + 0.10 * inch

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
        subject="",
        keywords="",
        creator="",
        producer="" if double_blind else "ReportLab",
    )
    doc.addPageTemplates([
        PageTemplate("P1", [f_hdr, f_p1l, f_p1r], onPage=draw_p1_rule),
        _make_topwide_tpl("P2_FIG1", h_fig1, blank_page),
        _make_topwide_tpl("P3_TBL12", h_t12, blank_page),
        _make_topwide_tpl("P4_FIG23", h_f23, blank_page),
        _make_topwide_tpl("P5_TBL345", h_t345, blank_page),
        _make_topwide_tpl("P6_FIG45", h_f45, blank_page),
        PageTemplate("P7", [f_l, f_r], onPage=blank_page),
    ])

    tt = {t["test"]: t for t in syn["wilcoxon_holm_ema_vs_rf"]}
    k_p = [v for k, v in tt.items() if "std psnr" in k][0]
    k_s = [v for k, v in tt.items() if "std ssim" in k][0]
    k_l = [v for k, v in tt.items() if "std lpips" in k][0]
    k_de = [v for k, v in tt.items() if "std de76" in k][0]
    k_gp = [v for k, v in tt.items() if "gt psnr" in k][0]
    k_gs = [v for k, v in tt.items() if "gt ssim" in k][0]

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

    abs_scope = (
        "evaluated across 15 matched three-seed runs on lightweight Restormer-hybrid <i>L_RST</i> (2.89M) and replicated on 32.56M HybridMIRNet. "
        if show_t4 else
        "evaluated across 15 matched three-seed runs on lightweight Restormer-hybrid <i>L_RST</i> (2.89M). "
    )
    story.append(Paragraph(
        "<b><i>Abstract</i>—Multi-stream Retinex enhancement networks frequently exhibit two silent internal failure modes: "
        "auxiliary illumination maps collapse to flat scalars, and adaptive fusion gates either stay nearly uniform or saturate into near-binary switches under negative mutual-information diversity penalties. "
        "We diagnose both pathologies analytically and prove that unbounded mutual-information gating places its unique global minimum at one-hot gates, biasing optimization toward saturation. "
        "We introduce a bounded target-entropy regularizer (<i>L</i><sub>btgd</sub>) alongside explicit Retinex illumination supervision, "
        + abs_scope +
        "Illumination supervision expands per-image spatial variance 4.8×, while setting target entropy above ln 2 yields 0.0% gate saturation across all three seeds and avoids the lower noise robustness observed for unbounded gating, with comparable clean fidelity to unregularized illumination supervision.</b>",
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
        "Second, our initial negative mutual-information gate diversity loss (<i>L</i><sub>gdiv</sub>) places its optimum at near-binary one-hot branch weights, biasing optimization toward hard switching that can amplify raw-branch sensor noise.",
        S_BODY,
    ))
    story.append(Paragraph(
        "Rather than bundling unrelated post-processing, weight-merging, or downstream detection pipelines, this diagnostic study focuses strictly on analyzing and controlling these internal collapse mechanisms under leakage-free evaluation protocols. Our contributions are threefold:",
        S_BODY,
    ))
    story.append(Paragraph("• <b>Collapse diagnosis and Proposition 1 (with proof):</b> We prove that unbounded <i>L</i><sub>gdiv</sub> attains its unique global minimum at 1/3-balanced one-hot gates (favoring saturation), and derive the idealized {0, ln 2} estimate 1−<i>H</i><sub>t</sub>/ln 2 for mean-entropy targeting.", S_BUL))
    story.append(Paragraph("• <b>Bounded target-entropy gate control (<i>L</i><sub>btgd</sub>):</b> Replacing unbounded <i>L</i><sub>gdiv</sub> with quadratic target-entropy control yields 0.0% saturation empirically when <i>H</i><sub>t</sub>&gt;ln 2 across 15 matched three-seed runs on <i>L_RST</i>, including a causal per-pixel probe (<i>L</i><sub>btgd,px</sub>).", S_BUL))
    story.append(Paragraph("• <b>Leakage-free auditing and trade-off analysis:</b> We audit train/test MD5 overlap, report unified 256×256 efficiency–accuracy tables including 2025 baselines, and evaluate clean, transfer, and sensor-noise regimes—reporting clean parity with <i>IsupOnly</i> and small noise margins transparently as diagnostic findings.", S_BUL))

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
        "Our study isolates those internal dynamics directly using reproducible multi-seed controls.",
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
    story.append(eq_img_row("paper_figures/focused/eq1_isup.png", 1, max_h=0.42 * inch))
    story.append(eq_img_row("paper_figures/focused/eq2_iaux_snr.png", 2, max_h=0.33 * inch))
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
    story.append(eq_img_row("paper_figures/focused/eq3_btgd.png", 3, max_h=0.32 * inch))
    story.append(eq_img_row("paper_figures/focused/eq4_btgd_px.png", 4, max_h=0.32 * inch))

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
        "<i>Controlled Gate-Ablation Recipe.</i> All 15 controlled gate-entropy runs train <i>L_RST</i> for <b>30 epochs</b> at 128×128 crops (batch 4, grad-accum 2, AdamW lr=3×10<sup>−4</sup>, cosine decay to 10<sup>−6</sup>, 2-epoch warmup, AMP FP16) with Charbonnier+SSIM, <i>w</i><sub>isup</sub>=0.5, <i>w</i><sub>iaux</sub>=0.2, and seeds {42, 123, 456}. "
        + ("Cross-architecture checking trains 32.56M <b>HybridMIRNet</b> Config D for 20 epochs @ 128×128 (batch 2, grad-accum 4, gradient checkpointing, lr=2×10<sup>−4</sup>, seed 42) on the identical split." if show_t4 else ""),
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Exact Supporting LOL-v2 Synthetic Lineage.</i> Prior to <i>LOL-v2 Synthetic</i> fine-tuning, <i>L_RST</i> was pretrained on LOL-v1 <i>LOL_split/train</i> (450 pairs, zero <i>eval15</i>/<i>LOL-v2 Syn</i> data; 128→256² @ 180ep + 120ep, Charbonnier+SSIM, <i>w</i><sub>color</sub>=0), fine-tuned on <i>LOL-v2 Syn</i> 850/50 at 256² (250ep, lr=2×10<sup>−4</sup>, batch 4×2), and further fine-tuned for <b>10 epochs</b> at lr=2×10<sup>−5</sup>→10<sup>−6</sup> (best <i>val50</i> ep. 2: 24.95 dB). "
        "Final 384×384 zero-crop DDP runs (batch 2×2 on 2×T4, lr=5×10<sup>−5</sup>, EMA=0.995, <i>w</i><sub>isup</sub>=0.1, <i>w</i><sub>iaux</sub>=0.05, <b><i>w</i><sub>gdiv</sub>=0.005, NOT <i>L</i><sub>btgd</sub></b>) ran <b>109 epochs</b> for seed 42 (best raw ep. 40, best EMA ep. 80) and <b>65 epochs</b> for seed 123 (best raw ep. 20, best EMA ep. 25), strictly selected on <i>val50</i>. "
        "Table I is supporting backbone context, not empirical evidence for <i>L</i><sub>btgd</sub>.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Metrics and Statistics.</i> Alongside PSNR, SSIM, AlexNet LPIPS, and CIELAB ΔE<sub>76</sub>, we log illumination std <i>L</i><sub>std</sub>, mean pixel entropy <i>H</i>, global branch entropy <i>H<sub>μ</sub></i>, near-one-hot fraction (max<sub>b</sub> <i>W<sub>s,b</sub></i>&gt;0.95), and mean branch spatial std (<i>ws</i> std). "
        "Pairwise tests use two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction (<i>p</i><sub>H</sub>).",
        S_BODY,
    ))

    # ================== PAGE 3: TABLE I & II + RESULTS A & B ==================
    story.append(NextPageTemplate("P3_TBL12"))
    story.append(PageBreak())
    story.extend(tbl12_band)
    story.append(FrameBreak())

    story.append(Paragraph("V. EXPERIMENTAL RESULTS", S_H1))
    story.append(Paragraph("<i>A. Supporting Multi-Stream Backbone Context (LOL-v2 Syn)</i>", S_H2))
    story.append(Paragraph(
        f"Table I places compact <i>L_RST</i> (2.89M) alongside official Retinexformer [12] and published 2025 architectures [14], [15] on the matched 256×256 GMAC scale. "
        f"Efficiency is reported transparently: Retinexformer (15.57 GMACs), DarkIR-m (7.25 GMACs), and HVI-CIDNet (7.57 GMACs) are lighter in FLOPs than <i>L_RST</i> (42.75 GMACs). "
        f"In accuracy, <i>L_RST</i> EMA ({n_s}-seed 1× mean: {ema_p:.2f} dB / {ema_s:.4f} SSIM / {ema_lp:.4f} LPIPS) exceeds published DarkIR-m (25.54 / 0.934) and HVI-CIDNet (25.71 / 0.942, GT-PSNR 29.56 vs. {ema_gp:.2f}).",
        S_BODY,
    ))
    story.append(Paragraph(
        f"Under exact matched 1× single-pass inference (<i>n</i>=100, {n_s} seeds), <i>L_RST</i> EMA beats official Retinexformer on <b>4/6 Holm-Bonferroni tests</b>: "
        f"SSIM ({k_s['ours']:.4f} vs. {k_s['ref']:.4f}, <i>p</i><sub>H</sub>={_fmt_p(k_s['p_holm'])}, {k_s['wins']}), "
        f"LPIPS ({k_l['ours']:.4f} vs. {k_l['ref']:.4f}, <i>p</i><sub>H</sub>={_fmt_p(k_l['p_holm'])}, {k_l['wins']}), "
        f"GT-PSNR ({k_gp['ours']:.2f} vs. {k_gp['ref']:.2f} dB, <i>p</i><sub>H</sub>={_fmt_p(k_gp['p_holm'])}, {k_gp['wins']}), and "
        f"GT-SSIM ({k_gs['ours']:.4f} vs. {k_gs['ref']:.4f}, <i>p</i><sub>H</sub>={_fmt_p(k_gs['p_holm'])}, {k_gs['wins']}). "
        f"Standard PSNR (+{k_p['ours']-k_p['ref']:.2f} dB, <i>p</i><sub>H</sub>={_fmt_p(k_p['p_holm'])}, ns, {k_p['wins']}) and ΔE<sub>76</sub> (<i>p</i><sub>H</sub>={_fmt_p(k_de['p_holm'])}, ns, {k_de['wins']}) are non-significant. "
        "Note that training logs show <i>w</i><sub>gdiv</sub>=0.005 pushed <i>train_gate_reg</i> to −1.040 (val −1.005, close to −ln 3=−1.099), confirming these runs belong to the unbounded regime rather than <i>L</i><sub>btgd</sub>.",
        S_BODY,
    ))

    story.append(Paragraph("<i>B. Gate-Collapse Diagnosis and 15-Run Entropy Control</i>", S_H2))
    story.append(Paragraph(
        "Table II and Figs. 2–3 test Proposition 1 empirically across 15 matched three-seed runs. "
        "First, illumination supervision alone cures flat <i>L</i> maps: on 40-epoch HybridMIRNet, per-image spatial std expands 4.8× (0.0098→0.0468, Fig. 2(a)). "
        "On 20-epoch single-term ablations on <i>L_RST</i> (s42), <i>L</i><sub>isup</sub>+<i>L</i><sub>iaux</sub> accounts for the full variance recovery (0.0004→0.0681), whereas adding SNR+attention without illumination supervision leaves <i>L</i> flat (0.0006).",
        S_BODY,
    ))
    story.append(Paragraph(
        "Second, unbounded <i>L</i><sub>gdiv</sub> collapses consistently to near-binary one-hot switches on every seed (<i>H</i>=0.033, 94.0% max&gt;0.95, Fig. 2(b)), degrading SSIM (−0.0094 on <i>val35</i>) and LPIPS (+0.0086) relative to <i>IsupOnly</i>. "
        "Conversely, omitting gate diversity entirely (<i>IsupOnly</i>) leaves weights essentially flat (<i>H</i>=1.083/1.099, <i>ws</i> std 0.016)—confirming both ends of the collapse spectrum arise in practice.",
        S_BODY,
    ))
    story.append(Paragraph(
        "Third, bounded <i>L</i><sub>btgd</sub> follows target <i>H</i><sub>t</sub> accurately (Fig. 3(a)) while keeping global branch balance near optimal (<i>H<sub>μ</sub></i>=1.095–1.098 vs. ln 3=1.099). "
        "At <i>H</i><sub>t</sub>=0.55 (&lt;ln 2), measured max&gt;0.95 (23.5%) is <b>close to the idealized {0, ln 2} estimate</b> (20.7%), slightly above it because real softmax pixels do not sit strictly at {0, ln 2} and max&gt;0.95 includes near-one-hot pixels with <i>H</i>(<i>p</i>)≤0.23 nats rather than exact <i>H</i>=0. "
        "Raising <i>H</i><sub>t</sub>=0.80 (&gt;ln 2) yields <b>0.00% saturation on all three seeds</b> with smooth routing (<i>ws</i> std 0.209 vs. 0.016 flat). "
        "Per-pixel <i>L</i><sub>btgd,px</sub> (0.55) causally confirms the bimodal mechanism by reducing max&gt;0.95 783× (23.5%→0.03% <i>val35</i>, 0.01% <i>eval15</i>), trading ~0.18 dB clean PSNR relative to flexible mean-entropy <i>L</i><sub>btgd</sub>.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Checkpoint-Selection Note.</i> On seed 456 of <i>H</i><sub>t</sub>=0.80, peak-PSNR selection picked a transient noisy Epoch 10 spike (21.90 dB / 0.824 SSIM / <i>H</i>=1.087) before entropy converged; Table II reports converged Epoch 30 (<i>H</i>=0.814, 0.0% sat), matching seeds 42 and 123.",
        S_BODY,
    ))

    # ================== PAGE 4: FIG 2 & 3 + RESULTS C, D, E ==================
    story.append(NextPageTemplate("P4_FIG23"))
    story.append(PageBreak())
    story.extend(fig23_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>C. Transfer and Sensor-Noise Assessment</i>", S_H2))
    story.append(Paragraph(
        "Table III evaluates whether bounded entropy provides downstream benefit beyond healthier gate maps. "
        "On <b>clean</b> in-domain splits (Table II), <i>L</i><sub>btgd</sub> and <i>IsupOnly</i> perform closely (within 0.11 dB; overlapping error bars in Fig. 3(c)). "
        "On clean cross-dataset transfer, Mean 0.55 edges <i>strict-14</i> SSIM (0.7999 vs. 0.7985) and <i>LOL-v2 Syn</i> PSNR (17.49 vs. 17.39), whereas <i>IsupOnly</i> slightly leads <i>strict-14</i> LPIPS (0.2319 vs. 0.2360) and 0.5× darkening SSIM (0.7806 vs. 0.7726).",
        S_BODY,
    ))
    story.append(Paragraph(
        "Under <b>Gaussian sensor noise (σ=0.05, eval15, n=15)</b>, unbounded hard-switching (94.0% sat) shows lower noise robustness in our runs (13.67±0.68 dB / 0.1832 SSIM / 1.0901 LPIPS, ΔE<sub>76</sub>=31.41). "
        "Mean 0.80 attains the lowest LPIPS (1.0419), ΔE<sub>76</sub> (29.08), best SSIM (0.2070), and lowest cross-seed std (±0.35 dB vs. ±0.68 <i>Unbounded</i> and ±0.82 <i>Per-Px</i>), while Per-Px 0.55 edges PSNR by 0.01 dB (14.31±0.82 vs. 14.30±0.35 dB). "
        "Compared with <i>IsupOnly</i> (14.07±0.57 dB; one seed reaches 14.62 dB, exceeding all three Mean 0.80 seeds), the +0.23 dB mean difference lies within seed variance and is reported as a slight trend rather than a conclusive advantage.",
        S_BODY,
    ))

    if show_t4:
        story.append(Paragraph("<i>D. Cross-Architecture Check on 32.56M HybridMIRNet</i>", S_H2))
        story.append(Paragraph(
            "Table IV reports the three core arms replicated on the 11.3× larger 32.56M HybridMIRNet CNN backbone (Config D, 20ep @ 128×128, s42), testing directly whether Proposition 1's collapse modes and entropy control generalize beyond Restormer-based <i>L_RST</i>.",
            S_BODY,
        ))
        sec_e_hdr = "<i>E. Multi-Stream Architectural Controls (15ep, 3 Seeds)</i>"
    else:
        sec_e_hdr = "<i>D. Multi-Stream Architectural Controls (15ep, 3 Seeds)</i>"

    story.append(Paragraph(sec_e_hdr, S_H2))
    story.append(Paragraph(
        f"Table {ab_tbl_num} and Fig. 4 isolate the multi-stream architectural components prior to entropy regularization (15 epochs, seeds {{42, 123, 456}}). "
        "Full Hybrid D lowers <i>val35</i> LPIPS relative to MIRNet-only B (0.225 vs. 0.275, <i>p</i><sub>H</sub>=8.15×10<sup>−10</sup>, 34/35 wins) while tying PSNR (20.99 vs. 20.96 dB, <i>p</i><sub>H</sub>=0.942, ns). "
        "Replacing adaptive AFF with uniform 1/3 averaging (Config F) or 1×1 concatenation (Config G) hurts both PSNR (−0.83 / −1.04 dB, <i>p</i><sub>H</sub>≤1.04×10<sup>−4</sup>) and LPIPS (<i>p</i><sub>H</sub>≤1.64×10<sup>−4</sup>). "
        "Sequential Config C without AFF exhibits high seed instability (2.19 dB range), while curve-free Config E trades LPIPS (0.234 vs. 0.225, <i>p</i><sub>H</sub>=1.27×10<sup>−3</sup>) for slightly higher PSNR (21.23 dB).",
        S_BODY,
    ))

    # ================== PAGE 5: TABLES III, (IV), V + SPEC + DISCUSSION ==================
    story.append(NextPageTemplate("P5_TBL345"))
    story.append(PageBreak())
    story.extend(tbl345_band)
    story.append(FrameBreak())

    t6_rows = [
        ["Component", "Exact Reproducible Spec"],
        ["L_RST Backbone", "3-scale Restormer U-Net; dim=48; blocks (2,3,4); heads (2,4,8)"],
        ["LOL-v1 Pretrain", "450 tr / 35 val35; 128→256² (180+120ep); w_gdiv=0.005"],
        ["LOL-v2 Syn FT", "850/50; 256² 250+10ep@2e-5; 384² (109/65ep)"],
        ["Gate Ablations", "450 tr / 35 val35; 128²; bs=4×2; 30ep; lr=3e-4; 3 seeds"],
    ]
    if show_t4:
        t6_rows.append(["HMIR 32M Check", "Config D (32.56M); 128²; bs=2×4; grad-ckpt; 20ep; lr=2e-4"])
    story.append(KeepTogether([
        Paragraph(f"TABLE {spec_tbl_num}: Architecture Specs &amp; Exact Training Recipes", S_TCAP),
        ieee_tbl(t6_rows, [0.98 * inch, COL_W - 0.98 * inch], bold_rows=[], font_size=6.05, vpad=1.6, align_cols={1: "LEFT"}),
        Paragraph("All controlled gate ablations share LOL_split/train (450 pairs) and fixed validation selection.", S_TNOTE),
    ]))

    story.append(Paragraph("VI. DISCUSSION AND LIMITATIONS", S_H1))
    story.append(Paragraph(
        "<b>Diagnostic takeaway.</b> Our evidence separates <i>internal collapse diagnostics</i> from <i>clean-benchmark PSNR gains</i>. "
        "Retinex illumination supervision (<i>L</i><sub>isup</sub>) fixes flat <i>L</i> maps (4.8× spatial std), while bounded target-entropy control (<i>L</i><sub>btgd</sub>, <i>H</i><sub>t</sub>=0.80) removes near-one-hot saturation (94.0%→0.00%) and lowers cross-seed variance under Gaussian noise (±0.35 vs. ±0.68 dB <i>Unbounded</i>) without harming clean fidelity.",
        S_BODY,
    ))
    story.append(Paragraph("<b>Limitations.</b> Key boundaries govern our claims:", S_BODY))
    story.append(Paragraph("1) <i>IsupOnly parity:</i> Unregularized <i>IsupOnly</i> matches or slightly edges <i>L</i><sub>btgd</sub> on clean paired splits, 0.5× darkening SSIM, and overlaps Mean 0.80 seeds under σ=0.05 noise (+0.23 dB lies within seed variance).", S_BUL))
    story.append(Paragraph("2) <i>Lineage mismatch on LOL-v2 Syn:</i> Table I's 26.04 dB <i>L_RST</i> model used <i>w</i><sub>gdiv</sub>=0.005 (<i>train_gate_reg</i>=−1.040) rather than <i>L</i><sub>btgd</sub>; re-training <i>LOL-v2 Syn</i> directly with <i>L</i><sub>btgd</sub> remains future work.", S_BUL))
    story.append(Paragraph("3) <i>Small strict-14 sample:</i> With <i>n</i>=14 zero-overlap pairs, real-world transfer is preliminary; retraining <i>L_RST</i> on the overlap-free 689-pair <i>LOL-v2 Real</i> split (0/100 internal overlap) is needed for firmer conclusions.", S_BUL))
    story.append(Paragraph("4) <i>Compute efficiency gap:</i> At matched 256×256 resolution, <i>L_RST</i> (42.75 GMACs) uses 2.8–5.9× more FLOPs than Retinexformer (15.57), HVI-CIDNet (7.57), and DarkIR-m (7.25).", S_BUL))
    story.append(Paragraph("5) <i>Short-budget scope:</i> Clean LOL-v1 scores trail long-schedule Transformers and ICCV 2025 CWNet [16]; Table I standard PSNR and ΔE<sub>76</sub> vs. Retinexformer are statistically non-significant.", S_BUL))
    if show_t4:
        story.append(Paragraph("6) <i>Architectural scope:</i> Findings cover two multi-branch Retinex families (Restormer-hybrid and MIRNet CNN), not yet non-Retinex or diffusion enhancers.", S_BUL))
    elif show_t4_note:
        story.append(Paragraph("6) <i>Cross-architecture check:</i> Empirical <i>L</i><sub>btgd</sub> validation in this draft rests on Restormer-hybrid <i>L_RST</i>; cross-architecture replication on 32.56M HybridMIRNet is excluded until finished.", S_BUL))
    else:
        story.append(Paragraph("6) <i>Architectural scope:</i> Empirical <i>L</i><sub>btgd</sub> validation in this study covers Restormer-hybrid <i>L_RST</i>; testing non-Retinex, CNN-only, and diffusion enhancers remains future work.", S_BUL))

    story.append(Paragraph("VII. CONCLUSION", S_H1))
    story.append(Paragraph(
        "We analyzed illumination-map collapse and fusion-gate saturation in multi-stream low-light enhancement, proving in Proposition 1 that unbounded negative mutual-information diversity places its unique global minimum at 1/3-balanced one-hot gates, biasing optimization toward binary switching. "
        "Our bounded target-entropy regularizer (<i>L</i><sub>btgd</sub>) controls gate entropy accurately across 15 matched three-seed runs on <i>L_RST</i>, sits close to the idealized {0, ln 2} estimate 1−<i>H</i><sub>t</sub>/ln 2, eliminates near-one-hot saturation empirically at <i>H</i><sub>t</sub>=0.80, and avoids the lower noise robustness observed for unbounded gating with the lowest cross-seed variance. "
        "We frame these findings as a diagnostic study—highlighting both clean parity with <i>IsupOnly</i> and remaining trade-offs—to encourage auditing auxiliary modules alongside headline benchmark metrics.",
        S_BODY,
    ))

    # ================== PAGE 6: FIG 4 & 5 + AI DISCLOSURE + REFERENCES ==================
    story.append(NextPageTemplate("P6_FIG45"))
    story.append(PageBreak())
    story.extend(fig45_band)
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
    for r in refs:
        story.append(Paragraph(r, S_REF))

    doc.build(story)
    print(f"Built {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | pages={doc.page} | double_blind={double_blind} | table4={show_t4}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Paper_Focused_IEEE.pdf")
    ap.add_argument("--double-blind", action="store_true")
    ap.add_argument("--no-table4", action="store_true")
    args = ap.parse_args()
    build(args.out, args.double_blind, include_table4=not args.no_table4)
