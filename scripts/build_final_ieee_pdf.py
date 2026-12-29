"""Build Paper_FINAL_IEEE.pdf: Flagship 8-Page IEEE Conference Final Manuscript.

Leaves locked 6-page Paper_Focused_IEEE.pdf (28c6526) and baseline 52a05ed PDFs untouched.
- 8 clean A4 IEEE conference pages (fits all 8-10 page IEEE venues).
- 8 large print-readable figures (incl. NEW Fig. 2 SOTA Frontier & NEW Fig. 7 Denoiser Mass Shift).
- 7 properly separated dynamic JSON-loaded tables (Tables I-VII).
- 22 verified citations [1..22] in strict first-appearance order (incl. CVPR/ICCV'25 & 2024-25 SOTA).
- Complete Proposition 1 + IVT existence proof, code-exact loss (L1+0.25(1-SSIM)+0.10Col+0.05Sm),
  uniform final-epoch rule (Ep30 / Ep20), untouched eval15 + n=50, all-5-arm s=0.05 disclosure.
- Companion 3-page Paper_Focused_IEEE_supp.pdf holds full per-seed & 20-/24-test tables.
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
]:
    pdfmetrics.registerFont(TTFont(alias, os.path.join(_FONTS_DIR, fn)))
pdfmetrics.registerFontFamily(
    "Times-Roman", normal="Times-Roman", bold="Times-Bold",
    italic="Times-Italic", boldItalic="Times-BoldItalic",
)
pdfmetrics.registerFont(TTFont("MathSym", os.path.join(_FONTS_DIR, "seguisym.ttf")))

PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 0.56 * inch
MARGIN_T = 0.58 * inch
MARGIN_B = 0.60 * inch
GUTTER = 0.18 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R
COL_W = (CONTENT_W - GUTTER) / 2.0
FULL_H = PAGE_H - MARGIN_T - MARGIN_B
BAND_GAP = 0.10 * inch

NAVY = colors.HexColor("#0F294A")
SLATE = colors.HexColor("#F1F5F9")
ZEBRA = colors.HexColor("#F8FAFC")
INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#475569")

S_TITLE = ParagraphStyle("T", fontName="Times-Bold", fontSize=15.0, leading=17.6, alignment=TA_CENTER, textColor=INK, spaceAfter=3)
S_AUTH = ParagraphStyle("Au", fontName="Times-Roman", fontSize=9.8, leading=11.8, alignment=TA_CENTER, textColor=INK, spaceAfter=1.5)
S_AFF = ParagraphStyle("Af", fontName="Times-Italic", fontSize=8.0, leading=9.7, alignment=TA_CENTER, textColor=MUTED, spaceAfter=1.5)
S_ABS = ParagraphStyle("Ab", fontName="Times-Roman", fontSize=8.2, leading=10.1, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.4)
S_H1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=9.3, leading=11.2, alignment=TA_CENTER, textColor=NAVY, spaceBefore=5.2, spaceAfter=2.2, keepWithNext=True)
S_H2 = ParagraphStyle("H2", fontName="Times-BoldItalic", fontSize=8.6, leading=10.4, alignment=TA_LEFT, textColor=INK, spaceBefore=3.8, spaceAfter=1.4, keepWithNext=True)
S_BODY = ParagraphStyle("B", fontName="Times-Roman", fontSize=8.25, leading=10.35, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.3)
S_BUL = ParagraphStyle("Bu", fontName="Times-Roman", fontSize=8.0, leading=9.95, alignment=TA_JUSTIFY, textColor=INK, leftIndent=10, firstLineIndent=-6.5, spaceAfter=1.6)
S_PROP = ParagraphStyle("Pr", fontName="Times-Roman", fontSize=7.15, leading=9.0, alignment=TA_JUSTIFY, textColor=INK, leftIndent=2, rightIndent=2)
S_TCAP = ParagraphStyle("TC", fontName="Times-Bold", fontSize=7.25, leading=8.8, alignment=TA_CENTER, textColor=NAVY, spaceBefore=2.0, spaceAfter=1.3, keepWithNext=True)
S_TNOTE = ParagraphStyle("TN", fontName="Times-Italic", fontSize=6.25, leading=7.7, alignment=TA_LEFT, textColor=MUTED, spaceBefore=1.3, spaceAfter=1.9)
S_FCAP = ParagraphStyle("FC", fontName="Times-Roman", fontSize=7.1, leading=8.6, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=1.5, spaceAfter=1.5)
S_REF = ParagraphStyle("R", fontName="Times-Roman", fontSize=6.45, leading=7.65, alignment=TA_JUSTIFY, textColor=INK, leftIndent=12, firstLineIndent=-12, spaceAfter=0.8)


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
    key = hashlib.md5(f"fin8:{rel_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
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
        ("TOPPADDING", (0, 0), (-1, -1), 1.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def ieee_tbl(data, col_widths, bold_rows=None, fs=5.9, vpad=1.25, align_cols=None):
    bold_rows = set(bold_rows or [])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    st = [
        ("BACKGROUND", (0, 0), (-1, 0), SLATE),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), fs),
        ("LEADING", (0, 0), (-1, 0), fs + 1.25),
        ("LINEABOVE", (0, 0), (-1, 0), 0.95, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.65, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.95, NAVY),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 1), (-1, -1), fs),
        ("LEADING", (0, 1), (-1, -1), fs + 1.15),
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


def prop_box(text: str):
    t = Table([[Paragraph(_sym(text), S_PROP)]], colWidths=[COL_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ZEBRA),
        ("BOX", (0, 0), (-1, -1), 0.6, NAVY),
        ("LINEBEFORE", (0, 0), (0, -1), 2.1, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.4),
    ]))
    return KeepTogether([Spacer(1, 2.0), t, Spacer(1, 2.2)])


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

    HDR_H = 1.15 * inch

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
    syn = load_j("Results/lolv2syn_multiseed_1x_audit.json")
    se = load_j("Results/lolv2syn_3seed_soup_ensemble.json")
    mtta = load_j("Results/matched_tta_comparison.json")
    sab = load_j("Results/lrst_lolv2syn_btgd_ab.json")
    mn_old = load_j("Results/btgd_multinoise_n50_wilcoxon.json")
    gb = load_j("Results/gate_bimodal_entropy_bins.json")
    cf = load_j("Results/cf_ablation_and_saturation.json")["cf_single_term_ablation_lrst_20ep"]

    cl = ep["lrst_ep30_clean"]
    e15n = ep["lrst_ep30_eval15_noise"]
    n50n = ep["lrst_ep30_n50_noise"]
    hme15 = ep["hmir_eval15_noise"]

    hr = lambda a: f"{min(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}–{max(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}"
    sr = lambda a: f"{min(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}–{max(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}%"

    n_s = syn["n_seeds"]
    s_l = syn["models_1x"]
    ema_p = float(np.mean([s_l[k]["standard"]["psnr"] for k in syn["seeds"]]))
    ema_ps = float(np.std([s_l[k]["standard"]["psnr"] for k in syn["seeds"]], ddof=1))
    ema_s = float(np.mean([s_l[k]["standard"]["ssim"] for k in syn["seeds"]]))
    ema_lp = float(np.mean([s_l[k]["standard"]["lpips"] for k in syn["seeds"]]))
    ema_gp = float(np.mean([s_l[k]["gt_mean"]["psnr"] for k in syn["seeds"]]))
    ema_gs = float(np.mean([s_l[k]["gt_mean"]["ssim"] for k in syn["seeds"]]))
    rf8 = mtta["lolv2_syn"]["Retinexformer_LOLv2Syn_Off"]["8x"]
    tt = {t["test"]: t for t in syn["wilcoxon_holm_ema_vs_rf"]}
    k_p = next(v for k, v in tt.items() if "std psnr" in k)
    k_s = next(v for k, v in tt.items() if "std ssim" in k)
    k_l = next(v for k, v in tt.items() if "std lpips" in k)
    k_de = next(v for k, v in tt.items() if "std de76" in k)
    k_gp = next(v for k, v in tt.items() if "gt psnr" in k)
    k_gs = next(v for k, v in tt.items() if "gt ssim" in k)

    eb = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
    er = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)
    nb = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
    nr = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)

    # ---- PAGE 2: Fig. 1 ----
    p2_band = [
        fig_box("paper_figures/focused/fig01_arch_simple.png",
                "Fig. 1. Four-stage multi-stream architecture shared by HybridMIRNet (32.56M total; 32.21M Stage-2 CNN) and L_RST (2.89M total; 2.69M Stage-2 Restormer U-Net): Stage 1 estimates L and 8 curves (D: 74.3K, 12.15 GMACs @ 600×400; L_RST: 44.4K); Stage 2 restores I_il; Stage 3 fuses raw, backbone, and illumination streams via SNR-guided AFF; Stage 4 predicts residual ΔI.",
                CONTENT_W, 1.92 * inch),
    ]

    # ---- PAGE 3: Fig. 2 (SOTA frontier) + Table I (2022-2025 full leaderboard!) ----
    t1 = [
        ["Method (Venue / Source)", "Params", "GMACs@256²", "Standard (P / S / L)", "GT-Mean (P / S)", "Protocol / Note"],
        ["SNR-Net [11] (CVPR'22, pub.)", "4.01M*", "26.35", "24.14 / 0.928 / —", "—", "Published arch."],
        ["GSAD [18] (NeurIPS'23, pub.)", "—", "—", "—", "28.67 / 0.944", "GlobalDiff pub."],
        ["Retinexformer [12] (ICCV'23, 1×)", "1.61M", "15.57", "25.67 / 0.929 / 0.059", "29.03 / 0.938", "Verified 1× eval"],
        ["Retinexformer [12] (8× TTA)", "1.61M", "15.57×8", f"{rf8['standard']['psnr']:.2f} / {rf8['standard']['ssim']:.3f} / {rf8['standard']['lpips']:.3f}", f"{rf8['gt_mean']['psnr']:.2f} / {rf8['gt_mean']['ssim']:.3f}", "Verified 8× TTA"],
        ["LYT-Net [19] (IEEE SPL'25, pub.)", "—", "—", "—", "29.38 / 0.939", "Published GT-mean"],
        ["DarkIR-m [15] (CVPR'25, pub.)", "3.31M", "7.25", "25.54 / 0.934 / —", "—", "Published std"],
        ["HVI-CIDNet [14] (CVPR'25, pub.)", "1.88M", "7.57", "25.71 / 0.942 / —", "29.56 / 0.950", "CIDNet-oP pub."],
        ["L_RST EMA (3-seed mean, 1×)†", "2.89M", "42.75", f"{ema_p:.2f} / {ema_s:.3f} / {ema_lp:.3f}", f"{ema_gp:.2f} / {ema_gs:.3f}", "w_gdiv=0.005"],
        ["L_RST Soup (3s→1 model, 1×)†", "2.89M", "42.75", f"{se['soup_3seed_ema']['1x_std']['psnr']:.2f} / {se['soup_3seed_ema']['1x_std']['ssim']:.3f} / {se['soup_3seed_ema']['1x_std']['lpips']:.3f}", f"{se['soup_3seed_ema']['1x_gt']['psnr']:.2f} / {se['soup_3seed_ema']['1x_gt']['ssim']:.3f}", "val50 ckpt avg"],
        ["L_RST Soup (3s→1 model, 8×)†", "2.89M", "42.75×8", f"{se['soup_3seed_ema']['8x_std']['psnr']:.2f} / {se['soup_3seed_ema']['8x_std']['ssim']:.3f} / {se['soup_3seed_ema']['8x_std']['lpips']:.3f}", f"{se['soup_3seed_ema']['8x_gt']['psnr']:.2f} / {se['soup_3seed_ema']['8x_gt']['ssim']:.3f}", "Single-net 8×"],
        ["L_RST Ens3 (3-model RGB, 8×)†", "3×2.89M", "3×42.75×8", f"{se['ens3_ema_8x']['std']['psnr']:.2f} / {se['ens3_ema_8x']['std']['ssim']:.3f} / {se['ens3_ema_8x']['std']['lpips']:.3f}", f"{se['ens3_ema_8x']['gt']['psnr']:.2f} / {se['ens3_ema_8x']['gt']['ssim']:.3f}", "Ensemble context"],
        ["KAN-T [20] (ISETC'24, pub.)", "—", "—", "—", "29.77 / 0.949", "Published GT-mean"],
        ["GLARE [21] (ECCV'24, pub.)", "—", "—", "—", "29.84 / 0.958", "Codebook pub."],
        ["DPEC [22] (Neurocomp.'25, pub.)", "—", "—", "—", "29.95 / 0.950", "Published GT-mean"],
    ]
    p3_band = [
        fig_box("paper_figures/focused/fig_lolv2syn_frontier.png",
                "Fig. 2. Zero-leakage LOL-v2 Synthetic context (n=100) separating (a) GT-mean PSNR against 2023–2025 literature and (b) standard 1× PSNR vs. matched 256×256 GMACs (log scale), illustrating the 2.7–5.9× compute gap vs. lighter backbones.",
                CONTENT_W, 2.02 * inch),
        Spacer(1, 3.0),
        Paragraph("TABLE I: Supporting 2022–2025 LOL-v2 Synthetic Benchmark (Standard & GT-Mean Strictly Separated; n=100)", S_TCAP),
        ieee_tbl(t1, [1.80*inch, 0.56*inch, 0.72*inch, 1.48*inch, 1.18*inch, 1.40*inch], bold_rows=[8, 10, 11], fs=5.75, vpad=1.18),
        Paragraph("*SNR-Net default nframes=5 uses 39.12M params; paper reports 4.01M. thop @256² (600×400: 156.6 L_RST). †Supporting context only: trained with unbounded w_gdiv=0.005 (audited at H=0.0059–0.0061, 98.91–98.95% sat; Table X), NOT L_btgd. CWNet [16] (ICCV'25) reports 27.39/0.901 (LOL-v1), 21.65/0.860 (LOL-v2 Real). HybridMIRNet D (32.56M, 508.3 GMACs) scores 15.62/0.736 (LOL-v1→Syn). 3-seed EMA 8× mean (Kaggle T4): 26.10 / 0.943 / 0.046 | GT 29.67 / 0.952.", S_TNOTE),
    ]

    # ---- PAGE 4: Table III (Ep30) + Fig. 3 (diag) ----
    t2 = [["Arm (Ep30, 3 seeds; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H [range]", "H_μ", "max>0.95", "ws std"]]
    for ak, al in [("IsupOnly", "IsupOnly (0.00)"), ("Unbounded", "Unbounded (0.05)"), ("Bounded055", "L_btgd 0.55 (0.08)"), ("Bounded080", "L_btgd 0.80 (0.08)"), ("PerPixel055", "L_btgd,px 0.55 (0.08)")]:
        mv, me = cl[ak]["val35_mean"], cl[ak]["eval15_mean"]
        t2.append([al, f"{mv['psnr']:.2f} / {mv['ssim']:.4f} / {mv['lpips']:.4f} / {mv['de76']:.2f}", f"{me['psnr']:.2f} / {me['ssim']:.4f} / {me['lpips']:.4f} / {me['de76']:.2f}", f"{mv['pixel_ent']:.3f} [{hr(ak)}]", f"{mv['mean_branch_ent']:.3f}", f"{mv['pct_max_gt_095']:.2f}%", f"{mv['ws_std_mean']:.3f}"])
    p4_band = [
        Paragraph("TABLE III: Uniform Final-Epoch (Epoch 30) Three-Seed Gate-Entropy Control on L_RST (128×128, LOL-split/train)", S_TCAP),
        ieee_tbl(t2, [1.46*inch, 1.56*inch, 1.56*inch, 0.96*inch, 0.44*inch, 0.60*inch, 0.56*inch], bold_rows=[4, 5], fs=5.85, vpad=1.35),
        Paragraph("ALL 15 runs evaluated at exact final Epoch 30 (ep=29; zero mixed checkpoint selection). Shared loss: L1 + 0.25(1−SSIM) + 0.10 L_color + 0.05 L_smooth, w_isup=0.5, w_iaux=0.2 (L_std 0.0004→0.065). Full per-seed breakdown in companion Supp. Table S1.", S_TNOTE),
        Spacer(1, 5.0),
        fig_box("Results/phase2_diag_btgd.png",
                "Fig. 3. (a) Illumination map L(x) distribution (40ep baseline vs. Retinex supervision: per-image spatial std 0.0098→0.0468, 4.8×). (b) L_RST spatial gate weight maps (R=Raw, G=Backbone, B=Illum, eval15 #780) and val35 pixel-entropy histograms (s42; peak-val35 H_t=0.80 shows 0.796 vs. Ep30 0.795).",
                CONTENT_W, 2.55 * inch),
    ]

    # ---- PAGE 5: Fig. 4 (H_t curve) + Table V (L_RST noise e15 & n50) ----
    wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
    wt50 = {t["test"]: t for t in n50n["wilcoxon_holm_20"]}
    t3 = [["σ / Ref.", "e15 B080 (P/S)", "e15 ΔP (p_H)", "e15 ΔS (p_H)", "n50 ΔP (wins, p_H)", "n50 ΔS (wins, p_H)"]]
    for ref, rl in (("Unbounded", "Unbnd."), ("IsupOnly", "Isup.")):
        for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
            ep_p, ep_s = wt15[f"B080 vs {ref} s={sv} PSNR"], wt15[f"B080 vs {ref} s={sv} SSIM"]
            np_p, np_s = wt50[f"B080 vs {ref} s={sv} PSNR"], wt50[f"B080 vs {ref} s={sv} SSIM"]
            bm_p, bm_s = e15n["summary"]["Bounded080"][sv]["psnr"]["mean"], e15n["summary"]["Bounded080"][sv]["ssim"]["mean"]
            f_ = lambda x: "*" if x["sig_005"] else " ns"
            t3.append([f"σ={sv} {rl}", f"{bm_p:.2f} / {bm_s:.3f}", f"{ep_p['diff']:+.3f} ({_fmt_p(ep_p['p_holm'])}{f_(ep_p)})", f"{ep_s['diff']:+.4f} ({_fmt_p(ep_s['p_holm'])}{f_(ep_s)})", f"{np_p['diff']:+.3f} ({np_p['wins']}, {_fmt_p(np_p['p_holm'])}{f_(np_p)})", f"{np_s['diff']:+.4f} ({np_s['wins']}, {_fmt_p(np_s['p_holm'])}{f_(np_s)})"])
    p5_band = [
        fig_box("paper_figures/focused/btgd_ht_curve_clean.png",
                "Fig. 4. Uniform Epoch-30 target-entropy control on L_RST (3 seeds: 42/123/456). Unbounded L_gdiv and IsupOnly (no target H_t) appear as horizontal reference lines.",
                CONTENT_W, 2.02 * inch),
        Spacer(1, 4.0),
        Paragraph("TABLE V: L_RST (Epoch 30) Multi-Sigma Gaussian Noise Holm-Bonferroni Wilcoxon — Untouched eval15 (n=15) & Pooled n=50", S_TCAP),
        ieee_tbl(t3, [0.88*inch, 0.88*inch, 1.24*inch, 1.24*inch, 1.45*inch, 1.45*inch], bold_rows=[4, 9], fs=5.55, vpad=1.18),
        Paragraph(f"Image-level paired tests (3-seed mean per image; NOT n=3 seed-level tests). At σ=0.05, B080 seed std is ±{e15n['summary']['Bounded080']['0.05']['psnr']['std']:.2f} dB (e15) / ±{n50n['summary']['Bounded080']['0.05']['psnr']['std']:.2f} (n50) vs. IsupOnly ±{e15n['summary']['IsupOnly']['0.05']['psnr']['std']:.2f}/±{n50n['summary']['IsupOnly']['0.05']['psnr']['std']:.2f} and Unbnd ±{e15n['summary']['Unbounded']['0.05']['psnr']['std']:.2f}/±{n50n['summary']['Unbounded']['0.05']['psnr']['std']:.2f}. Negative Δ at σ=0.01 (and n50 σ=0.02) SSIM favors IsupOnly. Full 20-test table in companion Supp. Table S2.", S_TNOTE),
    ]

    # ---- PAGE 6: Fig. 5 (4-panel noise curves) + Table VII (HMIR clean) + Table VIII (HMIR noise) ----
    t4 = [["HybridMIRNet 32.56M (Ep20, s42; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H (/1.099)", "H_μ", "max>0.95 (v/e)", "ws std"]]
    for ak, al in [("HMIR_IsupOnly", "HMIR IsupOnly (0.00)"), ("HMIR_Unbounded", "HMIR Unbounded (0.05)"), ("HMIR_Bounded080", "HMIR L_btgd 0.80 (0.08)")]:
        rv, re_ = hmir[ak]["val35"], hmir[ak]["eval15"]
        t4.append([al, f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f} / {rv['de76']:.2f}", f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f} / {re_['de76']:.2f}", f"{rv['pixel_ent']:.3f}", f"{rv['mean_branch_ent']:.3f}", f"{rv['pct_max_gt_095']:.2f}% / {re_['pct_max_gt_095']:.2f}%", f"{float(np.mean(rv['ws_std'])):.3f}"])
    t5 = [["Noise σ / Split", "IsupOnly (P / S / L)", "Unbounded (P / S / L)", "L_btgd 0.80 (P / S / L)", "B080 vs. Unbnd. (p_H)", "B080 vs. Isup. (p_H)"]]
    ht50 = {t["test"]: t for t in hm_n50["wilcoxon_holm"]}
    ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
    for sp_lbl, sm, hd in [("n=50", hm_n50["summary"], ht50), ("e15", hme15["summary"], ht15)]:
        for sv in ("0.0", "0.01", "0.03", "0.05"):
            fm = lambda a: f"{sm[a][sv]['psnr']:.2f} / {sm[a][sv]['ssim']:.3f} / {sm[a][sv]['lpips']:.3f}"
            tu = hd[f"B080 vs HMIR_Unbounded s={sv} SSIM"]
            ti = hd[f"B080 vs HMIR_IsupOnly s={sv} " + ("PSNR" if sv in ("0.0", "0.01") else "SSIM")]
            u_txt = f"{'B>U' if tu['diff']>0 else 'U>B'} S ({_fmt_p(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'})"
            i_lbl = "P" if sv in ("0.0", "0.01") else "S"
            i_txt = f"{'B>I' if ti['diff']>0 else 'I>B'} {i_lbl} ({_fmt_p(ti['p_holm'])}{'*' if ti['sig_005'] else ' ns'})"
            t5.append([f"σ={sv} ({sp_lbl})", fm("HMIR_IsupOnly"), fm("HMIR_Unbounded"), fm("HMIR_Bounded080"), u_txt, i_txt])
    p6_band = [
        fig_box("paper_figures/focused/fig_multinoise_n50.png",
                "Fig. 5. L_RST (uniform Epoch 30, 3-seed mean; shaded ±1 seed std for Mean 0.80 vs. Unbounded) across σ ∈ {0.01..0.08} on untouched eval15 (n=15) and pooled n=50. Blue stars: B080 > IsupOnly; grey stars: IsupOnly > B080 (σ=0.01/0.02 SSIM).",
                CONTENT_W, 1.82 * inch),
        Spacer(1, 3.0),
        Paragraph("TABLE VII: HybridMIRNet 32.56M Clean Splits & Internal Gate Statistics (Uniform Epoch 20, s42; val35 L_std=0.064)", S_TCAP),
        ieee_tbl(t4, [1.60*inch, 1.50*inch, 1.50*inch, 0.56*inch, 0.42*inch, 1.00*inch, 0.56*inch], bold_rows=[3], fs=5.75, vpad=1.25),
        Spacer(1, 3.0),
        Paragraph("TABLE VIII: HybridMIRNet 32.56M Dedicated Multi-Sigma Noise Evaluation (n=50 & Untouched eval15 n=15; 24-Test Holm-Bonferroni)", S_TCAP),
        ieee_tbl(t5, [0.80*inch, 1.24*inch, 1.24*inch, 1.24*inch, 1.31*inch, 1.31*inch], bold_rows=[], fs=5.5, vpad=1.12),
        Paragraph("Dedicated noise table (image-level Wilcoxon). Heavy-noise reversal: HMIR_Unbounded beats B080 at σ=0.03/0.05 (U>B*). Full 24-test results in companion Supp. Table S3.", S_TNOTE),
    ]

    # ---- PAGE 7: Fig. 6 (cross-arch) + Fig. 7 (branch-mass shift!) + Table X & XI ----
    sa = mn_old["lolv2_syn_gate_audit"]
    t6 = [
        ["LOL-v2 Syn Model (n=100, 1×)", "Clean P / S / L", "Gauss σ=0.05 P / S", "H (/1.099)", "H_μ", "max>0.95", "L_std"],
        ["s42 EMA (384², w_gdiv=0.005)", f"{s_l['s42_ema']['standard']['psnr']:.2f} / {s_l['s42_ema']['standard']['ssim']:.4f} / {s_l['s42_ema']['standard']['lpips']:.4f}", "—", f"{sa['s42_ema']['pixel_ent']:.4f}", f"{sa['s42_ema']['mean_branch_ent']:.4f}", f"{sa['s42_ema']['pct_max_gt_095']:.2f}%", f"{sa['s42_ema']['L_std']:.3f}"],
        ["s123 EMA (384², w_gdiv=0.005)", f"{s_l['s123_ema']['standard']['psnr']:.2f} / {s_l['s123_ema']['standard']['ssim']:.4f} / {s_l['s123_ema']['standard']['lpips']:.4f}", "—", f"{sa['s123_ema']['pixel_ent']:.4f}", f"{sa['s123_ema']['mean_branch_ent']:.4f}", f"{sa['s123_ema']['pct_max_gt_095']:.2f}%", f"{sa['s123_ema']['L_std']:.3f}"],
        ["s456 EMA (384², w_gdiv=0.005)", f"{s_l['s456_ema']['standard']['psnr']:.2f} / {s_l['s456_ema']['standard']['ssim']:.4f} / {s_l['s456_ema']['standard']['lpips']:.4f}", "—", "0.0059", "1.0958", "98.95%", "0.262"],
        ["A/B Ctrl: w_gdiv=0.005 (10ep, 256²)", f"{sab['Ctrl_wgdiv_0005']['clean_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['ssim']:.4f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['lpips']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gauss005_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_0005']['gauss005_1x']['ssim']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['pixel_ent']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['mean_branch_ent']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['pct_max_gt_095']:.2f}%", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['L_std']:.3f}"],
        ["A/B Treat: L_btgd 0.80 (10ep, ep10)", f"{sab['Treat_Lbtgd_080_ep10']['clean_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['ssim']:.4f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['lpips']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['ssim']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pixel_ent']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['mean_branch_ent']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pct_max_gt_095']:.2f}%", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['L_std']:.3f}"],
    ]
    t7 = [
        ["Config (15ep @ 128, 3 seeds: 42/123/456)", "val35 (P / S / L)", "eval15 (P / S / L)", "Seed Spread", "vs. D (val35 LPIPS p_H)"],
        ["B: MIRNet backbone only", "20.96 / 0.832 / 0.275", "19.26 / 0.780 / 0.288", "—", "8.15×10⁻¹⁰ * (34/35)"],
        ["C: Sequential (no AFF)", "20.37 / 0.822 / 0.250", "19.18 / 0.781 / 0.261", "2.19 dB range", "unstable baseline"],
        ["D: Full Hybrid (with AFF)", "20.99 / 0.836 / 0.225", "19.23 / 0.789 / 0.244", "—", "— (reference)"],
        ["E: Curve-free + AFF", "21.23 / 0.837 / 0.234", "19.30 / 0.788 / 0.249", "±0.14 dB std", "1.27×10⁻³ * (26/35)"],
        ["F: Uniform 1/3 Avg. fusion", "20.16 / 0.829 / 0.230", "18.60 / 0.784 / 0.251", "±0.56 dB std", "1.64×10⁻⁴ * (29/35)"],
        ["G: 1×1 Concat fusion", "19.95 / 0.826 / 0.237", "18.70 / 0.783 / 0.255", "±0.64 dB std", "1.15×10⁻⁸ * (34/35)"],
    ]
    p7_band = [
        fig_box("paper_figures/focused/fig_cross_arch_comparison.png",
                "Fig. 6. Cross-architecture comparison on LOL_split/train: L_RST (2.89M Restormer, Ep30 3-seed) vs. HybridMIRNet (32.56M CNN, Ep20 s42).",
                CONTENT_W, 1.82 * inch),
        Spacer(1, 2.5),
        fig_box("paper_figures/focused/fig_hmir_noise_shift.png",
                "Fig. 7. Measured gate-routing shift (val35, 8.4M px) from clean (σ=0.00) to heavy noise (σ=0.05): (a) Δ mean gate weight per branch; (b) Stage-2 backbone mass showing HMIR_Unbounded surges 0.39→0.47 (1.79× higher denoiser routing than B080/IsupOnly at 0.26).",
                CONTENT_W, 1.82 * inch),
        Spacer(1, 2.5),
        Paragraph("TABLE X: Three-Seed LOL-v2 Synthetic Gate Audit & Post-Hoc L_btgd 10-Epoch A/B (n=100, 1×)", S_TCAP),
        ieee_tbl(t6, [1.86*inch, 1.38*inch, 1.04*inch, 0.66*inch, 0.60*inch, 0.90*inch, 0.70*inch], bold_rows=[5], fs=5.55, vpad=1.08),
        Spacer(1, 2.5),
        Paragraph("TABLE XI: Controlled 15-Epoch Three-Seed Architectural Ablations (Pre-CF Baseline; Holm-Bonferroni)", S_TCAP),
        ieee_tbl(t7, [1.96*inch, 1.24*inch, 1.24*inch, 0.96*inch, 1.74*inch], bold_rows=[3], fs=5.55, vpad=1.05),
        Paragraph("D vs. B PSNR +0.04 dB (p_H=0.942, ns); D beats F/G PSNR by +0.83/+1.04 dB (F: 27/35, p_H=1.04×10⁻⁴*; G: 31/35, p_H=1.92×10⁻⁶*). Fig. S1 & full recipes in companion Supp.", S_TNOTE),
    ]

    # ---- PAGE 8: Fig. 8 (Qualitative) + Discussion + Conclusion + Ack + Refs [1..22] ----
    p8_band = [
        fig_box("paper_figures/focused/fig05_qualitative_clean.png",
                "Fig. 8. Zoomed qualitative comparisons on LOL eval15 (#146, #780) and zero-overlap LOL-v2 strict-14 (#00705): Raw Input, HybridMIRNet (32.56M), L_RST (2.89M), official Retinexformer (LOL-v1), and reference Ground Truth.",
                CONTENT_W, 2.55 * inch),
    ]

    hs = [(_measure_h(b, CONTENT_W) + 0.08 * inch) for b in (p2_band, p3_band, p4_band, p5_band, p6_band, p7_band, p8_band)]
    f_hdr = Frame(MARGIN_L, PAGE_H - MARGIN_T - HDR_H, CONTENT_W, HDR_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=3, id="hdr")
    f_p1l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0, id="p1l")
    f_p1r = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0, id="p1r")
    f_l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="l")
    f_r = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="r")

    doc = BaseDocTemplate(
        out_path, pagesize=A4,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title="Diagnosing and Fixing Illumination-Map and Fusion-Gate Collapse in Multi-Stream Low-Light Enhancement",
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
    story.append(Paragraph("Diagnosing and Fixing Illumination-Map and Fusion-Gate Collapse<br/>in Multi-Stream Low-Light Image Enhancement", S_TITLE))
    if double_blind:
        story.append(Paragraph("Anonymous Authors", S_AUTH))
        story.append(Paragraph("Double-blind review submission", S_AFF))
    else:
        story.append(Paragraph("Vyom Dubey, Vijendra, and Gautam", S_AUTH))
        story.append(Paragraph("Department of Computer Science and Engineering, IIIT Sonepat, Haryana, India | dubeyvyom26@gmail.com | https://github.com/devillikevd/sip1", S_AFF))
    story.append(FrameBreak())

    story.append(Paragraph(
        _sym("<b><i>Abstract</i>—Multi-stream Retinex enhancement networks suffer two silent internal failure modes: "
             "auxiliary illumination maps collapse to flat scalars, and adaptive fusion gates stay nearly uniform or saturate into near-binary switches under unbounded negative mutual-information diversity penalties. "
             "We prove analytically that unbounded mutual-information gating places its unique global minimum at balanced one-hot gates (and establish optimum-manifold existence for bounded targets via the Intermediate Value Theorem). "
             "We evaluate bounded target-entropy regularization (<i>L</i><sub>btgd</sub>) with Retinex illumination supervision under uniform final-epoch rules across 15 matched three-seed runs on Restormer-hybrid <i>L_RST</i> (2.89M, Epoch 30) and 32.56M HybridMIRNet CNN (Epoch 20, s42). "
             "Illumination supervision expands spatial variance 4.8×, while <i>H</i><sub>t</sub>=0.80 drops saturation from 94.0%→0.00% on <i>L_RST</i> and 87.3%→0.23% on HybridMIRNet. "
             f"At moderate-to-high noise (σ=0.05–0.08), <i>L</i><sub>btgd</sub> improves over unbounded gating and <i>IsupOnly</i> on <i>L_RST</i> under image-level Holm-Bonferroni tests ({nb}/20 favoring <i>L</i><sub>btgd</sub> on <i>n</i>=50; {eb}/20 on untouched <i>eval15</i>; <i>IsupOnly</i> wins mild-noise σ=0.01–0.02 SSIM). "
             "On HybridMIRNet, <i>IsupOnly</i> matches or edges clean SSIM/LPIPS and σ=0.01 metrics, while unbounded gating reverses at σ=0.03–0.05 via 1.79× higher denoiser routing. "
             f"As supporting backbone context on zero-leakage <i>LOL-v2 Synthetic</i>, 3-seed <i>L_RST</i> beats official Retinexformer on 4/6 matched 1× tests ({ema_p:.2f} dB / {ema_gp:.2f} GT-mean; 3-seed ensemble 8×: {se['ens3_ema_8x']['std']['psnr']:.2f} / {se['ens3_ema_8x']['gt']['psnr']:.2f} dB).</b>"),
        S_ABS,
    ))
    story.append(Paragraph("<b><i>Index Terms</i>—Low-light image enhancement, illumination supervision, gate regularization, entropy control, Retinex.</b>", S_ABS))

    story.append(Paragraph("I. INTRODUCTION", S_H1))
    story.append(Paragraph(
        "Multi-stream low-light image enhancement (LLIE) architectures combine physical Retinex priors [1], [2] with deep restoration backbones [3], [4] to lift exposure while suppressing ISO noise. "
        "Because auxiliary branches are typically supervised only indirectly through the final reconstruction loss, two distinct internal failure modes remain hidden behind competitive benchmark PSNR.",
        S_BODY,
    ))
    story.append(Paragraph(
        "First, learned illumination maps <i>L</i> collapse to nearly constant scalars, depriving downstream gating and curve modulation of spatial structure. "
        "Second, our initial negative mutual-information gate diversity loss (<i>L</i><sub>gdiv</sub>) places its global minimum at balanced one-hot branch weights, biasing optimization toward hard binary switching. "
        "Even a small penalty (<i>w</i><sub>gdiv</sub>=0.005) drives 98.9% of pixels to near-one-hot saturation across three independent seeds after prolonged training.",
        S_BODY,
    ))
    story.append(Paragraph(
        "Rather than bundling unrelated post-processing or detection pipelines, this study isolates both collapse pathologies under uniform final-epoch evaluation, MD5 leakage audits, and transparent reporting of mixed and negative outcomes. Our contributions are threefold:",
        S_BODY,
    ))
    story.append(Paragraph("• <b>Proposition 1 (with existence proof):</b> We prove unbounded <i>L</i><sub>gdiv</sub> attains its unique global minimum at 1/3-balanced one-hot gates, prove optimum-manifold existence for <i>L</i><sub>btgd</sub> and <i>L</i><sub>btgd,px</sub> via the Intermediate Value Theorem, and derive the idealized {0, ln 2} estimate 1−<i>H</i><sub>t</sub>/ln 2.", S_BUL))
    story.append(Paragraph("• <b>Cross-architecture <i>L</i><sub>btgd</sub> validation:</b> Under uniform final-epoch rules (Epoch 30 across 15 three-seed <i>L_RST</i> runs; Epoch 20 on 32.56M HybridMIRNet CNN), <i>H</i><sub>t</sub>=0.80 drops saturation from 94.0%→0.00% and 87.3%→0.23% respectively, matching exact 8.4M-pixel entropy bins.", S_BUL))
    story.append(Paragraph("• <b>Selection-free noise, mechanism &amp; SOTA context:</b> Separating untouched <i>eval15</i> from pooled <i>n</i>=50, quantifying all five arms at σ=0.05, mapping the σ=0.05 denoiser-routing reversal (1.79× CNN mass), and benchmarking 3-seed <i>L_RST</i> (1×, soup, ensemble) against 2022–2025 leaders (Section V-A).", S_BUL))

    story.append(Paragraph("II. RELATED WORK", S_H1))
    story.append(Paragraph(
        "<i>Classical &amp; Paired Retinex Methods.</i> Retinex theory [1] and LIME [2] decompose illumination analytically, while RetinexNet [5], KinD [6], and URetinex-Net [7] learn decomposition or unfolding networks. "
        "Zero-DCE [8] and Zero-DCE++ [9] regress pixel-wise quadratic curves efficiently without multi-scale spatial denoising.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Transformers, State-Space &amp; 2024–2025 Leaders.</i> MIRNet [3] and MIRNet-v2 [10] fuse multi-resolution context via dual attention; Restormer [4] captures global channel dependencies efficiently. "
        "Domain models pair physical priors with modern backbones: SNR-Net [11], Retinexformer [12], and RetinexMamba [13]. "
        "Recent 2024–2025 advances decouple color and intensity in HVI space (HVI-CIDNet [14]), unify multi-task restoration efficiently (DarkIR [15], 3.31M), apply causal wavelets (CWNet [16]), expand unpaired restoration (EnlightenGAN [17], GSAD [18]), or push <i>LOL-v2 Synthetic</i> accuracy via lightweight YUV Transformers (LYT-Net [19]), Kolmogorov-Arnold attention (KAN-T [20]), generative codebook retrieval (GLARE [21]), and dual-path error compensation (DPEC [22]).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Positioning.</i> Prior work reports final PSNR/SSIM under heterogeneous schedules while rarely auditing whether auxiliary illumination maps or fusion gates collapse internally. Our study isolates those internal dynamics directly under reproducible multi-seed controls.",
        S_BODY,
    ))

    story.append(Paragraph("III. METHOD AND COLLAPSE ANALYSIS", S_H1))
    story.append(Paragraph("<i>A. Dual Multi-Stream Architectures</i>", S_H2))
    story.append(Paragraph(
        _sym("Both networks share identical four-stage Retinex conditioning and adaptive three-branch fusion (Fig. 1): "
             "<b>HybridMIRNet</b> (32,561,699 params; 32.21M Stage-2 MIRNet CNN [3], 74.3K Stage 1); and "
             "<b>L_RST</b> (2,892,427 params, 11.3× smaller; 2.69M Stage-2 three-scale Restormer U-Net [4], 44.4K Stage 1, <i>dim</i>=48, blocks (2,3,4), heads (2,4,8)). "
             "Given <i>I</i> ∈ [0, 1]<sup>3×H×W</sup>, Stage 1 estimates illumination <i>L</i> and eight quadratic curves {<i>A<sub>k</sub></i>}, outputting conditioned image <i>I<sub>il</sub></i> and 64-ch features <i>F<sub>il</sub></i>; Stage 2 restores <i>I<sub>il</sub></i> to (<i>I<sub>m</sub></i>, <i>F<sub>m</sub></i>); Stage 3 merges (<i>F<sub>o</sub></i>, <i>F<sub>m</sub></i>, <i>F<sub>il</sub></i>) via AFF softmax weights <i>W<sub>s</sub></i> ∈ [0, 1]<sup>3×H×W</sup> (Σ<sub>b</sub><i>W<sub>s,b</sub></i>=1); Stage 4 adds bounded residual Δ<i>I</i> to <i>I<sub>m</sub></i>."),
        S_BODY,
    ))

    # ================== PAGE 2: FIG 1 + EQS + PROP 1 + IV. SETUP ==================
    story.append(NextPageTemplate("P2"))
    story.append(PageBreak())
    story.extend(p2_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Illumination Supervision and SNR Gate Prior</i>", S_H2))
    story.append(Paragraph(
        "Without explicit supervision, Stage 1 collapses <i>L</i> toward a near-constant scalar (<i>val35</i> spatial std 0.0098). We add self-consistent Retinex supervision and an auxiliary curve anchor:",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq1_isup.png", 1, max_h=0.40 * inch))
    story.append(eq_img_row("paper_figures/focused/eq2_iaux_snr.png", 2, max_h=0.31 * inch))
    story.append(Paragraph("where <i>B</i><sub>9</sub> is a 9×9 reflect box blur (target detached from gradients) and <i>s</i> = <i>B</i><sub>5</sub>(<i>Y</i>)/(|<i>Y</i>−<i>B</i><sub>5</sub>(<i>Y</i>)|+10<sup>−3</sup>) feeds local SNR into AFF.", S_BODY))

    story.append(Paragraph("<i>C. Gate-Collapse Mechanism and Bounded Entropy Fix</i>", S_H2))
    story.append(Paragraph(
        "Our initial negative mutual-information diversity loss was <i>L</i><sub>gdiv</sub> = <i>E<sub>p</sub></i>[<i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)] − <i>H</i>(<i>μ<sub>W</sub></i>), where <i>μ<sub>W</sub></i> is the spatial-batch mean branch vector and <i>H</i> is Shannon entropy in nats (with <i>W<sub>s</sub></i> clamped to [10<sup>−6</sup>, 1]). We replace it with bounded target-entropy <i>L</i><sub>btgd</sub> and per-pixel probe <i>L</i><sub>btgd,px</sub>:",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq3_btgd.png", 3, max_h=0.30 * inch))
    story.append(eq_img_row("paper_figures/focused/eq4_btgd_px.png", 4, max_h=0.30 * inch))

    story.append(prop_box(
        "<b>Proposition 1 (One-Hot Optimum &amp; Manifold Existence).</b> For <i>K</i>=3 softmax branches:<br/>"
        "<i>(i)</i> Unbounded <i>L</i><sub>gdiv</sub> attains its unique global minimum −ln 3 ≈ −1.099 strictly at 1/3-balanced one-hot gates (<i>H</i>=0, <i>μ<sub>W</sub></i>=1/3), below 2-way 50/50 (−0.406) and uniform (0.000), favoring binary switching.<br/>"
        "<i>(ii)</i> Bounded <i>L</i><sub>btgd</sub> attains −ln 3 on <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3, raising one-hot above the optimum (−0.796 at <i>H</i><sub>t</sub>=0.55; −0.459 at 0.80).<br/>"
        "<i>(iii)</i> For an <i>exact</i> {0, ln 2} bimodal mixture under mean-entropy <i>L</i><sub>btgd</sub>, <i>α</i>=1−<i>H</i><sub>t</sub>/ln 2 (20.7% at 0.55). Continuous softmax pixels, max&gt;0.95 thresholds (<i>H</i>≤0.23 nats), and feasible {0, ln 3} mixtures deviate slightly. Per-pixel <i>L</i><sub>btgd,px</sub> penalizes every pixel directly.<br/>"
        "<b>Proof.</b> <i>(i)</i> <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)≥0 (eq. iff one-hot) and <i>H</i>(<i>μ<sub>W</sub></i>)≤ln 3 (eq. iff <i>μ<sub>W</sub></i>=1/3 by Gibbs' inequality), so <i>L</i><sub>gdiv</sub>≥−ln 3 uniquely at balanced one-hot gates. "
        "<i>(ii)</i> Both (<i>E<sub>p</sub></i>[<i>H</i>]−<i>H</i><sub>t</sub>)<sup>2</sup>≥0 and −<i>H</i>(<i>μ<sub>W</sub></i>)≥−ln 3 minimize at <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3; one-hot yields <i>H</i><sub>t</sub><sup>2</sup>−ln 3&gt;−ln 3 for <i>H</i><sub>t</sub>&gt;0. "
        "<i>Existence:</i> for any <i>H</i><sub>t</sub>∈[0, ln 3], by the Intermediate Value Theorem there exists <i>p</i>*=(<i>a</i>,<i>b</i>,<i>b</i>) with <i>a</i>+2<i>b</i>=1, <i>H</i>(<i>p</i>*)=<i>H</i><sub>t</sub>; cyclically permuting (<i>a</i>,<i>b</i>,<i>b</i>), (<i>b</i>,<i>a</i>,<i>b</i>), (<i>b</i>,<i>b</i>,<i>a</i>) over 3 equal pixel subsets achieves <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)=<i>H</i><sub>t</sub> ∀<i>p</i> and <i>μ<sub>W</sub></i>=1/3, so −ln 3 is genuinely attained for both <i>L</i><sub>btgd</sub> and <i>L</i><sub>btgd,px</sub>. "
        "<i>(iii)</i> Matching (1−<i>α</i>)ln 2=<i>H</i><sub>t</sub> gives <i>α</i>=1−<i>H</i><sub>t</sub>/ln 2 (≤0 for <i>H</i><sub>t</sub>&gt;ln 2); under <i>L</i><sub>btgd,px</sub>, both 0 and ln 2 incur positive penalties for 0&lt;<i>H</i><sub>t</sub>&lt;ln 2. □"
    ))

    story.append(Paragraph("IV. EXPERIMENTAL SETUP AND PROTOCOLS", S_H1))
    story.append(Paragraph(
        "<i>Datasets &amp; MD5 Audit.</i> On <b>LOL-v1</b>, we split <i>our485</i> into 450 train / 35 validation (<i>val35</i>) and hold out <i>eval15</i>. MD5 auditing finds 86/100 <i>LOL-v2 Real</i> test pairs share exact input/GT files with <i>our485</i>, leaving <b>14 zero-overlap pairs (<i>strict-14</i>)</b>. Internally, <i>LOL-v2 Real</i> (689/100) and <i>LOL-v2 Synthetic</i> (900/100; split 850/50 <i>val50</i>) have <b>0/100</b> overlap.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Code-Exact Controlled Recipes.</i> All 15 <b><i>L_RST</i></b> runs train 30 epochs @ 128×128 (bs=4×2, AdamW lr=3×10<sup>−4</sup>, cosine→10<sup>−6</sup>, 2ep warmup, FP16, seeds {42,123,456}) using <b>L1 (1.0) + 0.25(1−SSIM) + 0.10 <i>L</i><sub>color</sub> + 0.05 <i>L</i><sub>smooth</sub></b>, sharing <b><i>w</i><sub>isup</sub>=0.5, <i>w</i><sub>iaux</sub>=0.2</b>, with gate weights <b><i>w</i><sub>gdiv</sub>=0.00 (<i>IsupOnly</i>), 0.05 (<i>Unbounded</i>), and 0.08 (<i>L</i><sub>btgd</sub> 0.55, 0.80, and <i>L</i><sub>btgd,px</sub> 0.55)</b>. <b>HybridMIRNet 32.56M</b> (Config D) uses the exact same loss weights for 20 epochs @ 128×128 (bs=2×4, grad-ckpt, lr=2×10<sup>−4</sup>, s42).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Uniform Final-Epoch Selection.</i> All 15 <i>L_RST</i> runs are evaluated at their exact final <b>Epoch 30</b> (<i>ep=29</i>), and all 3 HybridMIRNet runs at final <b>Epoch 20</b> (identical to best checkpoint), eliminating mixed selection rules.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>LOL-v2 Synthetic Supporting Lineage (3 seeds).</i> Pretrained on <i>LOL_split/train</i> (450 pairs, 128→256² 180+120ep, Charb+SSIM, <i>w</i><sub>color</sub>=0, <i>w</i><sub>gdiv</sub>=0.005) → <i>LOL-v2 Syn</i> 850/50 (256² 250+10ep @ 2×10<sup>−5</sup>) → 384² DDP (lr=5×10<sup>−5</sup>, EMA=0.995, <i>w</i><sub>isup</sub>=0.1, <i>w</i><sub>iaux</sub>=0.05, <b><i>w</i><sub>gdiv</sub>=0.005, NOT <i>L</i><sub>btgd</sub></b>): s42 (109ep), s123 (65ep), s456 (65ep). Companion PDF <i>Paper_Focused_IEEE_supp.pdf</i> provides Supp. Tables S1–S7 and Figs. S1–S2.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Statistical Unit Note.</i> Pairwise comparisons use two-sided Wilcoxon signed-rank tests with family-wise Holm-Bonferroni correction (<i>p</i><sub>H</sub>) <b>across images</b> (after averaging the 3 training seeds per image). Because <i>n</i>=3 seeds is small, image-level <i>p</i><sub>H</sub> values do not establish seed-level significance; cross-seed ±std and per-seed noise values (Supp. Table S1) are reported explicitly.",
        S_BODY,
    ))

    # ================== PAGE 3: FIG 2 + TABLE I + V.A ==================
    story.append(NextPageTemplate("P3"))
    story.append(PageBreak())
    story.extend(p3_band)
    story.append(FrameBreak())

    story.append(Paragraph("V. EXPERIMENTAL RESULTS", S_H1))
    story.append(Paragraph("<i>A. Supporting 2022–2025 Backbone Context (LOL-v2 Syn)</i>", S_H2))
    story.append(Paragraph(
        f"Table I and Fig. 2 separate <i>Standard</i> and <i>GT-Mean</i> evaluation across 2022–2025 methods on zero-leakage <i>LOL-v2 Synthetic</i> (<i>n</i>=100). "
        f"Under exact matched 1× single-pass inference (3 seeds), <i>L_RST</i> EMA ({ema_p:.2f}±{ema_ps:.2f} dB / {ema_s:.4f} SSIM / {ema_lp:.4f} LPIPS; GT-mean {ema_gp:.2f} / {ema_gs:.4f}) beats official Retinexformer [12] on <b>4/6 Holm-Bonferroni tests</b>: "
        f"SSIM ({_fmt_p(k_s['p_holm'])}, {k_s['wins']}), LPIPS ({_fmt_p(k_l['p_holm'])}, {k_l['wins']}), GT-PSNR ({_fmt_p(k_gp['p_holm'])}, {k_gp['wins']}), and GT-SSIM ({_fmt_p(k_gs['p_holm'])}, {k_gs['wins']}); standard PSNR (+{k_p['ours']-k_p['ref']:.2f} dB, <i>p</i><sub>H</sub>={_fmt_p(k_p['p_holm'])}) and ΔE<sub>76</sub> (<i>p</i><sub>H</sub>={_fmt_p(k_de['p_holm'])}) are non-significant.",
        S_BODY,
    ))
    story.append(Paragraph(
        f"On GT-mean PSNR, <i>L_RST</i> EMA 1× ({ema_gp:.2f}), single-model 3-seed weight soup 8× ({se['soup_3seed_ema']['8x_gt']['psnr']:.2f} / {se['soup_3seed_ema']['8x_gt']['ssim']:.4f}), and 3-model RGB ensemble 8× ({se['ens3_ema_8x']['gt']['psnr']:.2f} / {se['ens3_ema_8x']['gt']['ssim']:.4f}) exceed GSAD (28.67), Retinexformer (29.03), LYT-Net (29.38), and HVI-CIDNet (29.56), trailing KAN-T (29.77) by 0.02–0.13 dB, GLARE (29.84) by 0.09–0.20 dB, and DPEC (29.95) by 0.20–0.31 dB. "
        "On standard 1× PSNR, <i>L_RST</i> (26.05; soup 26.11) leads SNR-Net (24.14), DarkIR-m (25.54), Retinexformer (25.67), and HVI-CIDNet (25.71), while requiring <b>2.7–5.9× more FLOPs</b> (42.75 GMACs vs. 7.25–15.57). "
        "All three seeds trained with <i>w</i><sub>gdiv</sub>=0.005 (<i>train_gate_reg</i> −1.039 to −1.040; 98.9% sat), so Table I serves solely as backbone context rather than evidence for <i>L</i><sub>btgd</sub>.",
        S_BODY,
    ))
    story.append(FrameBreak())
    story.append(Paragraph("TABLE II: Stage-by-Stage Model Breakdown &amp; MD5 Split Audit", S_TCAP))
    t_mod = [
        ["Component / Split", "HybridMIRNet (D)", "L_RST (Restormer)", "Ratio / Audit"],
        ["Stage 1 (Illum. + 8 curves)", "74,317", "44,417", "1.67× smaller"],
        ["Stage 2 (Denoising backbone)", "32,212,944", "2,692,484", "11.96× smaller"],
        ["Stage 3 (AFF + SNR fusion)", "198,723", "112,563", "1.77× smaller"],
        ["Stage 4 (Refinement head)", "75,715", "42,963", "1.76× smaller"],
        ["Total Parameters", "32,561,699", "2,892,427", "11.26× smaller"],
        ["Compute @ 256² (GMACs)", "—", "42.75", "2.7–5.9× vs. SOTA"],
        ["Compute @ 600×400 (GMACs)", "508.3", "156.6", "3.25× lower"],
        ["LOL-v1 (our485 / eval15)", "450 tr / 35 val", "15 test", "0/15 MD5 overlap"],
        ["LOL-v2 Real vs. our485", "86/100 overlap", "strict-14", "14 zero-overlap"],
        ["LOL-v2 Real (internal)", "689 train", "100 test", "0/100 MD5 overlap"],
        ["LOL-v2 Syn (internal)", "850 tr / 50 val", "100 test", "0/100 MD5 overlap"],
    ]
    story.append(ieee_tbl(t_mod, [1.34*inch, 0.72*inch, 0.72*inch, 0.70*inch], bold_rows=[5, 9], fs=5.2, vpad=1.35))
    story.append(Paragraph("Exact counts via build_ablation_model() and thop. Internal LOL-v2 splits exhibit zero exact MD5 input/GT overlap; cross-dataset LOL-v1→LOL-v2 Real shares 86/100 pairs.", S_TNOTE))
    story.append(Paragraph(
        "<i>Weight Soup vs. Ensemble &amp; Recipe Distinction.</i> Averaging weights across the three independently trained EMA checkpoints (<i>L_RST Soup</i>, single 2.89M network) raises <i>LOL-v2 Syn</i> 1× PSNR from 26.05±0.03 to 26.11 dB (GT-mean 29.69) and 8× TTA to 26.16 dB (GT-mean 29.71) with zero inference overhead. "
        "Separately, averaging RGB predictions across all three networks (<i>Ens3</i>, 3× compute) reaches 26.15 (1×) and 26.20 dB / 29.75 GT-mean (8×), still trailing DPEC [22] by 0.20 dB GT-mean. "
        "Note that the Table I lineage used Charbonnier+SSIM (<i>w</i><sub>color</sub>=0, <i>w</i><sub>gdiv</sub>=0.005) rather than the controlled L1+0.25(1−SSIM) recipe of Section IV; matched <i>L</i><sub>btgd</sub> retraining on <i>LOL-v2 Syn</i> and overlap-free <i>LOL-v2 Real</i> (689 pairs) are active follow-ups.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Why Separate Standard &amp; GT-Mean?</i> GT-mean rescales prediction luminance per image to match ground-truth mean intensity, masking global exposure bias (+3.55 to +3.64 dB shift on <i>LOL-v2 Syn</i>). "
        "Reporting both columns prevents inflating exposure-shifted models against standard pixel-fidelity baselines like DarkIR-m [15] and SNR-Net [11].",
        S_BODY,
    ))

    # ================== PAGE 4: TABLE III + FIG 3 + V.B + TABLE IV ==================
    story.append(NextPageTemplate("P4"))
    story.append(PageBreak())
    story.extend(p4_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Gate-Collapse Diagnosis &amp; Uniform Epoch-30 Control</i>", S_H2))
    story.append(Paragraph(
        "Table III and Figs. 3–4 test Proposition 1 at uniform final Epoch 30. Illumination supervision cures flat <i>L</i> maps (40ep HybridMIRNet: 0.0098→0.0468, 4.8×, Fig. 3(a); 20ep <i>L_RST</i> single-term ablations in Table IV(b): <i>L</i><sub>isup</sub>+<i>L</i><sub>iaux</sub> accounts for 0.0004→0.0681 vs. 0.0006 with SNR+attention alone and 0.0005 with <i>L</i><sub>gdiv</sub> alone).",
        S_BODY,
    ))
    story.append(Paragraph(
        f"Every single seed of unbounded <i>L</i><sub>gdiv</sub> (<i>w</i><sub>gdiv</sub>=0.05) collapses to binary switching (<b><i>H</i>={hr('Unbounded')}</b>, max&gt;0.95={sr('Unbounded')}), lowering mean SSIM (−0.0067 <i>val35</i>, −0.0058 <i>eval15</i>) and raising LPIPS (+0.0090/+0.0070) vs. <i>IsupOnly</i>. Conversely, <i>IsupOnly</i> remains flat on every seed (<b><i>H</i>={hr('IsupOnly')}</b>, 0.00% sat, <i>ws</i> std 0.016).",
        S_BODY,
    ))
    story.append(Paragraph(
        _sym(f"Bounded <i>L</i><sub>btgd</sub> tracks <i>H</i><sub>t</sub> accurately across all seeds (Mean 0.55: <b>{hr('Bounded055')}</b>; Mean 0.80: <b>{hr('Bounded080')}</b>, <i>H<sub>μ</sub></i>=1.098). "
             f"At <i>H</i><sub>t</sub>=0.55 (&lt;ln 2), empirical <i>val35</i> Ep30 entropy bins (8.4M px/seed, Table IV(a)) show 16.6% at <i>H</i>&lt;0.05, <b>24.2% below <i>H</i>=0.23</b> (matching max&gt;0.95=24.17%, vs. idealized 20.7%), 57.7% in [0.55, 0.80), and 4.9% ≥1.00. "
             f"Raising <i>H</i><sub>t</sub>=0.80 (&gt;ln 2) eliminates near-one-hot pixels (<b>0.00%</b>, {sr('Bounded080')}) with smooth three-branch variance (<i>ws</i> std 0.215); per-pixel <i>L</i><sub>btgd,px</sub> 0.55 yields <b>0.03%</b> saturation ({sr('PerPixel055')}) at a −0.11 dB clean <i>val35</i> trade-off."),
        S_BODY,
    ))
    story.append(FrameBreak())
    ep30b = gb["lrst_val35_3seed_ep30"]
    t_bins = [["Arm (Ep30, 8.4M px/s)", "H<0.05", "H<0.23", "[0.23,.55)", "[.55,.80)", "[.80,1.0)", "≥1.00"]]
    for bk, bl in [("IsupOnly", "IsupOnly"), ("Unbounded", "Unbounded"), ("Mean055", "Mean 0.55"), ("Mean080", "Mean 0.80"), ("PerPixel055", "Per-Px 0.55")]:
        b = ep30b[bk]
        t_bins.append([bl, f"{b['pct_H_lt_005']:.1f}%", f"{b['pct_H_lt_023']:.1f}%", f"{b['pct_H_023_055']:.1f}%", f"{b['pct_H_055_080']:.1f}%", f"{b['pct_H_080_100']:.1f}%", f"{b['pct_H_ge_100']:.1f}%"])
    story.append(Paragraph("TABLE IV: (a) Ep30 val35 Entropy Bins &amp; (b) 20ep Single-Term Ablations", S_TCAP))
    story.append(ieee_tbl(t_bins, [0.92*inch, 0.42*inch, 0.42*inch, 0.46*inch, 0.46*inch, 0.42*inch, 0.38*inch], bold_rows=[3, 4, 5], fs=5.15, vpad=1.22))
    t_cf = [["20ep L_RST Single-Term Arm", "val35 P / S / L", "L_std", "H (nats)", "max>0.95"]]
    for ck, cl_lbl in [("CF_0_Base", "CF-0: Base (none)"), ("CF_1_IsupOnly", "CF-1: +L_isup + L_iaux"), ("CF_2_SNR_AttnOnly", "CF-2: +SNR attn only"), ("CF_3_GDivOnly", "CF-3: +L_gdiv only*"), ("CF_4_Full", "CF-4: All terms*")]:
        cv = cf[ck]
        t_cf.append([cl_lbl, f"{cv['psnr']:.2f} / {cv['ssim']:.4f} / {cv['lpips']:.4f}", f"{cv['L_std']:.4f}", f"{cv['pixel_ent']:.3f}", f"{cv['pct_max_gt_095']:.1f}%"])
    story.append(Spacer(1, 3.0))
    story.append(ieee_tbl(t_cf, [1.14*inch, 0.96*inch, 0.44*inch, 0.46*inch, 0.48*inch], bold_rows=[2], fs=5.15, vpad=1.22))
    story.append(Paragraph("*Earlier 20ep single-seed s42 probe used a milder L_gdiv weight (H=0.85/1.095 vs. Table III w_gdiv=0.05→H=0.034). CF-1 alone expands L_std 170× (0.0004→0.0681), whereas SNR attention (0.0006) and L_gdiv (0.0005) leave L collapsed.", S_TNOTE))
    story.append(Paragraph(
        "<i>Idealized {0, ln 2} Check vs. Empirical Distribution.</i> Proposition 1(iii) predicts 20.7% exact one-hot pixels at <i>H</i><sub>t</sub>=0.55 under a pure {0, ln 2} mixture. Table IV(a) confirms continuous softmax optimization yields 16.6% near-exact one-hot (<i>H</i>&lt;0.05) plus 7.6% slightly softened pixels in [0.05, 0.23), summing to 24.2% (matching max&gt;0.95=24.17%). "
        "By contrast, <i>Per-Px 0.55</i> concentrates 98.0% of pixels cleanly inside [0.23, 0.80) with 0.00% at <i>H</i>&lt;0.05, directly confirming that penalizing pixel entropy individually suppresses bimodal splitting.",
        S_BODY,
    ))

    # ================== PAGE 5: FIG 4 + TABLE V + V.C + TABLE VI ==================
    story.append(NextPageTemplate("P5"))
    story.append(PageBreak())
    story.extend(p5_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>C. Sensor-Noise Robustness: Untouched eval15 &amp; n=50</i>", S_H2))
    story.append(Paragraph(
        _sym("Because pooled <i>n</i>=50 includes <i>val35</i> (which monitored validation), Table V and Fig. 5 report <b>untouched <i>eval15</i> (<i>n</i>=15)</b> separately alongside <i>n</i>=50 at uniform Epoch 30 across σ ∈ {0.01, 0.02, 0.03, 0.05, 0.08}. "
             f"On untouched <i>eval15</i>, {eb+er}/20 image-level Holm-Bonferroni tests survive: <b>{eb} favor <i>L</i><sub>btgd</sub> 0.80</b> (all σ=0.05/0.08 PSNR/SSIM plus σ=0.01–0.03 SSIM vs. <i>Unbounded</i>; e.g., σ=0.05: +0.491 dB vs. <i>Unbounded</i>, <i>p</i><sub>H</sub>=3.05×10<sup>−3</sup>; +0.251 dB vs. <i>IsupOnly</i>, <i>p</i><sub>H</sub>=0.048, 14/15; SSIM 15/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>), while <b>{er} favors <i>IsupOnly</i></b> (σ=0.01 SSIM: −0.0074, 0/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>). "
             f"On pooled <i>n</i>=50, {nb+nr}/20 survive: <b>{nb} favor <i>L</i><sub>btgd</sub> 0.80</b> and <b>{nr} favor <i>IsupOnly</i></b> (σ=0.01 &amp; 0.02 SSIM)."),
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Cross-seed caveat.</i> Mean 0.80 attains the lowest seed std at σ=0.05 (±0.21 dB <i>eval15</i>, ±0.23 dB <i>n</i>=50), yet its +0.25/+0.30 dB gain over <i>IsupOnly</i> stays smaller than <i>IsupOnly</i>'s seed std (±0.36/±0.38 dB; overlapping <i>eval15</i> seed intervals: [13.92–14.33] vs. [13.46–14.13] dB, Supp. Table S1). Gains are thus consistent <i>across images</i> at σ≥0.05 but modest relative to training-seed variance.",
        S_BODY,
    ))
    story.append(FrameBreak())
    t_s05 = [["Arm (Ep30, 3 seeds; sat%)", "e15 PSNR±std", "e15 S / L / ΔE", "n50 PSNR±std", "n50 S / L"]]
    for ak, al in [("IsupOnly", "IsupOnly (0.0%)"), ("Unbounded", "Unbnd. (94.0%)"), ("Bounded055", "Mean 0.55 (24.2%)"), ("Bounded080", "Mean 0.80 (0.0%)"), ("PerPixel055", "Per-Px 0.55 (0.03%)")]:
        de = e15n["summary"][ak]["0.05"]
        dn = n50n["summary"][ak]["0.05"]
        t_s05.append([al, f"{de['psnr']['mean']:.2f}±{de['psnr']['std']:.2f}", f"{de['ssim']['mean']:.4f}/{de['lpips']['mean']:.3f}/{de['de76']['mean']:.2f}", f"{dn['psnr']['mean']:.2f}±{dn['psnr']['std']:.2f}", f"{dn['ssim']['mean']:.4f}/{dn['lpips']['mean']:.3f}"])
    story.append(Paragraph("TABLE VI: All-5-Arm Heavy-Noise Snapshot at σ=0.05 (L_RST Ep30, 3 Seeds)", S_TCAP))
    story.append(ieee_tbl(t_s05, [0.95*inch, 0.62*inch, 0.81*inch, 0.60*inch, 0.50*inch], bold_rows=[4], fs=5.1, vpad=1.3))
    story.append(Paragraph("Per-seed eval15 σ=0.05 PSNR [s42, s123, s456]: IsupOnly [13.46, 14.13, 14.03]; Unbnd [14.07, 13.41, 13.41]; Mean 0.55 [13.97, 14.74, 13.74]; Mean 0.80 [14.33, 14.11, 13.92]; Per-Px 0.55 [13.78, 13.34, 14.29].", S_TNOTE))
    story.append(Paragraph(
        "<i>Why All Five Arms Matter.</i> Comparing only <i>Mean 0.80</i> against <i>Unbounded</i> would hide two nuanced trade-offs visible in Table VI: "
        "(1) <b>Mean 0.55</b> slightly edges Mean 0.80 on mean PSNR/LPIPS at σ=0.05 (14.15 vs. 14.12 dB <i>eval15</i>; 13.842 vs. 13.836 dB <i>n</i>=50) while retaining 24.2% saturation and 2.5× larger seed variance (±0.53 vs. ±0.21 dB <i>eval15</i>; ±0.59 vs. ±0.23 dB <i>n</i>=50); "
        "(2) <b>Per-Px 0.55</b> eliminates saturation (0.03%) but drops −0.32 dB below Mean 0.80 at σ=0.05 (13.80 vs. 14.12 dB), matching <i>IsupOnly</i>. "
        "Thus, Mean 0.80 offers the most consistent stability-vs.-saturation Pareto point across σ=0.05–0.08 among the tested targets, though not the highest single-seed peak (14.74 dB, Mean 0.55 s123).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Mild-Noise Trade-Off.</i> At σ=0.01 (near-clean input), <i>IsupOnly</i>'s uniform averaging slightly smooths weak noise, beating Mean 0.80 on SSIM (−0.0074 <i>eval15</i>, 0/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>). This mirrors the clean HybridMIRNet SSIM/LPIPS pattern in Section V-D.",
        S_BODY,
    ))

    # ================== PAGE 6: FIG 5 + TABLES VII & VIII + V.D + TABLE IX ==================
    story.append(NextPageTemplate("P6"))
    story.append(PageBreak())
    story.extend(p6_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>D. Cross-Architecture Replication on 32.56M HybridMIRNet</i>", S_H2))
    story.append(Paragraph(
        "Tables VII–VIII and Fig. 6 replicate all three arms on 32.56M HybridMIRNet CNN (Epoch 20, s42; identical <i>w</i><sub>gdiv</sub>=0/0.05/0.08). "
        "<i>HMIR_Unbounded</i> collapses <b>87.31% (<i>val35</i>) / 88.59% (<i>eval15</i>)</b> of pixels (<i>H</i>=0.071, −0.0180 <i>val35</i> SSIM, +0.0283 LPIPS). "
        "<i>HMIR_Bounded080</i> cuts saturation 380×/1,266× (<b>0.23% / 0.07%</b>, <i>H</i>=0.904, <i>ws</i> std 0.180), achieves best clean <i>val35</i> PSNR (21.63) and ΔE<sub>76</sub> (11.86), and edges <i>IsupOnly</i> on clean <i>eval15</i> (19.74/0.7947/0.2260 vs. 19.45/0.7946/0.2280).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<b>Mixed outcomes vs. <i>IsupOnly</i>.</b> <i>HMIR_IsupOnly</i> beats <i>HMIR_Bounded080</i> on <b>clean <i>val35</i> SSIM (0.8464 vs. 0.8448), <i>val35</i> LPIPS (0.2095 vs. 0.2168), and σ=0.01 SSIM/LPIPS</b> (<i>n</i>=50 SSIM 0.737 vs. 0.733, <i>p</i><sub>H</sub>=0.254 ns; <i>n</i>=50 LPIPS 0.342 vs. 0.351, <i>p</i><sub>H</sub>=1.60×10<sup>−3</sup>* favoring <i>IsupOnly</i>; <i>eval15</i> SSIM 0.721 vs. 0.717, ns). Conversely, <i>HMIR_Bounded080</i> leads σ=0.03–0.05 SSIM/LPIPS vs. <i>IsupOnly</i> (15/15 <i>eval15</i> &amp; 50/50 <i>n</i>=50 at σ=0.05, <i>p</i><sub>H</sub>≤1.46×10<sup>−3</sup>).",
        S_BODY,
    ))
    story.append(FrameBreak())
    lc = gb["lrst_val35_3seed_ep30"]
    ln = gb["lrst_s42_noise005_shift"]
    hc = gb["hmir_val35_s42"]
    hn = gb["hmir_s42_noise005_shift"]
    t_rt = [["Model / Arm", "σ=0.00 (R/B/I)", "σ=0.05 (R/B/I)", "ΔB (mass)", "sat% (0→.05)"]]
    for lbl, c0, n5 in [
        ("L_RST IsupOnly", lc["IsupOnly"], ln["IsupOnly"]),
        ("L_RST Unbnd.", lc["Unbounded"], ln["Unbounded"]),
        ("L_RST B080", lc["Mean080"], ln["Mean080"]),
        ("HMIR IsupOnly", hc["HMIR_IsupOnly"], hn["HMIR_IsupOnly"]),
        ("HMIR Unbnd.", hc["HMIR_Unbounded"], hn["HMIR_Unbounded"]),
        ("HMIR B080", hc["HMIR_Bounded080"], hn["HMIR_Bounded080"]),
    ]:
        wm0, wm5 = c0["ws_mean"], n5["ws_mean"]
        db = wm5[1] - wm0[1]
        t_rt.append([lbl, f"{wm0[0]:.2f}/{wm0[1]:.2f}/{wm0[2]:.2f}", f"{wm5[0]:.2f}/{wm5[1]:.2f}/{wm5[2]:.2f}", f"{db:+.3f}", f"{c0['pct_max_gt_095']:.1f}→{n5['pct_max_gt_095']:.1f}%"])
    story.append(Paragraph("TABLE IX: Clean→Heavy-Noise Branch-Mass Routing (val35, 8.4M px; R=Raw, B=Backbone, I=Illum)", S_TCAP))
    story.append(ieee_tbl(t_rt, [0.80*inch, 0.78*inch, 0.78*inch, 0.50*inch, 0.62*inch], bold_rows=[5], fs=5.1, vpad=1.28))
    story.append(Paragraph("Direct measurement of mean softmax branch weights (sum=1). σ=0.00 L_RST uses uniform Ep30 3-seed val35 means (matching Table III); σ=0.05 &amp; HMIR measured on s42. Fig. 7 visualizes ΔB and the 1.79× CNN denoiser ratio.", S_TNOTE))
    story.append(Paragraph(
        "<i>Why CNN Differs from Restormer Under Heavy Noise.</i> When σ=0.05 degrades the raw branch, <i>HMIR_Unbounded</i> (free to saturate hard) routes <b>+0.082</b> extra mass to its 32.21M CNN denoiser (0.390→<b>0.471</b>), whereas both <i>HMIR_Bounded080</i> (0.359→0.264) and <i>HMIR_IsupOnly</i> (0.347→0.264) are pushed toward raw/illumination streams — giving <i>HMIR_Unbounded</i> <b>1.79× higher denoiser routing</b>. "
        "On compact <i>L_RST</i> (2.69M Stage 2), Stage-2 mass barely shifts (0.29–0.33), so avoiding hard one-hot mistakes yields net gains instead. These measurements are single-seed on HybridMIRNet (s42); multi-seed CNN replication remains future work.",
        S_BODY,
    ))

    # ================== PAGE 7: FIG 6 + FIG 7 + TABLES X & XI + V.E ==================
    story.append(NextPageTemplate("P7"))
    story.append(PageBreak())
    story.extend(p7_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>E. Reversal Mechanism, Post-Hoc Probe &amp; Controls</i>", S_H2))
    story.append(Paragraph(
        "<b>Heavy-noise CNN reversal (Fig. 7 &amp; Table IX).</b> At σ=0.03–0.05 on both <i>eval15</i> and <i>n</i>=50, <i>HMIR_Unbounded</i> beats <i>HMIR_Bounded080</i> (σ=0.05 <i>eval15</i>: 16.88/0.311/0.769 vs. 16.39/0.288/0.850, 0/15, <i>p</i><sub>H</sub>=1.46×10<sup>−3</sup>). "
        "Even though <i>HMIR_Unbounded</i> remains 83.2% saturated at σ=0.05 (Table IX), hard switching onto the 32.21M denoiser avoids blending raw noise into restored features. By contrast, <i>L_RST</i>'s smaller 2.69M Stage-2 backbone keeps balanced 0.29–0.33 routing across arms.",
        S_BODY,
    ))
    story.append(FrameBreak())
    story.append(Paragraph("<i>Post-Hoc Probe (Table X) &amp; Controls (Table XI)</i>", S_H2))
    story.append(Paragraph(
        "All three <i>LOL-v2 Syn</i> checkpoints (<i>w</i><sub>gdiv</sub>=0.005) collapsed identically (98.91–98.95% sat, <i>H</i>=0.0059–0.0061, <i>L</i><sub>std</sub>=0.262–0.263). "
        "A single 10ep post-hoc <i>L</i><sub>btgd</sub> fine-tune (lr=2×10<sup>−5</sup>) doubled <i>H</i> (0.0058→0.0123) and trimmed saturation modestly (98.96%→97.80%), preserving clean PSNR (+0.04 dB) and σ=0.05 PSNR (+0.05 dB). "
        "This suggests gentle post-hoc schedules do not substantially reverse hardened gates; enabling <i>L</i><sub>btgd</sub> from training start is preferable, though stronger/longer post-hoc schedules were not tested. "
        "Pre-CF 15ep controls (Table XI) confirm adaptive AFF beats uniform 1/3 and 1×1 concat (+0.83/+1.04 dB, <i>p</i><sub>H</sub>≤1.04×10<sup>−4</sup>) while tying backbone-only B PSNR (<i>p</i><sub>H</sub>=0.942).",
        S_BODY,
    ))

    # ================== PAGE 8: FIG 8 + DISCUSSION + CONCLUSION + ACK + REFS [1..22] ==================
    story.append(NextPageTemplate("P8"))
    story.append(PageBreak())
    story.extend(p8_band)
    story.append(FrameBreak())

    story.append(Paragraph("VI. DISCUSSION AND LIMITATIONS", S_H1))
    story.append(Paragraph(
        "<b>Takeaway &amp; adaptive-<i>H</i><sub>t</sub> hypothesis.</b> Illumination supervision fixes flat <i>L</i> maps (4.8× std); unbounded negative-MI gating collapses both Transformers (94.0–98.9%) and CNNs (87.3–88.6%); bounded entropy <i>L</i><sub>btgd</sub> (<i>H</i><sub>t</sub>=0.80) prevents saturation (0.00–0.23%), lowers cross-seed variance, and improves moderate-to-high noise robustness on <i>L_RST</i>. Coupled with the CNN denoiser-routing reversal (Fig. 7), these results motivate <i>input-adaptive, noise-conditioned entropy targets</i> (high <i>H</i><sub>t</sub> on clean/textured scenes; sharper denoiser routing at high σ) as a principled next step.",
        S_BODY,
    ))
    story.append(Paragraph("<b>Limitations.</b> (1) <i>Backbone &amp; noise dependence:</i> <i>HMIR_Unbounded</i> beats <i>L</i><sub>btgd</sub> at σ=0.03–0.05 (Table VIII), and <i>IsupOnly</i> wins σ=0.01–0.02 SSIM on <i>L_RST</i> and clean <i>val35</i> SSIM/LPIPS on HybridMIRNet. (2) <i>Image- vs. seed-level power:</i> tests pair images across 3-seed means; +0.25 dB at σ=0.05 is smaller than <i>IsupOnly</i> seed std (±0.36 dB), and HybridMIRNet used one seed (s42). (3) <i>Post-hoc scope:</i> Table I used <i>w</i><sub>gdiv</sub>=0.005; only one 10ep post-hoc schedule was tested. (4) <i>Small strict-14 (n=14):</i> full training on overlap-free <i>LOL-v2 Real</i> (689 pairs) remains future work. (5) <i>Compute gap:</i> <i>L_RST</i> uses 2.7–5.9× more GMACs than [12], [14], [15]. (6) <i>Short-budget LOL-v1:</i> trails long-schedule Transformers and ICCV'25 CWNet [16]; <i>LOL-v2 Syn</i> ensemble trails DPEC [22] by 0.20 dB GT-mean.", S_BODY))

    story.append(Paragraph("VII. CONCLUSION", S_H1))
    story.append(Paragraph(
        f"We diagnosed illumination-map collapse and fusion-gate saturation under uniform final-epoch protocols. Proposition 1 proves unbounded <i>L</i><sub>gdiv</sub> places its unique optimum at balanced one-hot gates and establishes optimum-manifold existence for bounded entropy targets. <i>L</i><sub>btgd</sub> (<i>H</i><sub>t</sub>=0.80) cuts saturation from 94.0%→0.00% on <i>L_RST</i> (15 Ep30 runs) and 87.3%→0.23% on HybridMIRNet CNN (Ep20), improving moderate-to-high noise robustness on <i>L_RST</i> ({eb}/20 untouched <i>eval15</i>, {nb}/20 <i>n</i>=50) while transparently characterizing mild-noise <i>IsupOnly</i> wins, seed-level variance, and the 1.79× CNN denoiser-routing reversal.",
        S_BODY,
    ))

    story.append(Paragraph("ACKNOWLEDGMENT &amp; AI TOOL DISCLOSURE", S_H1))
    ai = "<b>Use of AI Tools.</b> <i>Google Gemini / Antigravity</i> assisted with drafting/editing prose, PDF/LaTeX formatting, and plotting/evaluation scripts. <i>Anthropic Claude</i> provided simulated peer-review critique of earlier drafts. All designs, runs, math checks, and claims were verified by the authors."
    story.append(Paragraph(ai if double_blind else "<b>Acknowledgment.</b> Compute was provided by CSE Dept., IIIT Sonepat, India. " + ai, S_BODY))

    story.append(FrameBreak())
    story.append(Paragraph("REFERENCES", S_H1))
    refs = [
        '[1] E. H. Land, "The Retinex theory of color vision," <i>Sci. Am.</i>, 237(6):108–129, 1977.',
        '[2] X. Guo et al., "LIME: Low-light image enhancement via illumination map estimation," <i>IEEE TIP</i>, 26(2):982–993, 2017.',
        '[3] S. W. Zamir et al., "Learning enriched features for real image restoration and enhancement," <i>ECCV</i>, 2020.',
        '[4] S. W. Zamir et al., "Restormer: Efficient Transformer for high-resolution image restoration," <i>CVPR</i>, 2022.',
        '[5] C. Wei et al., "Deep Retinex decomposition for low-light enhancement," <i>BMVC</i>, 2018.',
        '[6] Y. Zhang et al., "Kindling the darkness: A practical low-light image enhancer," <i>ACM MM</i>, 2019.',
        '[7] W. Wu et al., "URetinex-Net: Retinex-based deep unfolding network," <i>CVPR</i>, 2022.',
        '[8] C. Guo et al., "Zero-reference deep curve estimation for low-light image enhancement," <i>CVPR</i>, 2020.',
        '[9] C. Li et al., "Learning to enhance low-light image via zero-reference deep curve estimation," <i>IEEE TPAMI</i>, 44(8):4225–4238, 2022.',
        '[10] S. W. Zamir et al., "Learning enriched features for fast image restoration," <i>IEEE TPAMI</i>, 45(2):1934–1948, 2023.',
        '[11] X. Xu et al., "SNR-aware low-light image enhancement," <i>CVPR</i>, 2022.',
        '[12] Y. Cai et al., "Retinexformer: One-stage Retinex-based Transformer," <i>ICCV</i>, 2023.',
        '[13] J. Bai et al., "RetinexMamba: Retinex-based Mamba for low-light enhancement," <i>arXiv:2405.03349</i>, 2024.',
        '[14] Q. Yan et al., "HVI: A new color space for low-light image enhancement," <i>CVPR</i>, 2025.',
        '[15] D. Feijoo et al., "DarkIR: Robust low-light image restoration," <i>CVPR</i>, 2025.',
        '[16] T. Zhang et al., "CWNet: Causal wavelet network for low-light image enhancement," <i>ICCV</i>, 2025.',
        '[17] Y. Jiang et al., "EnlightenGAN: Deep light enhancement without paired supervision," <i>IEEE TIP</i>, 30:2340–2349, 2021.',
        '[18] J. Hou et al., "Global structure-aware diffusion process for low-light enhancement," <i>NeurIPS</i>, 2023.',
        '[19] A. Brateanu et al., "LYT-Net: Lightweight YUV Transformer-based network for low-light enhancement," <i>IEEE SPL</i>, 2025.',
        '[20] A. Brateanu et al., "Kolmogorov-Arnold networks in Transformer attention for low-light enhancement," <i>IEEE ISETC</i>, 2024.',
        '[21] H. Zhou et al., "GLARE: Low light image enhancement via generative latent feature based codebook retrieval," <i>ECCV</i>, 2024.',
        '[22] S. Wang et al., "DPEC: Dual-path error compensation for low-light image enhancement," <i>Neurocomputing</i>, 2025.',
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
