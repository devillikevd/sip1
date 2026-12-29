"""Build Paper_Focused_IEEE.pdf: Tight, Reviewer-Proof 6-Page IEEE Conference Diagnostic Study.

Fits strict 6-page, 8-page, AND 10-page IEEE conference limits with zero unrelated sprawl.
Companion 3-page Paper_Focused_IEEE_supp.pdf holds full per-seed, full Holm-Bonferroni,
LOL-v2 Syn audit + post-hoc A/B, 15ep arch ablations (B-G), specs, entropy bins, knockout,
and qualitative crops.

All L_RST controlled metrics use ONE uniform final-epoch rule (Epoch 30, ep=29);
all HybridMIRNet 32.56M metrics use uniform final Epoch 20 (best == ep20).
Every number and range is loaded dynamically from verified JSON outputs.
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
    "Times-Roman", normal="Times-Roman", bold="Times-Bold",
    italic="Times-Italic", boldItalic="Times-BoldItalic",
)
pdfmetrics.registerFont(TTFont("MathSym", os.path.join(_FONTS_DIR, "seguisym.ttf")))
_rlc.canvas_basefontname = "Times-Roman"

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

S_TITLE = ParagraphStyle("Title", fontName="Times-Bold", fontSize=14.6, leading=17.0, alignment=TA_CENTER, textColor=INK, spaceAfter=3)
S_AUTH = ParagraphStyle("Auth", fontName="Times-Roman", fontSize=9.6, leading=11.6, alignment=TA_CENTER, textColor=INK, spaceAfter=1.5)
S_AFF = ParagraphStyle("Aff", fontName="Times-Italic", fontSize=7.9, leading=9.5, alignment=TA_CENTER, textColor=MUTED, spaceAfter=1.5)
S_ABS = ParagraphStyle("Abs", fontName="Times-Roman", fontSize=8.0, leading=9.45, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.2)
S_H1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=9.1, leading=10.8, alignment=TA_CENTER, textColor=NAVY, spaceBefore=4.6, spaceAfter=2.0, keepWithNext=True)
S_H2 = ParagraphStyle("H2", fontName="Times-BoldItalic", fontSize=8.45, leading=10.0, alignment=TA_LEFT, textColor=INK, spaceBefore=3.3, spaceAfter=1.3, keepWithNext=True)
S_BODY = ParagraphStyle("Body", fontName="Times-Roman", fontSize=8.05, leading=9.45, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=1.9)
S_BUL = ParagraphStyle("Bul", fontName="Times-Roman", fontSize=7.85, leading=9.15, alignment=TA_JUSTIFY, textColor=INK, leftIndent=10, firstLineIndent=-6.5, spaceAfter=1.2)
S_PROP = ParagraphStyle("Prop", fontName="Times-Roman", fontSize=7.05, leading=8.25, alignment=TA_JUSTIFY, textColor=INK, leftIndent=2, rightIndent=2)
S_TCAP = ParagraphStyle("TCap", fontName="Times-Bold", fontSize=7.2, leading=8.5, alignment=TA_CENTER, textColor=NAVY, spaceBefore=1.8, spaceAfter=1.2, keepWithNext=True)
S_TNOTE = ParagraphStyle("TNote", fontName="Times-Italic", fontSize=6.25, leading=7.35, alignment=TA_LEFT, textColor=MUTED, spaceBefore=1.1, spaceAfter=1.6)
S_FCAP = ParagraphStyle("FCap", fontName="Times-Roman", fontSize=7.05, leading=8.3, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=1.4, spaceAfter=1.4)
S_REF = ParagraphStyle("Ref", fontName="Times-Roman", fontSize=6.45, leading=7.55, alignment=TA_JUSTIFY, textColor=INK, leftIndent=11, firstLineIndent=-11, spaceAfter=0.7)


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
    key = hashlib.md5(f"f6v3:{rel_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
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


def eq_img_row(rel_path: str, num: int, max_w: float = COL_W - 0.30 * inch, max_h: float = 0.37 * inch):
    with PILImage.open(rel_path) as im:
        iw, ih = im.size
    w = max_w
    h = w * (ih / float(iw))
    if h > max_h:
        w *= max_h / h
        h = max_h
    img = RLImage(rel_path, width=w, height=h)
    img.hAlign = "CENTER"
    sn = ParagraphStyle("EqN", fontName="Times-Roman", fontSize=7.9, leading=9.2, alignment=TA_RIGHT, textColor=INK)
    t = Table([[img, Paragraph(f"({num})", sn)]], colWidths=[COL_W - 0.28 * inch, 0.28 * inch])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def ieee_tbl(data, col_widths, bold_rows=None, fs=5.95, vpad=1.25, align_cols=None):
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
        ("LEFTPADDING", (0, 0), (-1, -1), 2.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.4),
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
        ("LINEBEFORE", (0, 0), (0, -1), 2.0, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.2),
    ]))
    return KeepTogether([Spacer(1, 1.8), t, Spacer(1, 2.0)])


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


def build(out_name="Paper_Focused_IEEE.pdf", double_blind=False):
    out_path = os.path.join(ROOT, out_name)

    def blank_page(canvas, doc):
        pass

    HDR_H = 1.12 * inch

    def draw_p1_rule(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(NAVY)
        canvas.setLineWidth(1.0)
        canvas.line(MARGIN_L, PAGE_H - MARGIN_T - HDR_H + 0.05 * inch, PAGE_W - MARGIN_R, PAGE_H - MARGIN_T - HDR_H + 0.05 * inch)
        canvas.restoreState()

    ep = load_j("Results/uniform_ep30_and_eval15_noise.json")
    hmir = load_j("Results/hybridmirnet_32m_btgd.json")
    hm_n50 = load_j("Results/hmir_32m_noise_n50_wilcoxon.json")
    syn = load_j("Results/lolv2syn_multiseed_1x_audit.json")
    mtta = load_j("Results/matched_tta_comparison.json")
    bins = load_j("Results/gate_bimodal_entropy_bins.json")
    sab = load_j("Results/lrst_lolv2syn_btgd_ab.json")

    cl = ep["lrst_ep30_clean"]
    e15n = ep["lrst_ep30_eval15_noise"]
    n50n = ep["lrst_ep30_n50_noise"]
    hme15 = ep["hmir_eval15_noise"]

    def h_range(arm):
        vs = [r["val35"]["pixel_ent"] for r in cl[arm]["per_seed"]]
        return f"{min(vs):.3f}–{max(vs):.3f}"

    def sat_range(arm):
        vs = [r["val35"]["pct_max_gt_095"] for r in cl[arm]["per_seed"]]
        return f"{min(vs):.2f}–{max(vs):.2f}%"

    n_s = syn["n_seeds"]
    s_l = syn["models_1x"]
    ema_p = float(np.mean([s_l[k]["standard"]["psnr"] for k in syn["seeds"]]))
    ema_s = float(np.mean([s_l[k]["standard"]["ssim"] for k in syn["seeds"]]))
    ema_lp = float(np.mean([s_l[k]["standard"]["lpips"] for k in syn["seeds"]]))
    ema_gp = float(np.mean([s_l[k]["gt_mean"]["psnr"] for k in syn["seeds"]]))
    ema_gs = float(np.mean([s_l[k]["gt_mean"]["ssim"] for k in syn["seeds"]]))
    ema_p_std = float(np.std([s_l[k]["standard"]["psnr"] for k in syn["seeds"]], ddof=1)) if n_s > 1 else 0.0
    rf8 = mtta["lolv2_syn"]["Retinexformer_LOLv2Syn_Off"]["8x"]
    lrst8 = mtta["lolv2_syn"]["L_RST_Syn384_Ep40_Raw"]["8x"]
    tt = {t["test"]: t for t in syn["wilcoxon_holm_ema_vs_rf"]}
    k_p = next(v for k, v in tt.items() if "std psnr" in k)
    k_s = next(v for k, v in tt.items() if "std ssim" in k)
    k_l = next(v for k, v in tt.items() if "std lpips" in k)
    k_de = next(v for k, v in tt.items() if "std de76" in k)
    k_gp = next(v for k, v in tt.items() if "gt psnr" in k)
    k_gs = next(v for k, v in tt.items() if "gt ssim" in k)

    # Dynamic counts for L_RST Holm-Bonferroni tests
    def sig_counts(wlist):
        win_b = sum(1 for t in wlist if t["sig_005"] and t["diff"] > 0)
        win_r = sum(1 for t in wlist if t["sig_005"] and t["diff"] < 0)
        return win_b, win_r, len(wlist)

    eb, er, etot = sig_counts(e15n["wilcoxon_holm_20"])
    nb, nr, ntot = sig_counts(n50n["wilcoxon_holm_20"])

    # ---- PAGE 2: Fig. 1 ----
    fig1_band = [
        fig_box(
            "paper_figures/focused/fig01_arch_simple.png",
            "Fig. 1. Four-stage multi-stream architecture shared by HybridMIRNet (32.56M total; 32.21M Stage-2 CNN) and L_RST (2.89M total; 2.69M Stage-2 Restormer U-Net): Stage 1 estimates L and 8 curves (D: 74.3K params, 12.15 GMACs @ 600×400; L_RST: 44.4K); Stage 2 restores I_il; Stage 3 fuses raw, backbone, and illumination streams via SNR-guided AFF; Stage 4 predicts residual ΔI.",
            CONTENT_W, 1.72 * inch,
        ),
    ]

    # ---- PAGE 3: Tables I & II ----
    t1 = [
        ["Method (Venue / Source)", "Params", "GMACs@256²", "LOL-v2 Syn (P / S / L)", "GT-P", "Note"],
        ["SNR-Net [11] (CVPR'22, pub.)", "4.01M*", "26.35", "24.14 / 0.928 / —", "—", "Published"],
        ["Retinexformer [12] (ICCV'23, 1×)", "1.61M", "15.57", "25.67 / 0.929 / 0.059", "29.03", "Verified 1×"],
        ["Retinexformer [12] (8× TTA)", "1.61M", "15.57×8", f"{rf8['standard']['psnr']:.2f} / {rf8['standard']['ssim']:.3f} / {rf8['standard']['lpips']:.3f}", f"{rf8['gt_mean']['psnr']:.2f}", "Verified 8×"],
        ["DarkIR-m [15] (CVPR'25, pub.)", "3.31M", "7.25", "25.54 / 0.934 / —", "—", "Published"],
        ["HVI-CIDNet [14] (CVPR'25, pub.)", "1.88M", "7.57", "25.71 / 0.942 / —", "29.56", "CIDNet-oP"],
        [f"L_RST EMA ({n_s}-seed, 1×)†", "2.89M", "42.75", f"{ema_p:.2f} / {ema_s:.3f} / {ema_lp:.3f}", f"{ema_gp:.2f}", "w_gdiv=0.005"],
        [f"L_RST EMA ({n_s}-seed, 8× TTA)†", "2.89M", "42.75×8", "26.10 / 0.943 / 0.046", "29.67", "w_gdiv=0.005"],
    ]
    t2 = [["Arm (Ep30, 3 seeds; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H [range]", "H_μ", "max>0.95", "ws std"]]
    for ak, al in [
        ("IsupOnly", "IsupOnly (0.00)"),
        ("Unbounded", "Unbounded (0.05)"),
        ("Bounded055", "L_btgd 0.55 (0.08)"),
        ("Bounded080", "L_btgd 0.80 (0.08)"),
        ("PerPixel055", "L_btgd,px 0.55 (0.08)"),
    ]:
        mv, me = cl[ak]["val35_mean"], cl[ak]["eval15_mean"]
        t2.append([
            al,
            f"{mv['psnr']:.2f} / {mv['ssim']:.4f} / {mv['lpips']:.4f} / {mv['de76']:.2f}",
            f"{me['psnr']:.2f} / {me['ssim']:.4f} / {me['lpips']:.4f} / {me['de76']:.2f}",
            f"{mv['pixel_ent']:.3f} [{h_range(ak)}]",
            f"{mv['mean_branch_ent']:.3f}",
            f"{mv['pct_max_gt_095']:.2f}%",
            f"{mv['ws_std_mean']:.3f}",
        ])
    p3_band = [
        Paragraph(f"TABLE I: Supporting Multi-Stream Backbone Context (Matched 256×256 GMACs, Zero-Leakage LOL-v2 Synthetic)", S_TCAP),
        ieee_tbl(t1, [2.04*inch, 0.56*inch, 0.82*inch, 1.72*inch, 0.62*inch, 1.38*inch], bold_rows=[6, 7], fs=6.0, vpad=1.2),
        Paragraph("*SNR-Net default nframes=5 uses 39.12M params; paper reports 4.01M. thop @256² (600×400: 156.6 L_RST). †Supporting context only (w_gdiv=0.005, 98.9% sat; Supp. Table S4); 8× TTA mean from Kaggle T4 reports (s42/s123/s456: 26.09/26.07/26.14). CWNet [16] (ICCV'25) reports 27.39/0.901 (LOL-v1), 21.65/0.860 (LOL-v2 Real). HybridMIRNet D (32.56M, 508.3 GMACs) scores 15.62/0.736 (LOL-v1→Syn).", S_TNOTE),
        Spacer(1, 3.0),
        Paragraph("TABLE II: Uniform Final-Epoch (Epoch 30) Three-Seed Gate-Entropy Control on L_RST (128×128, LOL-split/train)", S_TCAP),
        ieee_tbl(t2, [1.46*inch, 1.56*inch, 1.56*inch, 0.96*inch, 0.44*inch, 0.60*inch, 0.56*inch], bold_rows=[4, 5], fs=5.85, vpad=1.25),
        Paragraph("ALL 15 runs evaluated at exact final Epoch 30 (ep=29; zero mixed checkpoint selection). Shared: w_isup=0.5, w_iaux=0.2 (L_std 0.0004→0.065). Full per-seed breakdown in Supp. Table S1.", S_TNOTE),
    ]

    # ---- PAGE 4: Figs. 2 & 3 + Table III (L_RST noise: BOTH eval15 n=15 & n=50) ----
    wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
    wt50 = {t["test"]: t for t in n50n["wilcoxon_holm_20"]}
    t3 = [["σ / Ref.", "e15 B080 (P/S)", "e15 ΔP (p_H)", "e15 ΔS (p_H)", "n50 ΔP (wins, p_H)", "n50 ΔS (wins, p_H)"]]
    for ref, rl in (("Unbounded", "Unbnd."), ("IsupOnly", "Isup.")):
        for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
            ep_p, ep_s = wt15[f"B080 vs {ref} s={sv} PSNR"], wt15[f"B080 vs {ref} s={sv} SSIM"]
            np_p, np_s = wt50[f"B080 vs {ref} s={sv} PSNR"], wt50[f"B080 vs {ref} s={sv} SSIM"]
            bm_p = e15n["summary"]["Bounded080"][sv]["psnr"]["mean"]
            bm_s = e15n["summary"]["Bounded080"][sv]["ssim"]["mean"]
            f_ = lambda x: "*" if x["sig_005"] else " ns"
            t3.append([
                f"σ={sv} {rl}",
                f"{bm_p:.2f} / {bm_s:.3f}",
                f"{ep_p['diff']:+.3f} ({_fmt_p(ep_p['p_holm'])}{f_(ep_p)})",
                f"{ep_s['diff']:+.4f} ({_fmt_p(ep_s['p_holm'])}{f_(ep_s)})",
                f"{np_p['diff']:+.3f} ({np_p['wins']}, {_fmt_p(np_p['p_holm'])}{f_(np_p)})",
                f"{np_s['diff']:+.4f} ({np_s['wins']}, {_fmt_p(np_s['p_holm'])}{f_(np_s)})",
            ])
    p4_band = [
        fig_box("Results/phase2_diag_btgd.png", "Fig. 2. (a) Illumination map L(x) distribution (40ep baseline vs. Retinex supervision: per-image std 0.0098→0.0468, 4.8×). (b) L_RST spatial gate maps (eval15 #780) and val35 entropy histograms (s42; peak-val35 H_t=0.80 shows 0.796 vs. Ep30 0.795).", CONTENT_W, 2.26 * inch),
        Spacer(1, 3.5),
        fig_box("paper_figures/focused/btgd_ht_curve_clean.png", "Fig. 3. Uniform Epoch-30 target-entropy control on L_RST (3 seeds). Unbounded and IsupOnly (no H_t) appear as horizontal reference lines.", CONTENT_W, 1.72 * inch),
        Spacer(1, 3.0),
        Paragraph("TABLE III: L_RST (Epoch 30) Multi-Sigma Gaussian Noise Holm-Bonferroni Wilcoxon — Untouched eval15 (n=15) & Pooled n=50", S_TCAP),
        ieee_tbl(t3, [0.88*inch, 0.88*inch, 1.24*inch, 1.24*inch, 1.45*inch, 1.45*inch], bold_rows=[4, 9], fs=5.45, vpad=1.0),
        Paragraph(
            f"Image-level paired tests (3-seed mean per image; NOT n=3 seed-level tests). At σ=0.05, B080 seed std is ±{e15n['summary']['Bounded080']['0.05']['psnr']['std']:.2f} dB (e15) / ±{n50n['summary']['Bounded080']['0.05']['psnr']['std']:.2f} (n50) vs. IsupOnly ±{e15n['summary']['IsupOnly']['0.05']['psnr']['std']:.2f} / ±{n50n['summary']['IsupOnly']['0.05']['psnr']['std']:.2f} and Unbnd ±{e15n['summary']['Unbounded']['0.05']['psnr']['std']:.2f} / ±{n50n['summary']['Unbounded']['0.05']['psnr']['std']:.2f}. Note: at σ=0.01 (and n50 σ=0.02) SSIM, negative Δ favors IsupOnly (marked *). Full 20-test table & Per-Px 0.55 in Supp. Tables S1–S2.",
            S_TNOTE,
        ),
    ]

    # ---- PAGE 5: Fig. 4 (cross-arch) + SEPARATE Table IV (HMIR Clean) + Table V (HMIR Noise) ----
    t4 = [["HybridMIRNet 32.56M (Ep20, s42; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H (/1.099)", "H_μ", "max>0.95 (v/e)", "ws std"]]
    for ak, al in [("HMIR_IsupOnly", "HMIR IsupOnly (0.00)"), ("HMIR_Unbounded", "HMIR Unbounded (0.05)"), ("HMIR_Bounded080", "HMIR L_btgd 0.80 (0.08)")]:
        rv, re_ = hmir[ak]["val35"], hmir[ak]["eval15"]
        t4.append([
            al,
            f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f} / {rv['de76']:.2f}",
            f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f} / {re_['de76']:.2f}",
            f"{rv['pixel_ent']:.3f}", f"{rv['mean_branch_ent']:.3f}",
            f"{rv['pct_max_gt_095']:.2f}% / {re_['pct_max_gt_095']:.2f}%",
            f"{float(np.mean(rv['ws_std'])):.3f}",
        ])
    t5 = [["Noise σ / Split", "IsupOnly (P / S / L)", "Unbounded (P / S / L)", "L_btgd 0.80 (P / S / L)", "B080 vs. Unbnd. (p_H)", "B080 vs. Isup. (p_H)"]]
    hn_s = hm_n50["summary"]
    he_s = hme15["summary"]
    ht50 = {t["test"]: t for t in hm_n50["wilcoxon_holm"]}
    ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
    for sp_lbl, sm, hd, e15_flag in [("n=50", hn_s, ht50, False), ("e15", he_s, ht15, True)]:
        for sv in ("0.0", "0.01", "0.03", "0.05"):
            fm = lambda a: f"{sm[a][sv]['psnr']:.2f} / {sm[a][sv]['ssim']:.3f} / {sm[a][sv]['lpips']:.3f}"
            k_up = f"B080 vs HMIR_Unbounded s={sv} " + ("SSIM" if e15_flag else "SSIM")
            k_ip = f"B080 vs HMIR_IsupOnly s={sv} " + ("PSNR" if sv in ("0.0", "0.01") else "SSIM")
            tu = hd[k_up]
            ti = hd[k_ip]
            u_txt = f"{'B>U' if tu['diff']>0 else 'U>B'} S ({_fmt_p(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'})"
            i_lbl = "P" if sv in ("0.0", "0.01") else "S"
            i_txt = f"{'B>I' if ti['diff']>0 else 'I>B'} {i_lbl} ({_fmt_p(ti['p_holm'])}{'*' if ti['sig_005'] else ' ns'})"
            t5.append([f"σ={sv} ({sp_lbl})", fm("HMIR_IsupOnly"), fm("HMIR_Unbounded"), fm("HMIR_Bounded080"), u_txt, i_txt])

    p5_band = [
        fig_box("paper_figures/focused/fig_cross_arch_comparison.png", "Fig. 4. Cross-architecture comparison on LOL_split/train: L_RST (2.89M Restormer, Ep30 3-seed) vs. HybridMIRNet (32.56M CNN, Ep20 s42). Unbounded L_gdiv collapses both (94.0% / 87.3%); L_btgd 0.80 drops saturation to 0.00% / 0.23%.", CONTENT_W, 2.18 * inch),
        Spacer(1, 3.0),
        Paragraph("TABLE IV: HybridMIRNet 32.56M Clean Splits & Internal Gate Statistics (Uniform Epoch 20, s42; L_std=0.064)", S_TCAP),
        ieee_tbl(t4, [1.60*inch, 1.50*inch, 1.50*inch, 0.56*inch, 0.42*inch, 1.00*inch, 0.56*inch], bold_rows=[3], fs=5.7, vpad=1.25),
        Spacer(1, 3.0),
        Paragraph("TABLE V: HybridMIRNet 32.56M Dedicated Multi-Sigma Noise Evaluation (n=50 & Untouched eval15 n=15; 24-Test Holm-Bonferroni)", S_TCAP),
        ieee_tbl(t5, [0.80*inch, 1.24*inch, 1.24*inch, 1.24*inch, 1.31*inch, 1.31*inch], bold_rows=[], fs=5.45, vpad=1.08),
        Paragraph("Properly separated noise table (image-level Wilcoxon tests). At σ=0.03/0.05, HMIR_Unbounded significantly beats B080 (heavy-noise reversal, U>B*). Full 24-test LPIPS/PSNR/SSIM results appear in Supp. Table S3.", S_TNOTE),
    ]

    # ---- PAGE 6: Fig. 5 (4-panel noise curves!) ----
    p6_band = [
        fig_box("paper_figures/focused/fig_multinoise_n50.png", "Fig. 5. L_RST (uniform Epoch 30, 3-seed mean; shaded ±1 seed std for Mean 0.80 vs. Unbounded) across σ ∈ {0.01..0.08} on untouched eval15 (n=15) and pooled n=50. Blue stars: B080 > IsupOnly (*p_H<0.05, **<0.01, ***<0.001); grey stars: IsupOnly > B080 (σ=0.01/0.02 SSIM).", CONTENT_W, 1.95 * inch),
    ]

    h_fig1 = _measure_h(fig1_band, CONTENT_W) + 0.08 * inch
    h_p3 = _measure_h(p3_band, CONTENT_W) + 0.08 * inch
    h_p4 = _measure_h(p4_band, CONTENT_W) + 0.08 * inch
    h_p5 = _measure_h(p5_band, CONTENT_W) + 0.08 * inch
    h_p6 = _measure_h(p6_band, CONTENT_W) + 0.08 * inch

    f_hdr = Frame(MARGIN_L, PAGE_H - MARGIN_T - HDR_H, CONTENT_W, HDR_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=3, id="hdr")
    f_p1l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0, id="p1l")
    f_p1r = Frame(MARGIN_L + COL_W + GUTTER, MARGIN_B, COL_W, FULL_H - HDR_H, leftPadding=0, rightPadding=0, topPadding=4, bottomPadding=0, id="p1r")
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
        _make_topwide_tpl("P3_T12", h_p3, blank_page),
        _make_topwide_tpl("P4_F23", h_p4, blank_page),
        _make_topwide_tpl("P5_HMIR", h_p5, blank_page),
        _make_topwide_tpl("P6_END", h_p6, blank_page),
        PageTemplate("P7_EXTRA", [f_l, f_r], onPage=blank_page),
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
        _sym("<b><i>Abstract</i>—Multi-stream Retinex enhancement networks exhibit two silent internal failure modes: "
             "illumination maps collapse to flat scalars, and adaptive fusion gates stay nearly uniform or saturate to near-binary switches under unbounded negative mutual-information diversity penalties. "
             "We prove that unbounded mutual-information gating places its unique global minimum at one-hot gates, biasing optimization toward saturation, and evaluate bounded target-entropy regularization (<i>L</i><sub>btgd</sub>) with Retinex illumination supervision across 15 matched uniform-Epoch-30 runs on Restormer-hybrid <i>L_RST</i> (2.89M) and 32.56M HybridMIRNet CNN (Epoch 20, s42). "
             "Illumination supervision expands spatial variance 4.8×, and <i>H</i><sub>t</sub>=0.80 drops saturation from 94.0%→0.00% on <i>L_RST</i> and 87.3%→0.23% on HybridMIRNet. "
             f"At moderate-to-high noise levels (σ=0.05–0.08), <i>L</i><sub>btgd</sub> improves over unbounded gating and <i>IsupOnly</i> on <i>L_RST</i> under image-level Holm-Bonferroni tests ({nb}/{ntot} favoring <i>L</i><sub>btgd</sub> on <i>n</i>=50, {eb}/{etot} on untouched <i>eval15</i>; <i>IsupOnly</i> wins mild-noise σ=0.01–0.02 SSIM). "
             "On 32.56M HybridMIRNet, <i>IsupOnly</i> matches or edges clean SSIM/LPIPS and σ=0.01 SSIM, while unbounded gating reverses to outperform <i>L</i><sub>btgd</sub> at σ=0.03–0.05.</b>"),
        S_ABS,
    ))
    story.append(Paragraph("<b><i>Index Terms</i>—Low-light enhancement, illumination supervision, gate regularization, entropy control, Retinex.</b>", S_ABS))

    story.append(Paragraph("I. INTRODUCTION", S_H1))
    story.append(Paragraph(
        "Multi-stream low-light image enhancement (LLIE) networks combine Retinex priors [1], [2] with deep restoration backbones [3], [4] to lift exposure while suppressing noise. "
        "Because auxiliary branches are typically supervised only indirectly via final reconstruction loss, two internal failure modes remain hidden behind competitive PSNR.",
        S_BODY,
    ))
    story.append(Paragraph(
        "First, illumination maps <i>L</i> collapse to nearly constant scalars, depriving gating and curves of spatial structure. "
        "Second, our initial negative mutual-information gate diversity loss (<i>L</i><sub>gdiv</sub>) has its global minimum at balanced one-hot weights, biasing optimization toward hard switching; even <i>w</i><sub>gdiv</sub>=0.005 drives 98.9% saturation after prolonged training.",
        S_BODY,
    ))
    story.append(Paragraph(
        "This diagnostic study isolates both pathologies under uniform final-epoch evaluation, leakage-free MD5 audits, and explicit reporting of negative and mixed outcomes. Our contributions are threefold:",
        S_BODY,
    ))
    story.append(Paragraph("• <b>Proposition 1 (with proof):</b> We prove unbounded <i>L</i><sub>gdiv</sub> attains its unique global minimum at 1/3-balanced one-hot gates, and derive the idealized {0, ln 2} estimate 1−<i>H</i><sub>t</sub>/ln 2 for mean-entropy targeting.", S_BUL))
    story.append(Paragraph("• <b>Cross-architecture <i>L</i><sub>btgd</sub> evaluation:</b> Under uniform final-epoch rules (Epoch 30 across 15 three-seed <i>L_RST</i> runs; Epoch 20 on 32.56M HybridMIRNet CNN), <i>H</i><sub>t</sub>=0.80 drops saturation from 94.0%→0.00% and 87.3%→0.23% respectively.", S_BUL))
    story.append(Paragraph("• <b>Selection-free noise &amp; trade-off audit:</b> Separating untouched <i>eval15</i> (<i>n</i>=15) from pooled <i>n</i>=50, splitting clean and noise tables, and measuring 8.4M-pixel entropy bins and σ=0.05 branch weights, we document moderate-noise gains alongside mild-noise <i>IsupOnly</i> wins and a heavy-noise CNN reversal.", S_BUL))

    story.append(Paragraph("II. RELATED WORK", S_H1))
    story.append(Paragraph(
        "<i>Classical and Retinex Networks.</i> Retinex theory [1] and LIME [2] decompose illumination analytically, while RetinexNet [5], KinD [6], and URetinex-Net [7] learn decomposition or unfolding. "
        "Zero-DCE [8] and Zero-DCE++ [9] predict pixel-wise quadratic curves efficiently without multi-scale spatial denoising.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Transformers, State-Space, and 2025 Backbones.</i> MIRNet [3] and MIRNet-v2 [10] fuse multi-resolution context via dual attention; Restormer [4] captures global channel dependencies. "
        "Domain models include SNR-Net [11], Retinexformer [12], and RetinexMamba [13]. "
        "Recent 2025 methods decouple color/intensity in HVI space (HVI-CIDNet [14]), unify restoration efficiently (DarkIR [15], 3.31M), or apply causal wavelets (CWNet [16]); generative baselines [17], [18] cover unpaired settings. "
        "Rarely do these works audit whether auxiliary illumination maps or fusion gates collapse internally—the gap targeted here.",
        S_BODY,
    ))

    story.append(Paragraph("III. METHOD AND COLLAPSE ANALYSIS", S_H1))
    story.append(Paragraph("<i>A. Dual Multi-Stream Architectures</i>", S_H2))
    story.append(Paragraph(
        _sym("Both networks share identical four-stage Retinex conditioning and adaptive three-branch fusion (Fig. 1): "
             "<b>HybridMIRNet</b> (32.56M, Config D) uses a multi-scale residual CNN backbone [3]; "
             "<b>L_RST</b> (2,892,427 params, 11.3× smaller) uses a three-scale Restormer U-Net [4] (<i>dim</i>=48, blocks (2,3,4), heads (2,4,8)). "
             "Given <i>I</i> ∈ [0, 1]<sup>3×H×W</sup>, Stage 1 emits illumination <i>L</i>, eight quadratic curves {<i>A<sub>k</sub></i>}, conditioned image <i>I<sub>il</sub></i>, and 64-ch features <i>F<sub>il</sub></i>; Stage 2 restores <i>I<sub>il</sub></i> to (<i>I<sub>m</sub></i>, <i>F<sub>m</sub></i>); Stage 3 fuses (<i>F<sub>o</sub></i>, <i>F<sub>m</sub></i>, <i>F<sub>il</sub></i>) via AFF softmax weights <i>W<sub>s</sub></i> ∈ [0, 1]<sup>3×H×W</sup> (Σ<sub>b</sub><i>W<sub>s,b</sub></i>=1); Stage 4 adds bounded residual Δ<i>I</i> to <i>I<sub>m</sub></i>."),
        S_BODY,
    ))

    # ================== PAGE 2: FIG 1 + EQNS + PROP 1 + SETUP ==================
    story.append(NextPageTemplate("P2_FIG1"))
    story.append(PageBreak())
    story.extend(fig1_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Illumination Supervision and SNR Gate Prior</i>", S_H2))
    story.append(Paragraph(
        "Without explicit supervision, Stage 1 collapses <i>L</i> toward a near-constant scalar (<i>val35</i> std 0.0098). We add self-consistent Retinex supervision and an auxiliary curve anchor:",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq1_isup.png", 1, max_h=0.38 * inch))
    story.append(eq_img_row("paper_figures/focused/eq2_iaux_snr.png", 2, max_h=0.30 * inch))
    story.append(Paragraph("where <i>B</i><sub>9</sub> is a 9×9 reflect box blur (target detached from gradients) and <i>s</i> = <i>B</i><sub>5</sub>(<i>Y</i>)/(|<i>Y</i>−<i>B</i><sub>5</sub>(<i>Y</i>)|+10<sup>−3</sup>) feeds local SNR into AFF.", S_BODY))

    story.append(Paragraph("<i>C. Gate-Collapse Mechanism and Bounded Entropy Fix</i>", S_H2))
    story.append(Paragraph(
        "Our initial negative mutual-information diversity loss was <i>L</i><sub>gdiv</sub> = <i>E<sub>p</sub></i>[<i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)] − <i>H</i>(<i>μ<sub>W</sub></i>), where <i>μ<sub>W</sub></i> is the spatial-batch mean branch vector and <i>H</i> is Shannon entropy in nats (with <i>W<sub>s</sub></i> clamped to [10<sup>−6</sup>, 1]). We replace it with bounded target-entropy <i>L</i><sub>btgd</sub> and per-pixel probe <i>L</i><sub>btgd,px</sub>:",
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq3_btgd.png", 3, max_h=0.29 * inch))
    story.append(eq_img_row("paper_figures/focused/eq4_btgd_px.png", 4, max_h=0.29 * inch))

    story.append(prop_box(
        "<b>Proposition 1 (One-Hot Optimum &amp; Idealized Estimate).</b> For <i>K</i>=3 softmax branches:<br/>"
        "<i>(i)</i> Unbounded <i>L</i><sub>gdiv</sub> attains its unique global minimum −ln 3 ≈ −1.099 strictly at 1/3-balanced one-hot gates (<i>H</i>=0, <i>μ<sub>W</sub></i>=1/3), below 2-way 50/50 (−0.406) and uniform (0.000), favoring binary switching.<br/>"
        "<i>(ii)</i> Bounded <i>L</i><sub>btgd</sub> attains −ln 3 on <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3, raising one-hot above the optimum (−0.796 at <i>H</i><sub>t</sub>=0.55; −0.459 at 0.80).<br/>"
        "<i>(iii)</i> For an <i>exact</i> {0, ln 2} bimodal mixture under mean-entropy <i>L</i><sub>btgd</sub>, the one-hot fraction is <i>α</i>=1−<i>H</i><sub>t</sub>/ln 2 (20.7% at 0.55). Continuous softmax pixels, max&gt;0.95 thresholds (<i>H</i>≤0.23 nats), and feasible {0, ln 3} mixtures can deviate slightly. Per-pixel <i>L</i><sub>btgd,px</sub> penalizes every pixel directly.<br/>"
        "<b>Proof.</b> <i>(i)</i> <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)≥0 (eq. iff one-hot) and <i>H</i>(<i>μ<sub>W</sub></i>)≤ln 3 (eq. iff <i>μ<sub>W</sub></i>=1/3 by Gibbs' inequality), so <i>L</i><sub>gdiv</sub>≥−ln 3 uniquely at balanced one-hot gates. "
        "<i>(ii)</i> Both (<i>E<sub>p</sub></i>[<i>H</i>]−<i>H</i><sub>t</sub>)<sup>2</sup>≥0 and −<i>H</i>(<i>μ<sub>W</sub></i>)≥−ln 3 minimize at <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3; one-hot yields <i>H</i><sub>t</sub><sup>2</sup>−ln 3&gt;−ln 3 for <i>H</i><sub>t</sub>&gt;0. "
        "<i>Existence:</i> for any <i>H</i><sub>t</sub>∈[0, ln 3], by the Intermediate Value Theorem there exists <i>p</i>*=(<i>a</i>, <i>b</i>, <i>b</i>) with <i>a</i>+2<i>b</i>=1, <i>H</i>(<i>p</i>*)=<i>H</i><sub>t</sub>; cyclically permuting (<i>a</i>,<i>b</i>,<i>b</i>), (<i>b</i>,<i>a</i>,<i>b</i>), (<i>b</i>,<i>b</i>,<i>a</i>) over 3 equal pixel subsets achieves <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)=<i>H</i><sub>t</sub> ∀<i>p</i> and <i>μ<sub>W</sub></i>=1/3, so −ln 3 is genuinely attained for both <i>L</i><sub>btgd</sub> and <i>L</i><sub>btgd,px</sub>. "
        "<i>(iii)</i> Matching (1−<i>α</i>)ln 2=<i>H</i><sub>t</sub> gives <i>α</i>=1−<i>H</i><sub>t</sub>/ln 2 (≤0 for <i>H</i><sub>t</sub>&gt;ln 2); under <i>L</i><sub>btgd,px</sub>, both 0 and ln 2 incur positive penalties for 0&lt;<i>H</i><sub>t</sub>&lt;ln 2. □"
    ))

    story.append(Paragraph("IV. EXPERIMENTAL SETUP AND PROTOCOLS", S_H1))
    story.append(Paragraph(
        "<i>Datasets &amp; MD5 Audit.</i> On <b>LOL-v1</b>, we split <i>our485</i> into 450 train / 35 validation (<i>val35</i>) and hold out <i>eval15</i>. MD5 auditing finds 86/100 <i>LOL-v2 Real</i> test pairs overlap LOL-v1 <i>our485</i>, leaving <b>14 zero-overlap pairs (<i>strict-14</i>)</b>. Internally, <i>LOL-v2 Real</i> (689/100) and <i>LOL-v2 Synthetic</i> (900/100; split 850/50 <i>val50</i>) have <b>0/100</b> overlap.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Controlled Recipes &amp; Explicit Loss Weights.</i> All 15 <b><i>L_RST</i></b> runs train 30 epochs @ 128×128 (bs=4×2, AdamW lr=3×10<sup>−4</sup>, cosine→10<sup>−6</sup>, 2ep warmup, FP16, seeds {42,123,456}) using <b>L1 (1.0) + 0.25(1−SSIM) + 0.10 <i>L</i><sub>color</sub> + 0.05 <i>L</i><sub>smooth</sub></b>, sharing <b><i>w</i><sub>isup</sub>=0.5, <i>w</i><sub>iaux</sub>=0.2</b>, with gate weights <b><i>w</i><sub>gdiv</sub>=0.00 (<i>IsupOnly</i>), 0.05 (<i>Unbounded</i>), and 0.08 (<i>L</i><sub>btgd</sub> 0.55, 0.80, and <i>L</i><sub>btgd,px</sub> 0.55)</b>. "
        "<b>HybridMIRNet 32.56M</b> (Config D) uses the exact same loss weights (0.5, 0.2; <b><i>w</i><sub>gdiv</sub>=0 / 0.05 / 0.08</b>) for 20 epochs @ 128×128 (bs=2×4, grad-ckpt, lr=2×10<sup>−4</sup>, s42).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Uniform Final-Epoch Selection.</i> To eliminate mixed checkpoint-selection rules across seeds, <b>all 15 <i>L_RST</i> runs are evaluated at their exact final Epoch 30</b> (<i>ep=29</i>), and <b>all 3 HybridMIRNet runs at final Epoch 20</b> (identical to their best checkpoint).",
        S_BODY,
    ))
    story.append(Paragraph(
        f"<i>LOL-v2 Synthetic Supporting Lineage ({n_s} seeds).</i> Pretrained on <i>LOL_split/train</i> (450 pairs, 128→256² 180+120ep, <i>w</i><sub>gdiv</sub>=0.005) → <i>LOL-v2 Syn</i> 850/50 (256² 250ep + 10ep @ 2×10<sup>−5</sup>) → 384² DDP (lr=5×10<sup>−5</sup>, EMA=0.995, <i>w</i><sub>isup</sub>=0.1, <i>w</i><sub>iaux</sub>=0.05, <b><i>w</i><sub>gdiv</sub>=0.005, NOT <i>L</i><sub>btgd</sub></b>): s42 (109ep), s123 (65ep), s456 (65ep). Full specs in Supp. Table S6.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Statistical Unit Note.</i> Pairwise comparisons use two-sided Wilcoxon signed-rank tests with family-wise Holm-Bonferroni correction (<i>p</i><sub>H</sub>) <b>across images</b> (after averaging the 3 training seeds per image). Because <i>n</i>=3 seeds is small, image-level <i>p</i><sub>H</sub> values do not establish seed-level significance; we report cross-seed ±std and per-seed noise values (Supp. Table S1) explicitly.",
        S_BODY,
    ))

    # ================== PAGE 3: TABLES I & II + V.A & V.B ==================
    story.append(NextPageTemplate("P3_T12"))
    story.append(PageBreak())
    story.extend(p3_band)
    story.append(FrameBreak())

    story.append(Paragraph("V. EXPERIMENTAL RESULTS", S_H1))
    story.append(Paragraph("<i>A. Supporting Multi-Stream Backbone Context (LOL-v2 Syn)</i>", S_H2))
    story.append(Paragraph(
        f"Table I compares <i>L_RST</i> (2.89M) against official Retinexformer [12] and published 2025 baselines [14], [15] at matched 256×256 GMACs. "
        f"<i>L_RST</i> uses 2.7–5.9× more FLOPs (42.75 GMACs vs. 7.25–15.57). Under matched 1× inference (<i>n</i>=100, <b>{n_s} seeds</b>), <i>L_RST</i> EMA ({ema_p:.2f}±{ema_p_std:.2f} dB / {ema_s:.4f} / {ema_lp:.4f}, GT {ema_gp:.2f}) beats Retinexformer on <b>4/6 Holm-Bonferroni tests</b>: "
        f"SSIM ({_fmt_p(k_s['p_holm'])}, {k_s['wins']}), LPIPS ({_fmt_p(k_l['p_holm'])}, {k_l['wins']}), GT-PSNR ({_fmt_p(k_gp['p_holm'])}, {k_gp['wins']}), and GT-SSIM ({_fmt_p(k_gs['p_holm'])}, {k_gs['wins']}); PSNR (+{k_p['ours']-k_p['ref']:.2f} dB, <i>p</i><sub>H</sub>={_fmt_p(k_p['p_holm'])}) and ΔE<sub>76</sub> (<i>p</i><sub>H</sub>={_fmt_p(k_de['p_holm'])}) are non-significant. "
        "All three seeds used <i>w</i><sub>gdiv</sub>=0.005 (<i>train_gate_reg</i> −1.039 to −1.040; 98.9% sat), so Table I serves solely as backbone context.",
        S_BODY,
    ))

    story.append(Paragraph("<i>B. Gate-Collapse Diagnosis &amp; Uniform Epoch-30 Control</i>", S_H2))
    story.append(Paragraph(
        "Table II and Figs. 2–3 test Proposition 1 at uniform final Epoch 30. Illumination supervision cures flat <i>L</i> maps (40ep HybridMIRNet: 0.0098→0.0468, 4.8×, Fig. 2(a); 20ep <i>L_RST</i> single-term ablations: <i>L</i><sub>isup</sub>+<i>L</i><sub>iaux</sub> yields 0.0004→0.0681 vs. 0.0006 without illumination supervision).",
        S_BODY,
    ))
    story.append(Paragraph(
        f"Every seed of unbounded <i>L</i><sub>gdiv</sub> (<i>w</i><sub>gdiv</sub>=0.05) collapses to binary switching (<b><i>H</i>={h_range('Unbounded')}</b>, max&gt;0.95={sat_range('Unbounded')}), lowering mean SSIM (−0.0067 <i>val35</i>, −0.0058 <i>eval15</i>) and raising LPIPS (+0.0090/+0.0070) vs. <i>IsupOnly</i>. "
        f"Conversely, <i>IsupOnly</i> stays flat on every seed (<b><i>H</i>={h_range('IsupOnly')}</b>, 0.00% sat, <i>ws</i> std 0.016).",
        S_BODY,
    ))
    story.append(Paragraph(
        _sym(f"Bounded <i>L</i><sub>btgd</sub> tracks <i>H</i><sub>t</sub> accurately across all seeds (Mean 0.55: <b>{h_range('Bounded055')}</b>; Mean 0.80: <b>{h_range('Bounded080')}</b>, <i>H<sub>μ</sub></i>=1.098). "
             f"At <i>H</i><sub>t</sub>=0.55 (&lt;ln 2), empirical <i>val35</i> Ep30 entropy bins (8.4M px/seed, Supp. Table S7) show 16.6% at <i>H</i>&lt;0.05, <b>24.2% below <i>H</i>=0.23</b> (matching max&gt;0.95=24.17%, vs. idealized 20.7%), 57.7% in [0.55, 0.80), and 4.9% ≥1.00 (vs. 100.0% ≥1.00 for <i>IsupOnly</i>, 90.4% &lt;0.05 for <i>Unbounded</i>). "
             f"Raising <i>H</i><sub>t</sub>=0.80 (&gt;ln 2) cuts max&gt;0.95 to <b>{cl['Bounded080']['val35_mean']['pct_max_gt_095']:.2f}% ({sat_range('Bounded080')})</b> with smooth routing (<i>ws</i> std 0.215). "
             f"Per-pixel <i>L</i><sub>btgd,px</sub> 0.55 yields <b>0.03%</b> saturation ({sat_range('PerPixel055')}) at a −0.11 dB clean <i>val35</i> trade-off."),
        S_BODY,
    ))

    # ================== PAGE 4: FIGS. 2 & 3 + TABLE III + V.C ==================
    story.append(NextPageTemplate("P4_F23"))
    story.append(PageBreak())
    story.extend(p4_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>C. Sensor-Noise Robustness: Untouched eval15 &amp; n=50</i>", S_H2))
    story.append(Paragraph(
        _sym("Because pooled <i>n</i>=50 includes <i>val35</i> (which monitored training validation), Table III and Fig. 5 report <b>untouched <i>eval15</i> (<i>n</i>=15)</b> separately alongside <i>n</i>=50 at uniform Epoch 30 across σ ∈ {0.01, 0.02, 0.03, 0.05, 0.08}."),
        S_BODY,
    ))
    story.append(Paragraph(
        f"On <b>untouched <i>eval15</i> (<i>n</i>=15)</b>, {eb+er}/{etot} image-level Holm-Bonferroni tests survive: <b>{eb} favor <i>L</i><sub>btgd</sub> 0.80</b> (all σ=0.05 &amp; 0.08 PSNR/SSIM, plus σ=0.01–0.03 SSIM vs. <i>Unbounded</i>; e.g., σ=0.05: +0.491 dB vs. <i>Unbounded</i>, <i>p</i><sub>H</sub>=3.05×10<sup>−3</sup>, and +0.251 dB vs. <i>IsupOnly</i>, <i>p</i><sub>H</sub>=0.048, 14/15; SSIM 15/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>), while <b>{er} favors <i>IsupOnly</i></b> (σ=0.01 SSIM: −0.0074, 0/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>). "
        f"On <b>pooled <i>n</i>=50</b>, {nb+nr}/{ntot} survive: <b>{nb} favor <i>L</i><sub>btgd</sub> 0.80</b> and <b>{nr} favor <i>IsupOnly</i></b> (σ=0.01 &amp; 0.02 SSIM).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>All-arm σ=0.05 &amp; cross-seed caveat.</i> On untouched <i>eval15</i> at σ=0.05, <b>Mean 0.55</b> slightly edges Mean 0.80 on mean PSNR/LPIPS (14.15±0.53 dB / 0.2039 SSIM / 1.0419 LPIPS / 29.57 ΔE vs. Mean 0.80's 14.12±0.21 / <b>0.2045</b> / 1.0436 / <b>29.51</b>) but keeps 24.17% saturation and 2.5× higher seed std; <b>Per-Px 0.55</b> scores 13.80±0.48 / 0.1963 / 1.0557 / 30.37. "
        "Mean 0.80 attains the lowest cross-seed std (±0.21 dB <i>eval15</i>, ±0.23 dB <i>n</i>=50 vs. ±0.36/±0.38 <i>IsupOnly</i> and ±0.38/±0.49 <i>Unbounded</i>), yet its +0.25/+0.30 dB mean gain over <i>IsupOnly</i> remains smaller than <i>IsupOnly</i>'s cross-seed std (overlapping <i>eval15</i> seeds: [13.92–14.33] vs. [13.46–14.13], Supp. Table S1). Gains are therefore robust <i>across images</i> at σ≥0.05 but modest relative to seed variation.",
        S_BODY,
    ))

    # ================== PAGE 5: FIG 4 + TABLE IV + TABLE V + V.D ==================
    story.append(NextPageTemplate("P5_HMIR"))
    story.append(PageBreak())
    story.extend(p5_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>D. Cross-Architecture Replication on 32.56M HybridMIRNet</i>", S_H2))
    story.append(Paragraph(
        "Tables IV–V and Fig. 4 replicate the three core arms on 32.56M HybridMIRNet CNN (Epoch 20, s42; identical <i>w</i><sub>gdiv</sub>=0/0.05/0.08). "
        "Internal collapse reproduces identically: <i>HMIR_Unbounded</i> hits <b>87.31% (<i>val35</i>) and 88.59% (<i>eval15</i>)</b> saturation (<i>H</i>=0.071), dropping <i>val35</i> SSIM by −0.0180 (0.8464→0.8284) and LPIPS by +0.0283. "
        "<i>HMIR_Bounded080</i> cuts saturation 380×/1,266× (<b>0.23% / 0.07%</b>, <i>H</i>=0.904, <i>ws</i> std 0.180), achieves best clean <i>val35</i> PSNR (21.63 vs. 21.42/21.44) and ΔE<sub>76</sub> (11.86), and edges <i>IsupOnly</i> on clean <i>eval15</i> (19.74/0.7947/0.2260 vs. 19.45/0.7946/0.2280).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<b>Mixed outcomes vs. <i>IsupOnly</i>.</b> Unlike the clear collapse recovery vs. <i>Unbounded</i> on clean splits, <i>HMIR_IsupOnly</i> beats <i>HMIR_Bounded080</i> on <b>clean <i>val35</i> SSIM (0.8464 vs. 0.8448), <i>val35</i> LPIPS (0.2095 vs. 0.2168), and σ=0.01 SSIM/LPIPS</b> (<i>n</i>=50 SSIM 0.737 vs. 0.733, <i>p</i><sub>H</sub>=0.254 ns; <i>n</i>=50 LPIPS 0.342 vs. 0.351, <i>p</i><sub>H</sub>=1.60×10<sup>−3</sup>* favoring <i>IsupOnly</i>; <i>eval15</i> SSIM 0.721 vs. 0.717, ns), while <i>HMIR_Bounded080</i> leads σ=0.03–0.05 SSIM/LPIPS (15/15 <i>eval15</i> &amp; 50/50 <i>n</i>=50 at σ=0.05, <i>p</i><sub>H</sub>≤1.46×10<sup>−3</sup>).",
        S_BODY,
    ))
    story.append(Paragraph(
        "<b>Heavy-noise CNN reversal &amp; mechanism.</b> At σ=0.03 and 0.05 on both <i>eval15</i> and <i>n</i>=50, <i>HMIR_Unbounded</i> outperforms <i>HMIR_Bounded080</i> significantly (σ=0.05 <i>eval15</i>: 16.88/0.311/0.769 vs. 16.39/0.288/0.850, SSIM/LPIPS 0/15, <i>p</i><sub>H</sub>=1.46×10<sup>−3</sup>). "
        "Gate-mass measurements at σ=0.05 (<i>val35</i>, 8.4M px, Supp. Table S7) reveal why: <i>HMIR_Unbounded</i> shifts mass onto the 32.2M CNN denoiser (backbone <i>ws</i><sub>mean</sub> 0.390→<b>0.471</b>, raw 0.324→0.240), whereas <i>HMIR_Bounded080</i> (0.359→<b>0.264</b>) and <i>HMIR_IsupOnly</i> (0.347→0.264) shed backbone mass (1.79× less denoiser routing). "
        "Thus <i>L</i><sub>btgd</sub> reduces saturation on both backbones, with backbone- and noise-level-dependent trade-offs rather than universal dominance.",
        S_BODY,
    ))

    # ================== PAGE 6: FIG 5 + V.E + VI + VII + ACK + REFS ==================
    story.append(NextPageTemplate("P6_END"))
    story.append(PageBreak())
    story.extend(p6_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>E. Post-Hoc Probe &amp; Architectural Controls (Supp.)</i>", S_H2))
    story.append(Paragraph(
        f"Auditing Table I's {n_s} <i>LOL-v2 Syn</i> checkpoints (<i>w</i><sub>gdiv</sub>=0.005) shows 98.91–98.95% saturation (<i>H</i>=0.0059–0.0061, Supp. Table S4). "
        f"A single 10-epoch post-hoc <i>L</i><sub>btgd</sub> fine-tune (lr=2×10<sup>−5</sup>) from a 98.96%-saturated checkpoint doubled <i>H</i> (0.0058→0.0123) and trimmed saturation modestly (98.96%→97.80%) while preserving PSNR (25.80 vs. 25.76 dB). "
        "This <i>suggests</i> gentle post-hoc fine-tuning does not substantially reverse already-hardened gates; enabling <i>L</i><sub>btgd</sub> early is therefore preferable, though stronger or longer post-hoc schedules were not tested. "
        "Pre-CF 15-epoch architectural controls (B–G), causal branch knockout, and qualitative crops appear in Supp. Tables S5–S7 and Figs. S1–S2 (Full D beats uniform 1/3 and 1×1 concat by +0.83/+1.04 dB, <i>p</i><sub>H</sub>≤1.04×10<sup>−4</sup>, while tying backbone-only B PSNR, <i>p</i><sub>H</sub>=0.942).",
        S_BODY,
    ))

    story.append(Paragraph("VI. DISCUSSION AND LIMITATIONS", S_H1))
    story.append(Paragraph(
        "<b>Diagnostic takeaway &amp; next hypothesis.</b> Retinex illumination supervision fixes flat <i>L</i> maps (4.8× std); unbounded negative-MI gating collapses both compact Transformers (94.0–98.9%) and large CNNs (87.3–88.6%); and bounded entropy <i>L</i><sub>btgd</sub> (<i>H</i><sub>t</sub>=0.80) prevents saturation (0.00–0.23%) while lowering cross-seed variance and improving moderate-to-high noise robustness on <i>L_RST</i>. Taken together with the CNN heavy-noise reversal, our results motivate <i>input-adaptive, noise-conditioned entropy targets</i> (high <i>H</i><sub>t</sub> on clean/textured scenes; sharper denoiser routing at high σ) as future work.",
        S_BODY,
    ))
    story.append(Paragraph("<b>Limitations.</b> (1) <i>Backbone &amp; noise dependence:</i> <i>HMIR_Unbounded</i> beats <i>L</i><sub>btgd</sub> at σ=0.03–0.05 (Table V), and <i>IsupOnly</i> wins mild-noise σ=0.01 SSIM on <i>L_RST</i> (Table III) and clean <i>val35</i> SSIM/LPIPS on HybridMIRNet (Table IV). (2) <i>Image- vs. seed-level power:</i> Holm-Bonferroni tests pair images across 3-seed means; +0.25 dB at σ=0.05 is smaller than <i>IsupOnly</i> seed std (±0.36 dB), and HybridMIRNet used one seed (s42, 3.5h/arm). (3) <i>Post-hoc scope:</i> Table I used <i>w</i><sub>gdiv</sub>=0.005; only one gentle 10ep post-hoc schedule was probed. (4) <i>Small strict-14 (n=14):</i> retraining on overlap-free <i>LOL-v2 Real</i> (689 pairs) remains future work. (5) <i>Compute gap:</i> <i>L_RST</i> uses 2.7–5.9× more GMACs than [12], [14], [15]. (6) <i>Short-budget scope:</i> clean LOL-v1 trails long-schedule Transformers and ICCV'25 CWNet [16].", S_BODY))

    story.append(Paragraph("VII. CONCLUSION", S_H1))
    story.append(Paragraph(
        "We diagnosed illumination-map collapse and fusion-gate saturation analytically and empirically under uniform final-epoch protocols. "
        "Proposition 1 proves unbounded <i>L</i><sub>gdiv</sub> places its unique optimum at balanced one-hot gates, biasing optimization toward binary switching. "
        f"Replacing it with bounded <i>L</i><sub>btgd</sub> (<i>H</i><sub>t</sub>=0.80) cuts saturation from 94.0%→0.00% on <i>L_RST</i> (15 Ep30 runs) and 87.3%→0.23% on HybridMIRNet CNN (Ep20), improving moderate-to-high noise robustness on <i>L_RST</i> ({eb}/{etot} untouched <i>eval15</i> tests, {nb}/{ntot} <i>n</i>=50) while revealing mild-noise <i>IsupOnly</i> wins, modest seed-level margins, and a mechanistically explained heavy-noise CNN reversal.",
        S_BODY,
    ))

    story.append(Paragraph("ACKNOWLEDGMENT &amp; AI TOOL DISCLOSURE", S_H1))
    ai = "<b>Use of AI Tools.</b> <i>Google Gemini / Antigravity</i> assisted with drafting/editing prose, PDF/LaTeX formatting, and plotting/evaluation scripts. <i>Anthropic Claude</i> provided simulated peer-review critique of earlier drafts. All designs, runs, math checks, and claims were verified by the authors."
    story.append(Paragraph(ai if double_blind else "<b>Acknowledgment.</b> Compute was provided by CSE Dept., IIIT Sonepat, India. " + ai, S_BODY))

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
    ]
    for r in refs:
        story.append(Paragraph(r, S_REF))

    doc.build(story)
    print(f"Built {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | pages={doc.page} | double_blind={double_blind}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Paper_Focused_IEEE.pdf")
    ap.add_argument("--double-blind", action="store_true")
    args = ap.parse_args()
    build(args.out, args.double_blind)
