"""Build Paper_FINAL_IEEE.pdf (v4 — Addresses All 39 Review Items, Exact 8 Pages).

Unified naming across ALL figures, tables, and prose:
  Models: L_RST (2.89M)  |  HybridMIRNet (32.56M)
  Arms:   No gate loss (w=0.00), Unbounded (w=0.05), Target-Ent. 0.55 (w=0.08),
          Target-Ent. 0.80 (w=0.08), Per-Px 0.55 (w=0.08)

Fixes all factual, statistical, experimental-interpretation, reproducibility,
citation, naming, and figure issues raised in the 39-item review.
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
MARGIN_T = 0.55 * inch
MARGIN_B = 0.55 * inch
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
S_ABS = ParagraphStyle("Ab", fontName="Times-Roman", fontSize=8.35, leading=10.35, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.8)
S_H1 = ParagraphStyle("H1", fontName="Times-Bold", fontSize=9.25, leading=11.1, alignment=TA_CENTER, textColor=NAVY, spaceBefore=5.2, spaceAfter=2.2, keepWithNext=True)
S_H2 = ParagraphStyle("H2", fontName="Times-BoldItalic", fontSize=8.55, leading=10.3, alignment=TA_LEFT, textColor=INK, spaceBefore=3.6, spaceAfter=1.4, keepWithNext=True)
S_BODY = ParagraphStyle("B", fontName="Times-Roman", fontSize=8.2, leading=10.25, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.3)
S_BUL = ParagraphStyle("Bu", fontName="Times-Roman", fontSize=8.0, leading=9.9, alignment=TA_JUSTIFY, textColor=INK, leftIndent=10, firstLineIndent=-6.5, spaceAfter=1.6)
S_BOX = ParagraphStyle("Pr", fontName="Times-Roman", fontSize=7.25, leading=9.1, alignment=TA_JUSTIFY, textColor=INK, leftIndent=2, rightIndent=2)
S_TCAP = ParagraphStyle("TC", fontName="Times-Bold", fontSize=7.25, leading=8.75, alignment=TA_CENTER, textColor=NAVY, spaceBefore=1.9, spaceAfter=1.2, keepWithNext=True)
S_TNOTE = ParagraphStyle("TN", fontName="Times-Italic", fontSize=6.25, leading=7.65, alignment=TA_LEFT, textColor=MUTED, spaceBefore=1.2, spaceAfter=1.8)
S_FCAP = ParagraphStyle("FC", fontName="Times-Roman", fontSize=7.1, leading=8.6, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=1.5, spaceAfter=1.4)
S_REF = ParagraphStyle("R", fontName="Times-Roman", fontSize=6.15, leading=7.3, alignment=TA_JUSTIFY, textColor=INK, leftIndent=12, firstLineIndent=-12, spaceAfter=0.55)


def _sym(t: str) -> str:
    for ch in ("∈", "□", "⇒", "≥", "≤", "∀", "∇"):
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
    key = hashlib.md5(f"v4:{rel_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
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


def ieee_tbl(data, col_widths, bold_rows=None, fs=5.75, vpad=1.20, align_cols=None):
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
        ("LEFTPADDING", (0, 0), (-1, -1), 2.1),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.1),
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


def remark_box(text: str):
    t = Table([[Paragraph(_sym(text), S_BOX)]], colWidths=[COL_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ZEBRA),
        ("BOX", (0, 0), (-1, -1), 0.6, NAVY),
        ("LINEBEFORE", (0, 0), (0, -1), 2.1, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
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
    gb = load_j("Results/gate_bimodal_entropy_bins.json")
    cf = load_j("Results/cf_ablation_and_saturation.json")["cf_single_term_ablation_lrst_20ep"]
    cpg = load_j("Results/causal_gate_and_pg_noise.json")
    v4 = load_j("Results/v4_skip_intv_and_dhash.json")
    dh = load_j("Results/dhash_near_dup_audit.json")
    ss = load_j("Results/phase4_samesplit_sota.json")
    rf_off = load_j("Results/phase4_official_retinexformer.json")["Retinexformer_LOLv1_Official"]["eval15"]["standard"]

    cl = ep["lrst_ep30_clean"]
    e15n = ep["lrst_ep30_eval15_noise"]
    hme15 = ep["hmir_eval15_noise"]

    hr = lambda a: f"{min(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}–{max(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}"
    sr = lambda a: f"{min(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}–{max(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}%"

    # Exact eval15 counts (NO pooled n=50!)
    eb = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
    er = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)

    # ---- PAGE 2: Fig. 1 ----
    p2_band = [
        fig_box("paper_figures/focused/fig01_arch_simple.png",
                "Fig. 1. Shared four-stage multi-stream architecture for HybridMIRNet (32.56M total; 32.21M Stage-2 MIRNet CNN) and L_RST (2.89M total; 2.69M Stage-2 Restormer U-Net). Notice Stage 4 adds residual ΔI directly onto backbone output I_m, which bypasses Stage-3 gating.",
                CONTENT_W, 1.98 * inch),
    ]

    # ---- PAGE 3: Table I (LOL-v1 head-to-head, SNR-Net 39.12M FIXED!) + Fig. 2 (cross-arch unified) ----
    rf40 = ss["retinexformer_SameSplit_40ep"]
    sn40 = ss["snrnet_SameSplit_40ep"]
    rh_isup = cl["IsupOnly"]
    rh_b80 = cl["Bounded080"]
    hm_b80 = hmir["HMIR_Bounded080"]
    t1 = [
        ["Method (Source / Schedule)", "Params", "GMACs@256²", "val35 (P / S / L)", "LOL-v1 eval15 (P / S / L)", "Protocol / Split"],
        ["SNR-Net [19] (40ep, 1 seed, nframes=5)", "39.12M*", "26.35", f"{sn40['val35']['standard']['psnr']:.2f} / {sn40['val35']['standard']['ssim']:.4f} / {sn40['val35']['standard']['lpips']:.4f}", f"{sn40['eval15']['standard']['psnr']:.2f} / {sn40['eval15']['standard']['ssim']:.4f} / {sn40['eval15']['standard']['lpips']:.4f}", "Same 450/35/15 split"],
        ["Retinexformer [20] (40ep, 1 seed)", "1.61M", "15.57", f"{rf40['val35']['standard']['psnr']:.2f} / {rf40['val35']['standard']['ssim']:.4f} / {rf40['val35']['standard']['lpips']:.4f}", f"{rf40['eval15']['standard']['psnr']:.2f} / {rf40['eval15']['standard']['ssim']:.4f} / {rf40['eval15']['standard']['lpips']:.4f}", "Same 450/35/15 split"],
        ["HybridMIRNet Target-Ent. 0.80 (20ep, s42)", "32.56M", "—†", f"{hm_b80['val35']['psnr']:.2f} / {hm_b80['val35']['ssim']:.4f} / {hm_b80['val35']['lpips']:.4f}", f"{hm_b80['eval15']['psnr']:.2f} / {hm_b80['eval15']['ssim']:.4f} / {hm_b80['eval15']['lpips']:.4f}", "Same 450/35/15 split"],
        ["L_RST No gate loss (30ep, 3 seeds)", "2.89M", "42.75", f"{rh_isup['val35_mean']['psnr']:.2f} / {rh_isup['val35_mean']['ssim']:.4f} / {rh_isup['val35_mean']['lpips']:.4f}", f"{rh_isup['eval15_mean']['psnr']:.2f} / {rh_isup['eval15_mean']['ssim']:.4f} / {rh_isup['eval15_mean']['lpips']:.4f}", "Same 450/35/15 split"],
        ["L_RST Target-Ent. 0.80 (30ep, 3 seeds)", "2.89M", "42.75", f"{rh_b80['val35_mean']['psnr']:.2f} / {rh_b80['val35_mean']['ssim']:.4f} / {rh_b80['val35_mean']['lpips']:.4f}", f"{rh_b80['eval15_mean']['psnr']:.2f} / {rh_b80['eval15_mean']['ssim']:.4f} / {rh_b80['eval15_mean']['lpips']:.4f}", "Same 450/35/15 split"],
        ["CWNet [24] (ICCV'25, pub.)", "—", "—", "—", "23.60 / 0.850 / —", "Full-485 published‡"],
        ["Retinexformer [20] (official ckpt)", "1.61M", "15.57", "—", f"{rf_off['psnr']:.2f} / {rf_off['ssim']:.4f} / {rf_off['lpips']:.4f}", "Full-485 long sched."],
    ]
    p3_band = [
        Paragraph("TABLE I: Direct LOL-v1 Comparison — Short-Budget Controlled Split (450/35/15) vs. Full-485 Published Baselines", S_TCAP),
        ieee_tbl(t1, [1.86*inch, 0.50*inch, 0.65*inch, 1.30*inch, 1.46*inch, 1.37*inch], bold_rows=[5, 7], fs=5.7, vpad=1.35),
        Paragraph("*Exact instantiated parameter count of the local 40ep SNR-Net run (default nframes=5; paper reports a 4.01M variant). †HybridMIRNet uses 508.3 GMACs @600×400 (L_RST: 156.6). ‡CWNet reports 23.60/0.850 on LOL-v1 (rounded from 0.8496) and updates LOL-v2-Real to 21.65/0.8604. Baselines HVI-CIDNet [22], DarkIR [23], and MIRNet-v2 [18] are cited in Section II but not re-trained locally.", S_TNOTE),
        Spacer(1, 5.0),
        fig_box("paper_figures/focused/fig_cross_arch_v4.png",
                "Fig. 2. Controlled LOL-v1 450/35/15 comparison: L_RST (30ep, 3 seeds) vs. HybridMIRNet (20ep, s42). Unbounded gating (w=0.05) saturates both models (94.0% / 87.3%); target-entropy penalty (H_t=0.80, w=0.08) cuts saturation (0.00% / 0.23%). Clean PSNR spreads: 0.06/0.08 dB (L_RST val35/eval15, 3 arms) and 0.21/0.29 dB (HybridMIRNet val35/eval15).",
                CONTENT_W, 2.22 * inch),
    ]

    # ---- PAGE 4: Table III (Ep30 clean) + Fig. 3 (diag) ----
    t3 = [["Arm (Ep30, 3 seeds; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H [range]", "H_μ", "max>0.95", "ws std"]]
    for ak, al in [("IsupOnly", "No gate loss (0.00)"), ("Unbounded", "Unbounded (0.05)"), ("Bounded055", "Target-Ent. 0.55 (0.08)"), ("Bounded080", "Target-Ent. 0.80 (0.08)"), ("PerPixel055", "Per-Px 0.55 (0.08)")]:
        mv, me = cl[ak]["val35_mean"], cl[ak]["eval15_mean"]
        t3.append([al, f"{mv['psnr']:.2f} / {mv['ssim']:.4f} / {mv['lpips']:.4f} / {mv['de76']:.2f}", f"{me['psnr']:.2f} / {me['ssim']:.4f} / {me['lpips']:.4f} / {me['de76']:.2f}", f"{mv['pixel_ent']:.3f} [{hr(ak)}]", f"{mv['mean_branch_ent']:.3f}", f"{mv['pct_max_gt_095']:.2f}%", f"{mv['ws_std_mean']:.3f}"])
    p4_band = [
        Paragraph("TABLE III: Uniform Final-Epoch (Epoch 30) 15-Run Control on L_RST (5 Arms × 3 Seeds, 128×128, LOL 450/35/15)", S_TCAP),
        ieee_tbl(t3, [1.50*inch, 1.54*inch, 1.54*inch, 0.96*inch, 0.44*inch, 0.60*inch, 0.56*inch], bold_rows=[4, 5], fs=5.85, vpad=1.40),
        Paragraph("All 15 runs evaluated at exact final Epoch 30. Shared loss: L1 + 0.25(1−SSIM) + 0.10 L_color + 0.05 L_smooth, w_isup=0.5, w_iaux=0.2 (val35 L_std=0.065). Unbounded (w_gdiv=0.05) vs. Target-Entropy (0.08) weights are unmatched; see Section VI. Clean PSNR spans 0.17 dB (val35) and 0.09 dB (eval15) across all 5 arms.", S_TNOTE),
        Spacer(1, 5.0),
        fig_box("Results/phase2_diag_btgd.png",
                "Fig. 3. (a) Illumination map L(x) spatial-pixel distribution on val35 (40ep HybridMIRNet without vs. with L_isup/L_iaux: std 0.0098→0.0468). (b) L_RST spatial gate maps (R=Raw, G=Backbone, B=Illum, eval15 #780) and val35 entropy histograms (s42 best-val35 snapshot: H=0.796 vs. final Ep30 H=0.795).",
                CONTENT_W, 2.82 * inch),
    ]

    # ---- PAGE 5: Fig. 4 (H_t curve v4) + Table V (eval15 ONLY — NO n=50!) ----
    wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
    t5 = [["σ", "Target-Ent. 0.80 (P/S)", "vs. Unbnd. ΔP (wins, p_H)", "vs. Unbnd. ΔS (wins, p_H)", "vs. No-loss ΔP (wins, p_H)", "vs. No-loss ΔS (wins, p_H)"]]
    for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
        bm_p = e15n["summary"]["Bounded080"][sv]["psnr"]["mean"]
        bm_s = e15n["summary"]["Bounded080"][sv]["ssim"]["mean"]
        up, us = wt15[f"B080 vs Unbounded s={sv} PSNR"], wt15[f"B080 vs Unbounded s={sv} SSIM"]
        ip, is_ = wt15[f"B080 vs IsupOnly s={sv} PSNR"], wt15[f"B080 vs IsupOnly s={sv} SSIM"]
        fmt = lambda t, d: f"{t['diff']:+.{d}f} ({t['wins']}, {_fmt_p(t['p_holm'])}{'*' if t['sig_005'] else ' ns'})"
        t5.append([f"σ={sv}", f"{bm_p:.2f} / {bm_s:.3f}", fmt(up, 3), fmt(us, 4), fmt(ip, 3), fmt(is_, 4)])
    p5_band = [
        fig_box("paper_figures/focused/btgd_ht_curve_v4.png",
                "Fig. 4. Uniform Epoch-30 target-entropy control on L_RST (3 seeds). Unbounded (w=0.05) and No gate loss (w=0.00) have no target H_t and appear as horizontal reference lines.",
                CONTENT_W, 2.15 * inch),
        Spacer(1, 4.0),
        Paragraph("TABLE V: L_RST (Epoch 30) Additive Gaussian Noise on Untouched eval15 Only (n=15; 20-Test Holm-Bonferroni)", S_TCAP),
        ieee_tbl(t5, [0.54*inch, 1.00*inch, 1.40*inch, 1.40*inch, 1.40*inch, 1.40*inch], bold_rows=[4, 5], fs=5.7, vpad=1.35),
        Paragraph("Image-level two-sided Wilcoxon tests across 3-seed image means (pooled n=50 removed per review; NOT seed-level tests). Positive Δ favors Target-Ent. 0.80; negative Δ (σ=0.01 SSIM) favors No gate loss.", S_TNOTE),
        Spacer(1, 4.0),
        fig_box("paper_figures/focused/fig_multinoise_delta_v4.png",
                "Fig. 5. Non-overlapping Δ plots on untouched eval15 (L_RST, Epoch 30, 3 seeds): Target-Ent. 0.80 minus Unbounded (red) and minus No gate loss (blue). Asterisks (*) denote image-level Holm-Bonferroni p_H < 0.05 (20-test family).",
                CONTENT_W, 1.98 * inch),
    ]

    # ---- PAGE 6: Table VII (HMIR clean) + Table VIII (HMIR ALL 3 metrics + BOTH dirs!) + Table IX (PG ALL 3 metrics!) ----
    t7 = [["HybridMIRNet (Ep20, s42; w_gdiv)", "val35 (P / S / L / ΔE)", "eval15 (P / S / L / ΔE)", "H (/1.099)", "H_μ", "max>0.95 (v/e)", "ws std"]]
    for ak, al in [("HMIR_IsupOnly", "No gate loss (0.00)"), ("HMIR_Unbounded", "Unbounded (0.05)"), ("HMIR_Bounded080", "Target-Ent. 0.80 (0.08)")]:
        rv, re_ = hmir[ak]["val35"], hmir[ak]["eval15"]
        t7.append([al, f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f} / {rv['de76']:.2f}", f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f} / {re_['de76']:.2f}", f"{rv['pixel_ent']:.3f}", f"{rv['mean_branch_ent']:.3f}", f"{rv['pct_max_gt_095']:.2f}% / {re_['pct_max_gt_095']:.2f}%", f"{float(np.mean(rv['ws_std'])):.3f}"])

    ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
    t8 = [["σ (eval15)", "No gate loss\n(P / S / L)", "Unbounded\n(P / S / L)", "Target-Ent. 0.80\n(P / S / L)", "T0.80 vs. Unbnd.\n(ΔP / ΔS / ΔL; p_H*)", "T0.80 vs. No-loss\n(ΔP / ΔS / ΔL; p_H*)"]]
    for sv in ("0.0", "0.01", "0.03", "0.05"):
        sm = hme15["summary"]
        fm = lambda a: f"{sm[a][sv]['psnr']:.2f}/{sm[a][sv]['ssim']:.3f}/{sm[a][sv]['lpips']:.3f}"
        cell = lambda ref: " / ".join(
            f"{ht15[f'B080 vs {ref} s={sv} {mk}']['diff']:+.{d}f}{'*' if ht15[f'B080 vs {ref} s={sv} {mk}']['sig_005'] else ''}"
            for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3))
        )
        t8.append([f"σ={sv}", fm("HMIR_IsupOnly"), fm("HMIR_Unbounded"), fm("HMIR_Bounded080"), cell("HMIR_Unbounded"), cell("HMIR_IsupOnly")])

    lpg = cpg["lrst_ep30_pg_eval15"]["summary"]
    hpg = cpg["hmir_ep20_pg_eval15"]["summary"]
    lpt = {t["test"]: t for t in cpg["lrst_ep30_pg_eval15"]["wilcoxon_holm_18"]}
    hpt = {t["test"]: t for t in cpg["hmir_ep20_pg_eval15"]["wilcoxon_holm_18"]}
    t9 = [["Model / PG\n(eval15)", "No gate loss\n(P / S / L)", "Unbounded\n(P / S / L)", "Target-Ent. 0.80\n(P / S / L)", "T0.80 vs. Unbnd.\n(ΔP / ΔS / ΔL)", "T0.80 vs. No-loss\n(ΔP / ΔS / ΔL)"]]
    for rk, rl in [("PG_low", "PG-Low"), ("PG_med", "PG-Med"), ("PG_high", "PG-High")]:
        fm = lambda a: f"{lpg[a][rk]['psnr']:.2f}/{lpg[a][rk]['ssim']:.3f}/{lpg[a][rk]['lpips']:.3f}"
        cu = " / ".join(f"{lpt[f'B080 vs Unbounded {rk} {mk}']['diff']:+.{d}f}{'*' if lpt[f'B080 vs Unbounded {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
        ci = " / ".join(f"{lpt[f'B080 vs IsupOnly {rk} {mk}']['diff']:+.{d}f}{'*' if lpt[f'B080 vs IsupOnly {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
        t9.append([f"L_RST {rl}", fm("IsupOnly"), fm("Unbounded"), fm("Bounded080"), cu, ci])
    for rk, rl in [("PG_low", "PG-Low"), ("PG_med", "PG-Med"), ("PG_high", "PG-High")]:
        fm = lambda a: f"{hpg[a][rk]['psnr']:.2f}/{hpg[a][rk]['ssim']:.3f}/{hpg[a][rk]['lpips']:.3f}"
        cu = " / ".join(f"{hpt[f'B080 vs HMIR_Unbounded {rk} {mk}']['diff']:+.{d}f}{'*' if hpt[f'B080 vs HMIR_Unbounded {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
        ci = " / ".join(f"{hpt[f'B080 vs HMIR_IsupOnly {rk} {mk}']['diff']:+.{d}f}{'*' if hpt[f'B080 vs HMIR_IsupOnly {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
        t9.append([f"HMIR {rl}", fm("HMIR_IsupOnly"), fm("HMIR_Unbounded"), fm("HMIR_Bounded080"), cu, ci])

    p6_band = [
        Paragraph("TABLE VII: HybridMIRNet 32.56M Clean Splits & Gate Statistics (Epoch 20, s42; val35 L_std=0.064)", S_TCAP),
        ieee_tbl(t7, [1.46*inch, 1.54*inch, 1.54*inch, 0.56*inch, 0.44*inch, 1.04*inch, 0.56*inch], bold_rows=[3], fs=5.7, vpad=1.22),
        Spacer(1, 3.0),
        Paragraph("TABLE VIII: HybridMIRNet 32.56M Additive Gaussian Noise on Untouched eval15 (All 3 Metrics & Both Directions; 24-Test Holm)", S_TCAP),
        ieee_tbl(t8, [0.64*inch, 1.16*inch, 1.16*inch, 1.16*inch, 1.51*inch, 1.51*inch], bold_rows=[], fs=5.45, vpad=1.18),
        Paragraph("*p_H < 0.05 (two-sided image-level Wilcoxon, 24-test Holm family). Δ = T0.80 − Ref. (for LPIPS, negative Δ favors T0.80). All 3 metrics & both directions shown; pooled n=50 removed.", S_TNOTE),
        Spacer(1, 3.0),
        Paragraph("TABLE IX: Realistic Poisson-Gaussian Noise on Untouched eval15 (All 3 Metrics & Both Directions; 18-Test Holm per Model)", S_TCAP),
        ieee_tbl(t9, [0.76*inch, 1.14*inch, 1.14*inch, 1.14*inch, 1.48*inch, 1.48*inch], bold_rows=[3, 6], fs=5.4, vpad=1.16),
        Paragraph("Low: (a=.002, b=.008); Med: (.008, .015); High: (.020, .025). *p_H < 0.05 (18-test Holm per model). PG-Med & PG-High reported separately; PG-Low shows no reversal on HybridMIRNet (19.35 vs. 19.40 dB, ns). L_RST PG-High 3-seed stds: No-loss ±0.56, Unbnd ±0.30, Target-Ent. 0.55 ±0.42 (15.28 dB), Target-Ent. 0.80 ±0.03 (15.07 dB), Per-Px 0.55 ±0.41 (14.92 dB).", S_TNOTE),
        Spacer(1, 3.0),
        fig_box("paper_figures/focused/fig_pg_noise_v4.png",
                "Fig. 6. Realistic Poisson-Gaussian (shot + read) sensor noise on untouched eval15: (a) L_RST (3-seed mean ± std) and (b) HybridMIRNet (s42).",
                CONTENT_W, 1.78 * inch),
    ]

    # ---- PAGE 7: Fig. 7 (3-seed skip-ablated intv!) + Table X (3-seed skip-ablated) + Table XI (15ep controls) ----
    ls_ = v4["lrst_3seed_skip_intv_e15_s005"]
    hs_ = v4["hmir_s42_skip_intv_e15_s005"]
    t10 = [["Model / Arm (eval15, σ=0.05)", "Learned", "I_m Only (ΔI=0)", "Uniform", "Raw (1,0,0)", "Back. (0,1,0)", "Illum. (0,0,1)", "ΔI Only (I_m=0)"]]
    for lbl, ak in [("HybridMIRNet No gate loss (s42)", "HMIR_IsupOnly"), ("HybridMIRNet Target-Ent. 0.80 (s42)", "HMIR_Bounded080"), ("HybridMIRNet Unbounded (s42)", "HMIR_Unbounded")]:
        d = hs_[ak]
        t10.append([lbl, f"{d['natural']['psnr']:.2f}", f"{d['skip_only_Im']['psnr']:.2f}", f"{d['uniform']['psnr']:.2f}", f"{d['raw']['psnr']:.2f}", f"{d['backbone']['psnr']:.2f}", f"{d['illum']['psnr']:.2f}", f"{d['noskip_natural']['psnr']:.2f}"])
    for lbl, ak in [("L_RST No gate loss (3 seeds)", "IsupOnly"), ("L_RST Target-Ent. 0.80 (3 seeds)", "Bounded080"), ("L_RST Unbounded (3 seeds)", "Unbounded")]:
        d = ls_[ak]
        t10.append([lbl, f"{d['natural']['mean']:.2f}±{d['natural']['std']:.2f}", f"{d['skip_only_Im']['mean']:.2f}±{d['skip_only_Im']['std']:.2f}", f"{d['uniform']['mean']:.2f}±{d['uniform']['std']:.2f}", f"{d['raw']['mean']:.2f}±{d['raw']['std']:.2f}", f"{d['backbone']['mean']:.2f}±{d['backbone']['std']:.2f}", f"{d['illum']['mean']:.2f}±{d['illum']['std']:.2f}", f"{d['noskip_natural']['mean']:.2f}±{d['noskip_natural']['std']:.2f}"])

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
        fig_box("paper_figures/focused/fig_skip_intv_3seed_v4.png",
                "Fig. 7. Skip-ablated forced-gate intervention on eval15 at σ=0.05: (a) HybridMIRNet (s42) and (b) L_RST (all 3 seeds, mean ± std). Zeroing I_m (ΔI Only) collapses every model to 6.6–6.9 dB because Stage-4 residual ΔI is trained atop I_m. On L_RST (3 seeds), Target-Ent. 0.80 beats Unbounded under Learned (14.12 vs. 13.63), Uniform (14.00 vs. 13.39), and Raw (13.96 vs. 12.76).",
                CONTENT_W, 2.02 * inch),
        Spacer(1, 3.0),
        Paragraph("TABLE X: Skip-Ablated Forced-Gate Intervention (eval15, σ=0.05 PSNR [dB]; All 3 Seeds for L_RST)", S_TCAP),
        ieee_tbl(t10, [1.74*inch, 0.74*inch, 0.82*inch, 0.76*inch, 0.76*inch, 0.76*inch, 0.76*inch, 0.80*inch], bold_rows=[3, 5], fs=5.35, vpad=1.18),
        Paragraph("Removing I_m breaks residual scaling (all arms 6.38–7.29 dB across forced gates), so forced-gate tests do not isolate branches in this architecture. On HybridMIRNet, I_m alone (ΔI=0) already reaches 16.47 dB under Unbounded vs. 15.37 (Target-Ent. 0.80) and 15.03 (No gate loss).", S_TNOTE),
        Spacer(1, 3.5),
        Paragraph("TABLE XI: 15-Epoch Three-Seed Architectural Controls (Initial Recipe, No Gate/Illum. Reg.; Holm-Bonferroni)", S_TCAP),
        ieee_tbl(t11, [1.96*inch, 1.24*inch, 1.24*inch, 0.96*inch, 1.74*inch], bold_rows=[3], fs=5.6, vpad=1.12),
        Paragraph("Full Hybrid vs. Backbone-only: +0.04 dB val35 PSNR (p_H=0.942, ns) and −0.03 dB eval15 PSNR; beats Uniform 1/3 and 1×1 concat on val35 PSNR by +0.83/+1.04 dB (p_H≤1.04×10⁻⁴*). Curve-free achieves higher PSNR on both splits (21.23/19.30 dB).", S_TNOTE),
    ]

    # ---- PAGE 8: Fig. 8 (Gate-aware visuals: No gate loss vs Unbounded vs Target-Ent 0.80!) + Disc + Conc + Refs [1..26] ----
    p8_band = [
        fig_box("paper_figures/focused/fig08_gate_visuals_v4.png",
                "Fig. 8. Enhanced outputs and RGB spatial gate maps (R=Raw, G=Backbone, B=Illumination) on LOL-v1 eval15 (#146, #780; L_RST, s42, Ep30): No gate loss stays flat/uniform (H≈1.09 nats), Unbounded collapses into primary-color one-hot regions (H=0.016–0.036), and Target-Ent. 0.80 produces smooth spatial blending (H=0.715–0.870). Note No gate loss achieves higher PSNR/SSIM on #780.",
                CONTENT_W, 2.75 * inch),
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
        title="Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement: When a Target-Entropy Penalty Helps—and When It Does Not",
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
    story.append(Paragraph("Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement:<br/>When a Target-Entropy Penalty Helps—and When It Does Not", S_TITLE))
    if double_blind:
        story.append(Paragraph("Anonymous Authors", S_AUTH))
        story.append(Paragraph("Double-blind review submission", S_AFF))
    else:
        story.append(Paragraph("Vyom Dubey, Vijendra, and Gautam", S_AUTH))
        story.append(Paragraph("Department of Computer Science and Engineering, IIIT Sonepat, Haryana, India | dubeyvyom26@gmail.com | https://github.com/devillikevd/sip1", S_AFF))
    story.append(FrameBreak())

    story.append(Paragraph(
        _sym("<b><i>Abstract</i>—We study fusion-gate saturation in multi-stream low-light enhancement. "
             "A negative mutual-information regularizer—known from clustering and mixture-of-experts routing to favor confident, balanced assignments—drives near-one-hot gating (94.0% on a 2.89M Restormer hybrid, L_RST; 87.3% on a 32.56M CNN, HybridMIRNet), whereas removing gate regularization leaves gates nearly uniform (0.0% saturation). "
             "A target-entropy penalty (<i>H</i><sub>t</sub>=0.80) removes saturation (0.00% and 0.23%). "
             "On L_RST (15 runs: 5 arms × 3 seeds, uniform Epoch 30), the penalty improves image-level results over the unbounded loss under stronger synthetic Gaussian and Poisson-Gaussian noise, although gains over no gate loss are small relative to seed variation (e.g., +0.25 dB vs. ±0.36 dB at σ=0.05) and mild noise favors no gate loss. "
             "On HybridMIRNet (single seed), unbounded gating performs better under heavy Gaussian (+0.49 dB) and PG-High (+0.52 dB) noise. "
             "Skip-ablated forced-gate experiments show that the Stage-4 backbone skip carries most of the output (ΔI-only drops to 6.6–6.9 dB), preventing clean branch isolation; on HybridMIRNet, the heavy-noise difference is already present in the Stage-2 output before Stage-3 fusion.</b>"),
        S_ABS,
    ))
    story.append(Paragraph("<b><i>Index Terms</i>—Low-light enhancement, gate saturation, mutual information, target-entropy penalty, skip ablation.</b>", S_ABS))

    story.append(Paragraph("I. INTRODUCTION", S_H1))
    story.append(Paragraph(
        "Multi-stream low-light image enhancement (LLIE) architectures combine physical Retinex priors [1], [2] with deep restoration backbones [3], [4] to lift exposure while suppressing noise. "
        "Because auxiliary streams are supervised indirectly through final reconstruction loss, adaptive fusion gates can either stay nearly uniform across pixels or collapse into near-binary switches when paired with standard information-theoretic diversity losses.",
        S_BODY,
    ))
    story.append(Paragraph(
        "In discriminative clustering (RIM [5], IMSAT [6]) and mixture-of-experts (MoE) routing [7], [8], maximizing mutual information (MI) between inputs and discrete assignments intentionally pushes assignments toward confident, balanced one-hot states—akin to the inverse of confidence penalties [9]. "
        "Meanwhile, multimodal studies document modality imbalance and co-adaptation [10], [11], often mitigated via stochastic stream dropout [12]. "
        "For continuous image fusion, this creates a practical question: <i>when is gate regularization useful compared with leaving gates unregularized (0% saturation), and when does hard switching unexpectedly help?</i>",
        S_BODY,
    ))
    story.append(Paragraph(
        "This diagnostic study evaluates that question using uniform final-epoch rules, MD5 plus perceptual-hash leakage audits, realistic shot+read noise, and skip-ablated forced-gate tests across two multi-stream models:",
        S_BODY,
    ))
    story.append(Paragraph("• <b>Classical characterization &amp; target-entropy penalty:</b> We recall why negative-MI gating favors balanced one-hot gates [5], [6], verify optimum-manifold existence for a target-entropy penalty (<i>H</i><sub>t</sub>), and evaluate two target levels (0.55, 0.80) plus a per-pixel variant against both Unbounded and No-gate-loss baselines.", S_BUL))
    story.append(Paragraph("• <b>Confound-aware evaluation &amp; realistic noise:</b> On untouched <i>eval15</i> (15 runs: 5 arms × 3 seeds on L_RST; 3 runs on HybridMIRNet), we test additive Gaussian and heteroscedastic Poisson-Gaussian noise, report all three metrics and both directions without pooling <i>val35</i>, and explicitly document remaining weight and model confounds.", S_BUL))
    story.append(Paragraph("• <b>Skip-ablated intervention &amp; perceptual-hash audit:</b> Ablating the Stage-4 skip (<i>I<sub>m</sub></i>) shows residual ΔI cannot stand alone (6.6–6.9 dB), invalidating naive branch-isolation claims; on HybridMIRNet, the heavy-noise gap already appears in <i>I<sub>m</sub></i> alone (16.47 vs. 15.37/15.03 dB). A 64-bit dHash audit reveals 13/15 <i>LOL-v1 eval15</i> GT frames are near-duplicates (dHash≤5) of <i>our485</i>, whereas internal <i>LOL-v2</i> splits show 0/100.", S_BUL))

    story.append(Paragraph("II. RELATED WORK", S_H1))
    story.append(Paragraph(
        "<i>Mutual-Information, Confidence &amp; Multimodal Regularization.</i> Maximizing MI via marginal minus conditional entropy originates in discriminative clustering (RIM [5], IMSAT [6]). Sparsely-gated MoE [7] and Switch Transformers [8] combine hard top-<i>k</i> routing with load balancing. Conversely, Pereyra et al. [9] penalize overly confident (low-entropy) outputs to improve generalization. In multimodal learning, ModDrop [12] drops entire streams during training to curb co-adaptation, while Wang et al. [10] and Peng et al. [11] address uneven gradient rates across modalities—directly motivating controlled tests of whether soft or hard gating aids multi-stream restoration.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Retinex &amp; Multi-Stream LLIE.</i> Classical Retinex [1] and LIME [2] precede learned decomposition/unfolding networks (RetinexNet [13], KinD [14], URetinex-Net [15]) and quadratic-curve methods (Zero-DCE [16], Zero-DCE++ [17]). Multi-scale and Transformer/wavelet backbones include MIRNet [3], MIRNet-v2 [18], Restormer [4], SNR-Net [19], Retinexformer [20], RetinexMamba [21], HVI-CIDNet [22], DarkIR [23], and CWNet [24]; generative models [25], [26] cover unpaired enhancement.",
        S_BODY,
    ))

    story.append(Paragraph("III. METHOD AND REMARK", S_H1))
    story.append(Paragraph("<i>A. Shared Four-Stage Architecture &amp; Equations</i>", S_H2))
    story.append(Paragraph(
        _sym("Both models share four stages (Fig. 1): <b>HybridMIRNet</b> (32,561,699 params; 32.21M Stage-2 MIRNet CNN [3], 74.3K Stage 1) and <b>L_RST</b> (2,892,427 params; 2.69M Stage-2 three-scale Restormer U-Net [4], 44.4K Stage 1, <i>dim</i>=48, blocks (2,3,4), heads (2,4,8)). "
             "<b>Stage 1</b> runs dilated depthwise-separable SE blocks on <i>I</i> ∈ [0,1]<sup>3×H×W</sup> to predict illumination <i>L</i> ∈ (0,1]<sup>1×H×W</sup>, eight curve maps <i>A<sub>k</sub></i> ∈ [−1,1] applied iteratively via <i>X<sub>k</sub></i>=<i>X<sub>k−1</sub></i>+<i>A<sub>k</sub>X<sub>k−1</sub></i>(1−<i>X<sub>k−1</sub></i>) (<i>k</i>=1..8) yielding <i>I<sub>il</sub></i>, and 64-ch features <i>F<sub>il</sub></i>. "
             "<b>Stage 2</b> restores <i>I<sub>il</sub></i> to (<i>I<sub>m</sub></i>, <i>F<sub>m</sub></i>). "
             "<b>Stage 3 (AFF)</b> encodes raw input <i>I</i> into <i>F<sub>o</sub></i>, modulates <i>F<sub>m</sub></i> with <i>L</i>, concatenates [<i>F<sub>o</sub></i>, <i>F<sub>m</sub></i>, <i>F<sub>il</sub></i>, <i>M</i><sub>snr</sub>, <i>L</i>], and applies a 3-layer conv gate + softmax to produce <i>W<sub>s</sub></i> ∈ [0,1]<sup>3×H×W</sup> (Σ<sub>b</sub><i>W<sub>s,b</sub></i>=1). A global channel head reweights each branch before a 2-conv residual block outputs <i>F</i><sub>fused</sub>. "
             "<b>Stage 4</b> outputs <i>Î</i> = clamp(<i>I<sub>m</sub></i> + Δ<i>I</i>(<i>F</i><sub>fused</sub>), 0, 1)."),
        S_BODY,
    ))

    # ================== PAGE 2: FIG 1 + EQS + REMARK 1 + IV. SETUP + TABLE II (dHash!) ==================
    story.append(NextPageTemplate("P2"))
    story.append(PageBreak())
    story.extend(p2_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Losses, SNR Prior &amp; Target-Entropy Penalty</i>", S_H2))
    story.append(Paragraph(
        _sym("Illumination supervision <i>L</i><sub>isup</sub>, auxiliary curve anchor <i>L</i><sub>iaux</sub>, and local SNR prior <i>M</i><sub>snr</sub> follow:"),
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq1_isup.png", 1, max_h=0.39 * inch))
    story.append(eq_img_row("paper_figures/focused/eq2_iaux_snr.png", 2, max_h=0.30 * inch))
    story.append(Paragraph(
        _sym("where <i>Y</i>=0.299<i>R</i>+0.587<i>G</i>+0.114<i>B</i> is input luminance, <i>B</i><sub>9</sub>/<i>B</i><sub>5</sub> are reflect box blurs (target detached), and <i>s</i>=<i>B</i><sub>5</sub>(<i>Y</i>)/(|<i>Y</i>−<i>B</i><sub>5</sub>(<i>Y</i>)|+10<sup>−3</sup>). "
             "Reconstruction uses <b>L1 (1.0) + 0.25(1−SSIM) + 0.10 <i>L</i><sub>color</sub> + 0.05 <i>L</i><sub>smooth</sub></b>, where "
             "<i>L</i><sub>color</sub> sums gray-world channel-mean RMS √((<i>μ<sub>R</sub></i>−<i>μ<sub>G</sub></i>)²+(<i>μ<sub>R</sub></i>−<i>μ<sub>B</sub></i>)²+(<i>μ<sub>G</sub></i>−<i>μ<sub>B</sub></i>)²+10<sup>−8</sup>) and pixel angular deviation 1−cos(<i>Î</i>+10<sup>−4</sup>, <i>I</i><sub>gt</sub>+10<sup>−4</sup>), and "
             "<i>L</i><sub>smooth</sub> combines edge-aware TV on <i>L</i> (weighted by exp(−10|∇<i>Y</i>|)) with 0.5× quadratic TV on {<i>A<sub>k</sub></i>}. "
             "The negative-MI gate loss is <i>L</i><sub>gdiv</sub>=<i>E<sub>p</sub></i>[<i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)]−<i>H</i>(<i>μ<sub>W</sub></i>) (<i>W<sub>s</sub></i> clamped to [10<sup>−6</sup>,1], nats); its mean and per-pixel target-entropy penalties are:"),
        S_BODY,
    ))
    story.append(eq_img_row("paper_figures/focused/eq3_btgd.png", 3, max_h=0.29 * inch))
    story.append(eq_img_row("paper_figures/focused/eq4_btgd_px.png", 4, max_h=0.29 * inch))

    story.append(remark_box(
        "<b>Remark 1 (Classical Negative-MI Optimum &amp; Target Manifold).</b> For <i>K</i>=3 softmax branches [5], [6]: "
        "<i>(i)</i> Since <i>H</i>(<i>W<sub>s</sub></i>|<i>p</i>)≥0 (eq. iff one-hot) and <i>H</i>(<i>μ<sub>W</sub></i>)≤ln 3 (eq. iff <i>μ<sub>W</sub></i>=1/3 by Gibbs' inequality), <i>L</i><sub>gdiv</sub> has its unique global minimum −ln 3 ≈ −1.099 at 1/3-balanced one-hot gates (below 2-way 50/50 at −0.406 and uniform at 0.000). "
        "<i>(ii)</i> For any <i>H</i><sub>t</sub>∈[0, ln 3], both (<i>E<sub>p</sub></i>[<i>H</i>]−<i>H</i><sub>t</sub>)² and −<i>H</i>(<i>μ<sub>W</sub></i>) attain their minima simultaneously at <i>E<sub>p</sub></i>[<i>H</i>]=<i>H</i><sub>t</sub>, <i>μ<sub>W</sub></i>=1/3 (lifting one-hot to −0.796 at <i>H</i><sub>t</sub>=0.55 and −0.459 at 0.80). By the Intermediate Value Theorem, there exists <i>p</i>*=(<i>a</i>,<i>b</i>,<i>b</i>) with <i>a</i>+2<i>b</i>=1 and <i>H</i>(<i>p</i>*)=<i>H</i><sub>t</sub>; cyclically permuting it across three equal pixel subsets attains −ln 3 for both Eqs. (3) and (4). □"
    ))

    story.append(Paragraph("IV. EXPERIMENTAL SETUP AND PROTOCOLS", S_H1))
    story.append(Paragraph(
        _sym("<i>Training &amp; Confound Disclosure.</i> On <b>LOL-v1</b> (<i>our485</i> split into 450 train / 35 <i>val35</i>; held-out <i>eval15</i>), all <b>15 L_RST runs (5 arms × 3 seeds: {42,123,456})</b> train 30 epochs @ 128×128 random crops (random flip aug., bs=4×2, AdamW lr=3×10<sup>−4</sup>, cosine→10<sup>−6</sup>, 2ep warmup, FP16), sharing <i>w</i><sub>isup</sub>=0.5, <i>w</i><sub>iaux</sub>=0.2, with <i>w</i><sub>gdiv</sub>=0.00 (No gate loss), 0.05 (Unbounded), and 0.08 (Target-Ent. 0.55, 0.80, Per-Px 0.55). "
             "<i>H</i><sub>t</sub>∈{0.55, 0.80} were chosen exploratorily to bracket ln 2=0.693. "
             "<b>HybridMIRNet</b> (32.56M) trains 20 epochs @ 128×128 (bs=2×4, grad-ckpt, lr=2×10<sup>−4</sup>, s42) with identical loss weights. "
             "<i>Confound note:</i> gate weights (0.05 vs. 0.08) and backbone recipes (epochs, LR, batch, seed count, capacity) are unmatched; Section VI states the resulting scope limits."),
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Evaluation &amp; Statistics.</i> All checkpoints are evaluated at exact final epochs (Epoch 30 for L_RST; Epoch 20 for HybridMIRNet, equal to best) at native resolution in <b>sRGB [0,1] without GT-mean scaling</b>: PSNR, channel-axis SSIM, LPIPS (AlexNet v0.1), and CIE ΔE<sub>76</sub> (via <i>rgb2lab</i>). Synthetic noise uses fixed NumPy seed 2026. Pairwise tests use two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction (<i>p</i><sub>H</sub>) <b>across untouched <i>eval15</i> images (<i>n</i>=15)</b> using 3-seed image means (pooled <i>n</i>=50 removed). Image-level <i>p</i><sub>H</sub> values do not establish seed-level significance.",
        S_BODY,
    ))
    story.append(Paragraph("TABLE II: Exact MD5 &amp; 64-Bit Perceptual Hash (dHash) Audit", S_TCAP))
    t2 = [
        ["Split Comparison (GT Images)", "Tr / Te", "MD5", "dHash=0", "dHash≤5", "Min / Med"],
        ["LOL-v1 our485 vs. eval15", "485 / 15", "0", "4", "13", "0 / 2"],
        ["our485 vs. LOL-v2 Real test", "485 / 100", "6", "91", "91", "0 / 0"],
        ["LOL-v2 Real train vs. test", "689 / 100", "0", "0", "0", "10 / 16"],
        ["LOL-v2 Syn train vs. test", "900 / 100", "0", "0", "0", "6 / 15"],
    ]
    story.append(ieee_tbl(t2, [1.28*inch, 0.50*inch, 0.28*inch, 0.42*inch, 0.42*inch, 0.50*inch], bold_rows=[1, 2], fs=5.25, vpad=1.28))
    story.append(Paragraph("MD5 catches exact files only. Pixel SSIM confirms 12/15 LOL-v1 eval15 GT images share SSIM 0.891–0.994 with adjacent-ID frames in our485 (e.g., 79↔81: 0.994, 55↔53: 0.984). Internal LOL-v2 splits show zero near-duplicates (dHash≤5).", S_TNOTE))

    # ================== PAGE 3: TABLE I (LOL-v1) + FIG 2 + V.A ==================
    story.append(NextPageTemplate("P3"))
    story.append(PageBreak())
    story.extend(p3_band)
    story.append(FrameBreak())

    story.append(Paragraph("V. EXPERIMENTAL RESULTS", S_H1))
    story.append(Paragraph("<i>A. LOL-v1 Benchmark Context &amp; Overlap Findings</i>", S_H2))
    story.append(Paragraph(
        f"Table I places our short-budget models alongside same-split baselines and full-485 published leaders. "
        f"On the 450/35/15 split, L_RST Target-Ent. 0.80 (30ep, 3-seed mean: {rh_b80['eval15_mean']['psnr']:.2f} dB / {rh_b80['eval15_mean']['ssim']:.4f} / {rh_b80['eval15_mean']['lpips']:.4f}) edges single-seed 40ep Retinexformer [20] ({rf40['eval15']['standard']['psnr']:.2f} dB, margin +0.18 dB) and 40ep SNR-Net [19] (39.12M default, {sn40['eval15']['standard']['psnr']:.2f} dB), while using 2.7× more GMACs than Retinexformer (42.75 vs. 15.57 @256²). "
        f"Because the 40ep baselines are single seeds designed for longer schedules, this comparison is not convergence-matched. Against full-485 leaders, L_RST trails Retinexformer ({rf_off['psnr']:.2f} dB) by 4.63 dB and CWNet [24] (23.60 dB) by 3.08 dB.",
        S_BODY,
    ))
    story.append(FrameBreak())
    story.append(Paragraph("<i>HybridMIRNet Underperformance &amp; Dataset Caveat</i>", S_H2))
    story.append(Paragraph(
        "Notably, the 32.56M <b>HybridMIRNet</b> run (20ep, s42) scores <b>19.74 dB</b> on <i>eval15</i>—0.60 dB <i>behind</i> the 1.61M 40ep Retinexformer (20.34 dB) and 0.78 dB behind L_RST (20.52 dB), reflecting its short 20-epoch budget and smaller batch/LR. "
        "Separately, Table II shows why perceptual hashing matters alongside MD5: standard <i>LOL-v1 eval15</i> contains 12/15 near-duplicate burst frames (SSIM 0.89–0.994) of <i>our485</i>, and 91/100 <i>LOL-v2 Real</i> test GTs match <i>our485</i> at dHash=0. Future benchmarks should prefer the clean internal <i>LOL-v2</i> splits (0/100 dHash≤5) or real-noisy datasets. A 3-seed prolonged-training <i>LOL-v2 Synthetic</i> run (omitted here because unbounded <i>w</i><sub>gdiv</sub>=0.005 saturated 98.9% of pixels) is documented in the supplementary material.",
        S_BODY,
    ))

    # ================== PAGE 4: TABLE III + FIG 3 + V.B + TABLE IV ==================
    story.append(NextPageTemplate("P4"))
    story.append(PageBreak())
    story.extend(p4_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>B. Gate Saturation &amp; Illumination Probe (Epoch 30)</i>", S_H2))
    story.append(Paragraph(
        f"Table III and Figs. 3–4 evaluate the target-entropy penalty across 15 runs (5 arms × 3 seeds) at uniform Epoch 30. Every seed of Unbounded (<i>w</i><sub>gdiv</sub>=0.05) collapses to near-binary switching (<b><i>H</i>={hr('Unbounded')}</b>, max&gt;0.95={sr('Unbounded')}), lowering mean SSIM (−0.0067 <i>val35</i>, −0.0058 <i>eval15</i>) and raising LPIPS (+0.0090/+0.0070) relative to No gate loss. Leaving gates unregularized keeps them flat (<b><i>H</i>={hr('IsupOnly')}</b>, 0.00% sat, <i>ws</i> std 0.016).",
        S_BODY,
    ))
    story.append(Paragraph(
        f"Target-Entropy tracks <i>H</i><sub>t</sub> accurately (0.55: <b>{hr('Bounded055')}</b>; 0.80: <b>{hr('Bounded080')}</b>, <i>H<sub>μ</sub></i>=1.098). Observed <i>val35</i> histograms (Table IV(a)) show Target-Ent. 0.55 places 16.6% of pixels at <i>H</i>&lt;0.05 and 24.2% below <i>H</i>=0.23; Target-Ent. 0.80 eliminates near-one-hot pixels (0.00%); and Per-Px 0.55 concentrates 98.0% inside [0.23, 0.80) at −0.11 dB clean <i>val35</i> PSNR. Clean PSNR spans 0.17 dB (<i>val35</i>) and 0.09 dB (<i>eval15</i>) across all five arms.",
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Illumination Supervision Probe (Table IV(b)).</i> Supervising <i>L</i> against a non-flat target necessarily increases <i>L</i><sub>std</sub> (spatial std across <i>val35</i> pixels: 0.0004→0.0681 in 20ep L_RST, vs. 0.0098→0.0468 per-image mean std in 40ep HybridMIRNet, Fig. 3(a)). In the single-seed 20ep probe (s42), illumination supervision raises PSNR (+0.26 dB) and lowers LPIPS (−0.0128) while slightly lowering SSIM (−0.0009).",
        S_BODY,
    ))
    story.append(FrameBreak())
    ep30b = gb["lrst_val35_3seed_ep30"]
    t_bins = [["Arm (Ep30, 8.4M px/s)", "H<.05", "H<.23", "[.23,.55)", "[.55,.80)", "[.80,1)", "≥1.00"]]
    for bk, bl in [("IsupOnly", "No gate loss"), ("Unbounded", "Unbounded"), ("Mean055", "Target-Ent. 0.55"), ("Mean080", "Target-Ent. 0.80"), ("PerPixel055", "Per-Px 0.55")]:
        b = ep30b[bk]
        t_bins.append([bl, f"{b['pct_H_lt_005']:.1f}%", f"{b['pct_H_lt_023']:.1f}%", f"{b['pct_H_023_055']:.1f}%", f"{b['pct_H_055_080']:.1f}%", f"{b['pct_H_080_100']:.1f}%", f"{b['pct_H_ge_100']:.1f}%"])
    story.append(Paragraph("TABLE IV: (a) Ep30 val35 Entropy Bins &amp; (b) 20ep Single-Term Probe", S_TCAP))
    story.append(ieee_tbl(t_bins, [0.98*inch, 0.40*inch, 0.40*inch, 0.45*inch, 0.45*inch, 0.40*inch, 0.36*inch], bold_rows=[3, 4, 5], fs=5.15, vpad=1.28))
    t_cf = [["20ep L_RST Single-Term (s42)", "val35 P / S / L", "L_std", "H (nats)", "max>.95"]]
    for ck, cl_lbl in [("CF_0_Base", "Base (no extra terms)"), ("CF_1_IsupOnly", "+Illum. sup. (0.5, 0.2)"), ("CF_2_SNR_AttnOnly", "+SNR attn. only"), ("CF_3_GDivOnly", "+Unbounded (w=0.01)"), ("CF_4_Full", "All terms (w=0.01)")]:
        cv = cf[ck]
        t_cf.append([cl_lbl, f"{cv['psnr']:.2f} / {cv['ssim']:.4f} / {cv['lpips']:.4f}", f"{cv['L_std']:.4f}", f"{cv['pixel_ent']:.3f}", f"{cv['pct_max_gt_095']:.1f}%"])
    story.append(Spacer(1, 3.0))
    story.append(ieee_tbl(t_cf, [1.22*inch, 0.94*inch, 0.42*inch, 0.44*inch, 0.42*inch], bold_rows=[2], fs=5.15, vpad=1.28))
    story.append(Paragraph("Exact gate weight in rows 4–5: w_gdiv=0.01 (lower than w_gdiv=0.05 in Table III, explaining H=0.850/1.095 vs. 0.034). L_std is spatial pixel std aggregated across val35 (20ep L_RST).", S_TNOTE))

    # ================== PAGE 5: FIG 4 + TABLE V + FIG 5 (delta!) + V.C + TABLE VI ==================
    story.append(NextPageTemplate("P5"))
    story.append(PageBreak())
    story.extend(p5_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>C. Additive Gaussian Noise on Untouched eval15</i>", S_H2))
    story.append(Paragraph(
        _sym(f"Table V and Fig. 5 evaluate <b>untouched <i>eval15</i> (<i>n</i>=15)</b> across five Gaussian levels σ∈{{0.01..0.08}}. "
             f"Out of 20 image-level Holm-Bonferroni tests, {eb+er}/20 reach <i>p</i><sub>H</sub>&lt;0.05: <b>{eb} favor Target-Ent. 0.80</b> (σ=0.05/0.08 PSNR &amp; SSIM vs. both references, plus σ=0.01–0.03 SSIM vs. Unbounded) and <b>{er} favors No gate loss</b> (σ=0.01 SSIM: −0.0074, 0/15, <i>p</i><sub>H</sub>=1.22×10<sup>−3</sup>). "
             "Note that absolute PSNR drops to 12.4–14.1 dB at σ=0.05–0.08, reflecting zero noise augmentation during training; noise-augmented training and real noisy benchmarks remain essential next steps."),
        S_BODY,
    ))
    story.append(Paragraph(
        "<i>Small Gains Relative to Seed Variation.</i> At σ=0.05, Target-Ent. 0.80 improves over No gate loss by +0.251 dB (<i>p</i><sub>H</sub>=0.048, 14/15 images), which is <i>smaller</i> than No gate loss's own 3-seed std (±0.36 dB; overlapping seeds [13.92–14.33] vs. [13.46–14.13] dB). With only 3 seeds, variance ratios are unreliable and are not claimed.",
        S_BODY,
    ))
    story.append(FrameBreak())
    t_s05 = [["Arm (Ep30, 3 seeds; sat%)", "PSNR±std", "SSIM / LPIPS / ΔE", "Seeds [s42,s123,s456]"]]
    for ak, al in [("IsupOnly", "No gate loss (0.0%)"), ("Unbounded", "Unbounded (94.0%)"), ("Bounded055", "Target-Ent. 0.55 (24.2%)"), ("Bounded080", "Target-Ent. 0.80 (0.0%)"), ("PerPixel055", "Per-Px 0.55 (0.03%)")]:
        de = e15n["summary"][ak]["0.05"]
        t_s05.append([al, f"{de['psnr']['mean']:.2f}±{de['psnr']['std']:.2f}", f"{de['ssim']['mean']:.4f} / {de['lpips']['mean']:.3f} / {de['de76']['mean']:.2f}", str(de["psnr"]["seeds"])])
    story.append(Paragraph("TABLE VI: All-5-Arm eval15 Snapshot at σ=0.05 (L_RST Ep30, 3 Seeds)", S_TCAP))
    story.append(ieee_tbl(t_s05, [1.06*inch, 0.56*inch, 0.88*inch, 0.94*inch], bold_rows=[4], fs=5.1, vpad=1.35))
    story.append(Paragraph("Target-Ent. 0.55 edges 0.80 on mean PSNR (14.15 vs. 14.12 dB) and LPIPS (1.042 vs. 1.044) with wider seed spread (±0.53 vs. ±0.21 dB) and 24.2% saturation. Per-Px 0.55 removes saturation (0.03%) but drops to 13.80±0.48 dB.", S_TNOTE))
    story.append(Paragraph(
        "<i>Interpretation.</i> Target-Ent. 0.80 gives a consistent low-saturation balance at σ=0.05–0.08 across the tested targets, though it does not beat Target-Ent. 0.55 on peak single-seed PSNR (14.74 dB, s123) and loses to No gate loss at σ=0.01 SSIM.",
        S_BODY,
    ))

    # ================== PAGE 6: TABLES VII, VIII, IX + FIG 6 (PG) + V.D ==================
    story.append(NextPageTemplate("P6"))
    story.append(PageBreak())
    story.extend(p6_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>D. HybridMIRNet &amp; Realistic Poisson-Gaussian Noise</i>", S_H2))
    story.append(Paragraph(
        "Tables VII–VIII report HybridMIRNet (32.56M, Ep20, s42) with <b>all three metrics and both pairwise directions</b>. Unbounded collapses 87.31% (<i>val35</i>) / 88.59% (<i>eval15</i>) of pixels; Target-Ent. 0.80 cuts saturation to 0.23% / 0.07%. On clean <i>val35</i>, No gate loss edges Target-Ent. 0.80 on SSIM/LPIPS (0.8464/0.2095 vs. 0.8448/0.2168). At σ=0.01, Target-Ent. 0.80 gains +0.25 dB PSNR over No gate loss (ns) while slightly trailing SSIM/LPIPS (ns). At σ=0.03–0.05, <b>Unbounded outperforms Target-Ent. 0.80 on all three metrics</b> (σ=0.05: +0.49 dB PSNR, +0.023 SSIM*, −0.081 LPIPS*).",
        S_BODY,
    ))
    story.append(FrameBreak())
    story.append(Paragraph("<i>Poisson-Gaussian Split (Table IX &amp; Fig. 6)</i>", S_H2))
    story.append(Paragraph(
        "Under heteroscedastic shot+read noise <i>y</i>=clip(Poisson(<i>x</i>/<i>a</i>)·<i>a</i>+N(0,<i>b</i>²),0,1): on <b>L_RST</b> (3 seeds), Target-Ent. 0.80 beats Unbounded on SSIM/LPIPS at all three regimes (PG-High: 15.07±0.03 vs. 14.66±0.30 dB, <i>p</i><sub>H</sub>=0.014*), while Target-Ent. 0.55 reaches 15.28±0.42 dB. On <b>HybridMIRNet</b> (s42), <b>PG-Low shows no reversal</b> (19.35 vs. 19.40 dB, ns); <b>PG-Med</b> reverses modestly (−0.25 dB PSNR ns, −0.012 SSIM*, +0.021 LPIPS*); and <b>PG-High</b> reverses strongly (−0.52 dB PSNR ns, −0.022 SSIM*, +0.058 LPIPS*). Because capacity, epochs, LR, batch, and seed count differ between L_RST and HybridMIRNet, this contrast cannot yet be attributed purely to Transformer vs. CNN architecture.",
        S_BODY,
    ))

    # ================== PAGE 7: FIG 7 (3-seed skip-ablated) + TABLE X + TABLE XI + V.E ==================
    story.append(NextPageTemplate("P7"))
    story.append(PageBreak())
    story.extend(p7_band)
    story.append(FrameBreak())

    story.append(Paragraph("<i>E. Skip-Ablated Intervention &amp; Architectural Controls</i>", S_H2))
    story.append(Paragraph(
        "Because Stage 4 computes <i>Î</i>=clamp(<i>I<sub>m</sub></i>+Δ<i>I</i>, 0, 1), forcing <i>W<sub>s</sub></i>=Raw (1,0,0) does <i>not</i> block backbone output <i>I<sub>m</sub></i>. Table X and Fig. 7 test both <i>I<sub>m</sub></i>-only (Δ<i>I</i>=0) and Δ<i>I</i>-only (<i>I<sub>m</sub></i>=0) across <b>all three L_RST seeds</b> and HybridMIRNet (s42) at σ=0.05. "
        "<b>Key finding 1 (skip dominates):</b> Removing <i>I<sub>m</sub></i> drops every model to <b>6.6–6.9 dB</b> regardless of gate choice, so forced-gate tests in this residual architecture cannot isolate branches; retraining without the <i>I<sub>m</sub></i> skip is required for causal isolation.",
        S_BODY,
    ))
    story.append(FrameBreak())
    story.append(Paragraph("<i>Key Finding 2 (Backbone Output) &amp; Table XI Controls</i>", S_H2))
    story.append(Paragraph(
        "On <b>HybridMIRNet</b> (s42), <i>I<sub>m</sub></i> alone (Δ<i>I</i>=0) already reaches <b>16.47 dB</b> under Unbounded versus 15.37 (Target-Ent. 0.80) and 15.03 (No gate loss)—accounting for most of the 16.63 vs. 16.24 dB gap under forced uniform gates. "
        "On <b>L_RST</b> (3 seeds), <i>I<sub>m</sub></i> alone is nearly identical across arms (12.12–12.15 dB), and single-branch spreads are <i>not</i> monotonic (No gate loss: 1.36 dB; Target-Ent. 0.80: 0.86 dB; Unbounded: 1.00 dB), with Target-Ent. 0.80 leading Unbounded under Learned, Uniform, and Raw. "
        "Finally, Table XI shows Full Hybrid ties Backbone-only on PSNR (+0.04 dB <i>val35</i>, ns; −0.03 dB <i>eval15</i>) and trails Curve-free on PSNR (20.99 vs. 21.23), while lowering <i>val35</i> LPIPS (0.275→0.225, <i>p</i><sub>H</sub>=8.15×10<sup>−10*</sup>) and beating Uniform/Concat fusion (+0.83/+1.04 dB <i>val35</i>).",
        S_BODY,
    ))

    # ================== PAGE 8: FIG 8 (gate visuals!) + DISC + CONC + REFS [1..26] ==================
    story.append(NextPageTemplate("P8"))
    story.append(PageBreak())
    story.extend(p8_band)
    story.append(FrameBreak())

    story.append(Paragraph("VI. DISCUSSION AND LIMITATIONS", S_H1))
    story.append(Paragraph(
        "<b>Summary &amp; Missing Controls.</b> Target-entropy regularization (<i>H</i><sub>t</sub>=0.80) eliminates near-one-hot saturation (94.0%→0.00% on L_RST; 87.3%→0.23% on HybridMIRNet) and produces smooth spatial blending (Fig. 8). However, it does not consistently beat leaving gates unregularized (0% saturation) on clean or mild-noise inputs, and it loses to Unbounded under strong noise on HybridMIRNet. "
        "Key limitations requiring additional compute: "
        "(1) <i>Unmatched weights &amp; missing controls:</i> Unbounded (<i>w</i><sub>gdiv</sub>=0.05) vs. Target-Ent. (0.08) needs a matched grid across {0.01, 0.05, 0.08}, marginal-balance-only, softmax temperature, entropy-maximization, and branch-dropout (ModDrop-style [12]) arms. "
        "(2) <i>Model-vs.-backbone confound:</i> L_RST and HybridMIRNet differ in capacity, epochs (30 vs. 20), LR, batch, and seed count (3 vs. 1); 3-seed matched recipes are needed before claiming architecture dependence. "
        "(3) <i>Statistical power:</i> 3 seeds yield noisy variance estimates; 5+ seeds with CIs are needed. "
        "(4) <i>Skip-free retraining:</i> isolating branches causally requires retraining without Stage-4's <i>I<sub>m</sub></i> skip. "
        "(5) <i>Real noise &amp; clean splits:</i> noise-augmented training, converged baselines, real noisy datasets (SID/LSRW), and clean internal <i>LOL-v2</i> splits (Table II) are needed. "
        "(6) <i>Architectural controls:</i> Table XI uses a 15-epoch initial recipe without gate/illumination regularization; rerunning with the final recipe is needed to justify curves and the full fusion block.",
        S_BODY,
    ))

    story.append(Paragraph("VII. CONCLUSION", S_H1))
    story.append(Paragraph(
        "A negative mutual-information regularizer pushes multi-stream fusion gates toward near-one-hot saturation, whereas a target-entropy penalty (<i>H</i><sub>t</sub>=0.80) removes saturation without matching the unregularized baseline uniformly on clean or mild-noise inputs. On L_RST (3 seeds), the penalty improves image-level scores over Unbounded under strong synthetic Gaussian and Poisson-Gaussian noise, with modest margins over No gate loss relative to seed variation. On HybridMIRNet (single seed), Unbounded performs better under heavy noise, with most of the gap already present in backbone output <i>I<sub>m</sub></i> prior to Stage-3 fusion. Matched weight sweeps, branch-dropout controls, skip-free retraining, and real-noisy benchmarks are required to determine when gate regularization provides net practical benefit.",
        S_BODY,
    ))

    story.append(Paragraph("ACKNOWLEDGMENT &amp; AI TOOL DISCLOSURE", S_H1))
    ai = "<b>Use of AI Tools.</b> <i>Google Gemini / Antigravity</i> assisted with prose editing, PDF/LaTeX formatting, and evaluation/plotting scripts. <i>Anthropic Claude</i> provided simulated peer-review critique of earlier drafts. All code, equations, runs, and claims were verified by the authors."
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
        '[9] G. Pereyra et al., "Regularizing neural networks by penalizing confident output distributions," <i>ICLR Workshop</i>, 2017.',
        '[10] W. Wang, D. Tran, and M. Feiszli, "What makes training multi-modal classification networks hard?" <i>CVPR</i>, pp. 12695–12705, 2020.',
        '[11] X. Peng et al., "Balanced multimodal learning via on-the-fly gradient modulation," <i>CVPR</i>, pp. 8228–8237, 2022.',
        '[12] N. Neverova et al., "ModDrop: Adaptive multi-modal gesture recognition," <i>IEEE TPAMI</i>, 38(8):1692–1706, 2016.',
        '[13] C. Wei et al., "Deep Retinex decomposition for low-light enhancement," <i>BMVC</i>, 2018.',
        '[14] Y. Zhang et al., "Kindling the darkness: A practical low-light image enhancer," <i>ACM MM</i>, 2019.',
        '[15] W. Wu et al., "URetinex-Net: Retinex-based deep unfolding network," <i>CVPR</i>, 2022.',
        '[16] C. Guo et al., "Zero-reference deep curve estimation for low-light image enhancement," <i>CVPR</i>, 2020.',
        '[17] C. Li et al., "Learning to enhance low-light image via zero-reference deep curve estimation," <i>IEEE TPAMI</i>, 44(8):4225–4238, 2022.',
        '[18] S. W. Zamir et al., "Learning enriched features for fast image restoration and enhancement," <i>IEEE TPAMI</i>, 45(2):1934–1948, 2023.',
        '[19] X. Xu et al., "SNR-aware low-light image enhancement," <i>CVPR</i>, 2022.',
        '[20] Y. Cai et al., "Retinexformer: One-stage Retinex-based Transformer," <i>ICCV</i>, 2023.',
        '[21] J. Bai et al., "RetinexMamba: Retinex-based Mamba for low-light enhancement," <i>arXiv:2405.03349</i>, 2024.',
        '[22] Q. Yan et al., "HVI: A new color space for low-light image enhancement," <i>CVPR</i>, 2025.',
        '[23] D. Feijoo et al., "DarkIR: Robust low-light image restoration," <i>CVPR</i>, 2025.',
        '[24] T. Zhang et al., "CWNet: Causal wavelet network for low-light image enhancement," <i>ICCV</i>, 2025.',
        '[25] Y. Jiang et al., "EnlightenGAN: Deep light enhancement without paired supervision," <i>IEEE TIP</i>, 30:2340–2349, 2021.',
        '[26] J. Hou et al., "Global structure-aware diffusion process for low-light enhancement," <i>NeurIPS</i>, 2023.',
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
