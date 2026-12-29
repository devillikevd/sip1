"""Build Paper_Focused_IEEE_supp.pdf: 3-Page Clean Supplementary Material.

Contains full reproducibility & verification tables moved out of the 6-page main paper:
- Table S1: Complete 15-run per-seed breakdown (uniform final Epoch 30 + sigma=0.05 seeds)
- Table S2: Complete 20-test L_RST Holm-Bonferroni Wilcoxon (eval15 n=15 & pooled n=50)
- Table S3: Complete 24-test HybridMIRNet 32.56M Holm-Bonferroni (eval15 n=15 & n=50)
- Table S4: LOL-v2 Syn gate-saturation audit + post-hoc 10ep L_btgd A/B
- Table S5: Controlled 15-ep 3-seed architectural ablations (B-G) + Fig. S1
- Table S6: Exact reproducible architecture & training specs (incl. w_gdiv weights)
- Table S7: Exact 8.4M-px pixel-entropy bins & sigma=0.05 ws_mean branch-mass shifts
- Sec. S-A: Causal branch-knockout ablation (val35, s42)
- Fig. S2 : Qualitative zoomed comparisons (eval15 #146, #780; strict-14 #00705)
"""
import argparse
import hashlib
import json
import os

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab.rl_config as _rlc
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    KeepTogether,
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
_rlc.canvas_basefontname = "Times-Roman"

PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 0.56 * inch
MARGIN_T = 0.56 * inch
MARGIN_B = 0.56 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R
FULL_H = PAGE_H - MARGIN_T - MARGIN_B

NAVY = colors.HexColor("#0F294A")
SLATE = colors.HexColor("#F1F5F9")
ZEBRA = colors.HexColor("#F8FAFC")
INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#475569")

S_TITLE = ParagraphStyle("STitle", fontName="Times-Bold", fontSize=12.8, leading=15.0, alignment=TA_CENTER, textColor=NAVY, spaceAfter=2)
S_SUB = ParagraphStyle("SSub", fontName="Times-Italic", fontSize=8.0, leading=9.6, alignment=TA_CENTER, textColor=MUTED, spaceAfter=5)
S_H = ParagraphStyle("SH", fontName="Times-Bold", fontSize=8.8, leading=10.5, alignment=TA_LEFT, textColor=NAVY, spaceBefore=4.5, spaceAfter=2.0, keepWithNext=True)
S_TCAP = ParagraphStyle("STCap", fontName="Times-Bold", fontSize=7.3, leading=8.8, alignment=TA_CENTER, textColor=NAVY, spaceBefore=2.5, spaceAfter=1.4, keepWithNext=True)
S_BODY = ParagraphStyle("SBody", fontName="Times-Roman", fontSize=7.6, leading=9.1, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=2.2)
S_NOTE = ParagraphStyle("SNote", fontName="Times-Italic", fontSize=6.4, leading=7.7, alignment=TA_LEFT, textColor=MUTED, spaceBefore=1.2, spaceAfter=2.4)
S_FCAP = ParagraphStyle("SFCap", fontName="Times-Roman", fontSize=7.1, leading=8.5, alignment=TA_JUSTIFY, textColor=INK, spaceBefore=1.6, spaceAfter=2.0)


def _sym(t: str) -> str:
    for ch in ("∈", "□", "⇒", "≥", "≤"):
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
    key = hashlib.md5(f"supp:{rel_path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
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


def tbl(data, widths, bold_rows=None, fs=5.8, vpad=1.2, align_cols=None):
    bold_rows = set(bold_rows or [])
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [
        ("BACKGROUND", (0, 0), (-1, 0), SLATE),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), fs),
        ("LEADING", (0, 0), (-1, 0), fs + 1.3),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, NAVY),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 1), (-1, -1), fs),
        ("LEADING", (0, 1), (-1, -1), fs + 1.2),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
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


def load_j(rel):
    return json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def build(out_name="Paper_Focused_IEEE_supp.pdf", double_blind=False):
    out_path = os.path.join(ROOT, out_name)
    ep = load_j("Results/uniform_ep30_and_eval15_noise.json")
    mn_old = load_j("Results/btgd_multinoise_n50_wilcoxon.json")
    hm_n50 = load_j("Results/hmir_32m_noise_n50_wilcoxon.json")
    sab = load_j("Results/lrst_lolv2syn_btgd_ab.json")
    bins = load_j("Results/gate_bimodal_entropy_bins.json")
    syn = load_j("Results/lolv2syn_multiseed_1x_audit.json")

    frame = Frame(MARGIN_L, MARGIN_B, CONTENT_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="full")
    doc = BaseDocTemplate(
        out_path, pagesize=A4,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title="Supplementary Material: Diagnosing and Fixing Illumination-Map and Fusion-Gate Collapse",
        author="" if double_blind else "Vyom Dubey, Vijendra, and Gautam",
        creator="", producer="" if double_blind else "ReportLab",
    )
    doc.addPageTemplates([PageTemplate("S", [frame])])
    story = []

    # ---- PAGE 1: Title + Table S1 (15ep uniform Ep30) + Table S2 (L_RST 20-test eval15 & n=50) ----
    story.append(Paragraph("Supplementary Material: Diagnosing and Fixing Illumination-Map and<br/>Fusion-Gate Collapse in Multi-Stream Low-Light Image Enhancement", S_TITLE))
    story.append(Paragraph("Anonymous Authors — Double-Blind Review" if double_blind else "Vyom Dubey, Vijendra, and Gautam | IIIT Sonepat, Haryana, India", S_SUB))

    story.append(Paragraph("TABLE S1: Complete Per-Seed Breakdown of All 15 L_RST Runs at Uniform Final Epoch 30 (ep=29, 128×128)", S_TCAP))
    s1 = [["Arm / Seed", "val35 P / S / L", "eval15 P / S / L", "H (v35)", "max>0.95 (v35)", "L_std", "e15 σ=0.05 P"]]
    arm_labels = [("IsupOnly", "IsupOnly"), ("Unbounded", "Unbnd. L_gdiv"), ("Bounded055", "Mean 0.55"), ("Bounded080", "Mean 0.80"), ("PerPixel055", "Per-Px 0.55")]
    bold_s1 = []
    for ak, al in arm_labels:
        seeds_n = ep["lrst_ep30_eval15_noise"]["summary"][ak]["0.05"]["psnr"]["seeds"]
        for r, sp05 in zip(ep["lrst_ep30_clean"][ak]["per_seed"], seeds_n):
            rv, re_ = r["val35"], r["eval15"]
            if ak == "Bounded080":
                bold_s1.append(len(s1))
            s1.append([
                f"{al} (s{r['seed']})",
                f"{rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f}",
                f"{re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f}",
                f"{rv['pixel_ent']:.3f}", f"{rv['pct_max_gt_095']:.2f}%", f"{rv['L_std']:.4f}", f"{sp05:.2f}",
            ])
    story.append(tbl(s1, [1.26*inch, 1.46*inch, 1.46*inch, 0.68*inch, 0.84*inch, 0.64*inch, 0.80*inch], bold_rows=bold_s1, fs=5.75, vpad=1.25))
    story.append(Paragraph("Every checkpoint above is the exact final Epoch 30 (latest_checkpoint.pth, ep=29); no mixed peak-PSNR selection is applied. Gate weights: IsupOnly w_gdiv=0, Unbounded w_gdiv=0.05, Mean 0.55 / Mean 0.80 / Per-Px 0.55 w_gdiv=0.08 (all share w_isup=0.5, w_iaux=0.2).", S_NOTE))

    story.append(Spacer(1, 5))
    story.append(Paragraph("TABLE S2: Complete 20-Test Holm-Bonferroni Wilcoxon Results on L_RST (Uniform Epoch 30: eval15 n=15 vs. Pooled n=50)", S_TCAP))
    t15 = {t["test"]: t for t in ep["lrst_ep30_eval15_noise"]["wilcoxon_holm_20"]}
    t50 = {t["test"]: t for t in ep["lrst_ep30_n50_noise"]["wilcoxon_holm_20"]}
    s2 = [["Test (Mean 0.80 vs. Ref.)", "eval15 Δ (wins, p_H)", "e15 sig", "n=50 Δ (wins, p_H)", "n50 sig"]]
    for t in ep["lrst_ep30_n50_noise"]["wilcoxon_holm_20"]:
        k = t["test"]
        a = t15[k]
        lbl = k.replace("B080 vs ", "").replace("s=", "σ=")
        s2.append([
            lbl,
            f"{a['diff']:+.4f} ({a['wins']}, {_fmt_p(a['p_holm'])})" if "SSIM" in k else f"{a['diff']:+.3f} ({a['wins']}, {_fmt_p(a['p_holm'])})",
            "*" if a["sig_005"] else "ns",
            f"{t['diff']:+.4f} ({t['wins']}, {_fmt_p(t['p_holm'])})" if "SSIM" in k else f"{t['diff']:+.3f} ({t['wins']}, {_fmt_p(t['p_holm'])})",
            "*" if t["sig_005"] else "ns",
        ])
    story.append(tbl(s2, [1.74*inch, 2.08*inch, 0.52*inch, 2.28*inch, 0.52*inch], fs=5.55, vpad=1.08))
    story.append(Paragraph("Note on statistical unit: all p_H values above are two-sided Wilcoxon signed-rank tests paired across images (after averaging the 3 training seeds per image), NOT tests across independent training seeds (n=3). Individual per-seed σ=0.05 PSNRs appear in Table S1.", S_NOTE))

    story.append(Spacer(1, 5))
    story.append(Paragraph("TABLE S3: Complete 24-Test Holm-Bonferroni Wilcoxon Results on HybridMIRNet 32.56M (Epoch 20, s42: eval15 n=15 vs. n=50)", S_TCAP))
    ht15 = {t["test"].replace("PSNR", "PSNR").replace("SSIM", "SSIM").replace("LPIPS", "LPIPS"): t for t in ep["hmir_eval15_noise"]["wilcoxon_holm_24"]}
    s3 = [["Test (B080 vs. Ref.)", "eval15 Δ (wins, p_H)", "e15 sig", "n=50 Δ (wins, p_H)", "n50 sig"]]
    for t in hm_n50["wilcoxon_holm"]:
        k = t["test"]
        k15 = k.replace("s=0.0 ", "s=0.0 ").upper()
        # match case-insensitively
        a = next(v for kk, v in ht15.items() if kk.lower() == k.lower())
        s3.append([
            k.replace("HMIR_", "").replace("s=", "σ="),
            f"{a['diff']:+.4f} ({a['wins']}, {_fmt_p(a['p_holm'])})",
            "*" if a["sig_005"] else "ns",
            f"{t['diff']:+.4f} ({t['wins']}, {_fmt_p(t['p_holm'])})",
            "*" if t["sig_005"] else "ns",
        ])
    story.append(tbl(s3, [1.80*inch, 2.04*inch, 0.52*inch, 2.26*inch, 0.52*inch], fs=5.35, vpad=0.95))

    # ---- PAGE 2: Table S4 (Syn A/B) + Table S5 (Arch Ablations) + Fig. S1 + Table S6 (Specs) + Table S7 (Entropy bins) + Knockout ----
    story.append(PageBreak())
    sa = mn_old["lolv2_syn_gate_audit"]
    s_l = syn["models_1x"]
    story.append(Paragraph("TABLE S4: LOL-v2 Synthetic Gate-Saturation Audit & Post-Hoc L_btgd Fine-Tuning A/B (n=100, 1×)", S_TCAP))
    s4 = [
        ["LOL-v2 Syn Model (n=100, 1×)", "Clean P / S / L", "Gauss σ=0.05 P / S", "H (/1.099)", "H_μ", "max>0.95", "L_std"],
        ["s42 EMA (384², w_gdiv=0.005)", f"{s_l['s42_ema']['standard']['psnr']:.2f} / {s_l['s42_ema']['standard']['ssim']:.4f} / {s_l['s42_ema']['standard']['lpips']:.4f}", "—", f"{sa['s42_ema']['pixel_ent']:.4f}", f"{sa['s42_ema']['mean_branch_ent']:.4f}", f"{sa['s42_ema']['pct_max_gt_095']:.2f}%", f"{sa['s42_ema']['L_std']:.3f}"],
        ["s123 EMA (384², w_gdiv=0.005)", f"{s_l['s123_ema']['standard']['psnr']:.2f} / {s_l['s123_ema']['standard']['ssim']:.4f} / {s_l['s123_ema']['standard']['lpips']:.4f}", "—", f"{sa['s123_ema']['pixel_ent']:.4f}", f"{sa['s123_ema']['mean_branch_ent']:.4f}", f"{sa['s123_ema']['pct_max_gt_095']:.2f}%", f"{sa['s123_ema']['L_std']:.3f}"],
        ["s456 EMA (384², w_gdiv=0.005)", f"{s_l['s456_ema']['standard']['psnr']:.2f} / {s_l['s456_ema']['standard']['ssim']:.4f} / {s_l['s456_ema']['standard']['lpips']:.4f}", "—", "0.0059", "1.0958", "98.95%", "0.262"],
        ["A/B Ctrl: w_gdiv=0.005 (10ep, 256²)", f"{sab['Ctrl_wgdiv_0005']['clean_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['ssim']:.4f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['lpips']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gauss005_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_0005']['gauss005_1x']['ssim']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['pixel_ent']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['mean_branch_ent']:.4f}", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['pct_max_gt_095']:.2f}%", f"{sab['Ctrl_wgdiv_0005']['gate_audit']['L_std']:.3f}"],
        ["A/B Treat: L_btgd 0.80 (10ep, ep10)", f"{sab['Treat_Lbtgd_080_ep10']['clean_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['ssim']:.4f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['lpips']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['ssim']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pixel_ent']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['mean_branch_ent']:.4f}", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pct_max_gt_095']:.2f}%", f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['L_std']:.3f}"],
    ]
    story.append(tbl(s4, [1.86*inch, 1.38*inch, 1.04*inch, 0.66*inch, 0.60*inch, 0.90*inch, 0.70*inch], bold_rows=[5], fs=5.8, vpad=1.35))
    story.append(Paragraph("This single 10-epoch post-hoc probe (lr=2×10⁻⁵ starting from a 98.96%-saturated checkpoint) doubles H (0.0058→0.0123) and trims saturation modestly (98.96%→97.80%), suggesting gentle post-hoc fine-tuning does not substantially reverse hardened gates. Stronger or longer post-hoc schedules were not tested.", S_NOTE))

    story.append(Spacer(1, 4))
    story.append(Paragraph("TABLE S5: Controlled 15-Epoch Three-Seed Architectural Ablations (Pre-CF Baseline; Holm-Bonferroni)", S_TCAP))
    s5 = [
        ["Config (15ep @ 128, 3 seeds: 42/123/456)", "val35 (P / S / L)", "eval15 (P / S / L)", "Seed Spread", "vs. D (val35 LPIPS p_H)"],
        ["B: MIRNet backbone only", "20.96 / 0.832 / 0.275", "19.26 / 0.780 / 0.288", "—", "8.15×10⁻¹⁰ * (34/35)"],
        ["C: Sequential (no AFF)", "20.37 / 0.822 / 0.250", "19.18 / 0.781 / 0.261", "2.19 dB range", "unstable baseline"],
        ["D: Full Hybrid (with AFF)", "20.99 / 0.836 / 0.225", "19.23 / 0.789 / 0.244", "—", "— (reference)"],
        ["E: Curve-free + AFF", "21.23 / 0.837 / 0.234", "19.30 / 0.788 / 0.249", "±0.14 dB std", "1.27×10⁻³ * (26/35)"],
        ["F: Uniform 1/3 Avg. fusion", "20.16 / 0.829 / 0.230", "18.60 / 0.784 / 0.251", "±0.56 dB std", "1.64×10⁻⁴ * (29/35)"],
        ["G: 1×1 Concat fusion", "19.95 / 0.826 / 0.237", "18.70 / 0.783 / 0.255", "±0.64 dB std", "1.15×10⁻⁸ * (34/35)"],
    ]
    story.append(tbl(s5, [1.96*inch, 1.24*inch, 1.24*inch, 0.96*inch, 1.74*inch], bold_rows=[3], fs=5.9, vpad=1.3))
    story.append(Paragraph("Two-sided Holm-Bonferroni p_H on 3-seed image-averaged n=35 val35 pairs: D vs. B PSNR +0.04 dB (p_H=0.942, ns); D beats F/G PSNR by +0.83/+1.04 dB (F: 27/35, p_H=1.04×10⁻⁴*; G: 31/35, p_H=1.92×10⁻⁶*).", S_NOTE))
    story.append(Spacer(1, 3))
    story.append(fig_box("paper_figures/focused/fig11_ablation_clean.png", "Fig. S1. Controlled 15-epoch three-seed ablations (B–G): (a) PSNR and (b) LPIPS on val35 and eval15. Overlap-affected LOL-v2 Real bars are excluded.", CONTENT_W, 2.15*inch))

    story.append(Spacer(1, 4))
    story.append(Paragraph("TABLE S6: Exact Reproducible Architecture Specifications & Training Recipes", S_TCAP))
    s6 = [
        ["Component", "Dataset / Split", "Resolution / Schedule", "Optimizer / Weights"],
        ["L_RST Backbone", "—", "3-scale Restormer U-Net; dim=48; blocks (2,3,4); heads (2,4,8)", "2,892,427 params; 42.75 GMACs @256²"],
        ["LOL-v1 Pretrain", "450 tr / 35 val35", "128→256² (180+120ep)", "Charb+SSIM, w_color=0, w_gdiv=0.005"],
        ["LOL-v2 Syn FT", "850/50 (val50)", "256² 250+10ep@2e-5; 384² DDP (109/65/65ep)", "lr=5e-5, EMA=0.995, w_isup=0.1, w_iaux=0.05, w_gdiv=0.005"],
        ["L_RST Gate Abl.", "450 tr / 35 val35", "128², bs=4×2, 30ep (eval uniform Ep30), 3 seeds", "lr=3e-4, L1+0.25SSIM+0.10Col+0.05Sm, w_isup=0.5, w_iaux=0.2; w_gdiv=0/0.05/0.08"],
        ["HMIR 32M Check", "450 tr / 35 val35", "128², bs=2×4, grad-ckpt, 20ep (best==Ep20), s42", "lr=2e-4, L1+0.25SSIM+0.10Col+0.05Sm, w_isup=0.5, w_iaux=0.2; w_gdiv=0/0.05/0.08"],
    ]
    story.append(tbl(s6, [0.96*inch, 0.92*inch, 2.16*inch, 3.10*inch], fs=5.55, vpad=1.35, align_cols={1: "LEFT", 2: "LEFT", 3: "LEFT"}))

    story.append(Spacer(1, 4))
    story.append(Paragraph("TABLE S7: Empirical Pixel-Entropy Bins (val35, 8.4M px) & σ=0.05 Branch-Mass Shifts [Raw, Backbone, Illum]", S_TCAP))
    s7 = [["Model (Clean val35)", "H<0.05", "H<0.23", "[0.55,0.80)", "H≥1.00", "max>0.95", "ws_mean Clean → σ=0.05"]]
    for ak, lbl, sh in [
        ("IsupOnly", "L_RST IsupOnly (3s, Ep30)", bins["lrst_s42_noise005_shift"]["IsupOnly"]["ws_mean"]),
        ("Unbounded", "L_RST Unbounded (3s, Ep30)", bins["lrst_s42_noise005_shift"]["Unbounded"]["ws_mean"]),
        ("Mean055", "L_RST Mean 0.55 (3s, Ep30)", None),
        ("Mean080", "L_RST Mean 0.80 (3s, Ep30)", bins["lrst_s42_noise005_shift"]["Mean080"]["ws_mean"]),
        ("PerPixel055", "L_RST Per-Px 0.55 (3s, Ep30)", None),
    ]:
        b = bins["lrst_val35_3seed_ep30"][ak]
        wc = "[" + ",".join(f"{x:.2f}" for x in b["ws_mean"]) + "]"
        wn = "→[" + ",".join(f"{x:.2f}" for x in sh) + "]" if sh else " (not run)"
        s7.append([lbl, f"{b['pct_H_lt_005']:.1f}%", f"{b['pct_H_lt_023']:.1f}%", f"{b['pct_H_055_080']:.1f}%", f"{b['pct_H_ge_100']:.1f}%", f"{b['pct_max_gt_095']:.2f}%", wc + wn])
    for ak, lbl in [("HMIR_IsupOnly", "HMIR IsupOnly (s42)"), ("HMIR_Unbounded", "HMIR Unbounded (s42)"), ("HMIR_Bounded080", "HMIR Mean 0.80 (s42)")]:
        b = bins["hmir_val35_s42"][ak]
        sh = bins["hmir_s42_noise005_shift"][ak]["ws_mean"]
        wc = "[" + ",".join(f"{x:.2f}" for x in b["ws_mean"]) + "]"
        wn = "→[" + ",".join(f"{x:.2f}" for x in sh) + "]"
        s7.append([lbl, f"{b['pct_H_lt_005']:.1f}%", f"{b['pct_H_lt_023']:.1f}%", f"{b['pct_H_055_080']:.1f}%", f"{b['pct_H_ge_100']:.1f}%", f"{b['pct_max_gt_095']:.2f}%", wc + wn])
    story.append(tbl(s7, [1.38*inch, 0.58*inch, 0.58*inch, 0.72*inch, 0.58*inch, 0.68*inch, 2.62*inch], fs=5.7, vpad=1.25))

    ko = mn_old["branch_knockout_val35_s42"]
    story.append(Paragraph("S-A. Causal Branch-Knockout Check (val35, s42)", S_H))
    story.append(Paragraph(
        f"Zeroing one AFF input stream at inference confirms that the backbone stream dominates restoration across all three regimes "
        f"(ΔPSNR: IsupOnly {ko['IsupOnly_s42']['delta_psnr']['backbone']:+.2f} dB, Unbounded {ko['Unbounded_s42']['delta_psnr']['backbone']:+.2f} dB, "
        f"L_btgd 0.80 {ko['Bounded080_s42']['delta_psnr']['backbone']:+.2f} dB). Zeroing the raw branch slightly raises PSNR under L_btgd 0.80 "
        f"({ko['Bounded080_s42']['delta_psnr']['raw']:+.3f} dB vs. {ko['Unbounded_s42']['delta_psnr']['raw']:+.3f} Unbounded and "
        f"{ko['IsupOnly_s42']['delta_psnr']['raw']:+.3f} IsupOnly), while zeroing illumination changes PSNR by "
        f"{ko['IsupOnly_s42']['delta_psnr']['illum']:+.3f} / {ko['Unbounded_s42']['delta_psnr']['illum']:+.3f} / {ko['Bounded080_s42']['delta_psnr']['illum']:+.3f} dB.",
        S_BODY,
    ))

    # ---- PAGE 3: Qualitative Fig. S2 ----
    story.append(PageBreak())
    story.append(Paragraph("S-B. Qualitative Comparisons (Zero-Overlap & LOL eval15)", S_H))
    story.append(fig_box(
        "paper_figures/focused/fig05_qualitative_clean.png",
        "Fig. S2. Zoomed qualitative comparisons on LOL eval15 (#146, #780) and zero-overlap LOL-v2 strict-14 (#00705): Raw Input, HybridMIRNet (32.56M), L_RST (2.89M), official Retinexformer (LOL-v1), and reference Ground Truth.",
        CONTENT_W, 4.2*inch,
    ))
    story.append(Spacer(1, 10))
    story.append(Paragraph("S-C. Note on Uniform Final-Epoch Entropy Ranges", S_H))
    story.append(Paragraph(
        "All 15 controlled L_RST runs in the main paper and Table S1 report exact final Epoch 30 (ep=29) checkpoints, removing the earlier mixed selection rule where seed 456 of Mean 0.80 used Epoch 30 while the remaining 14 runs used peak-val35 checkpoints. "
        "Note that the earlier mixed-selection draft had H = 0.030–0.038 for Unbounded and H = 1.059–1.095 for IsupOnly (matching Table III of that draft); all ranges in the revised main paper are computed directly from Results/uniform_ep30_and_eval15_noise.json.",
        S_BODY,
    ))

    doc.build(story)
    print(f"Built {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | pages={doc.page} | double_blind={double_blind}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Paper_Focused_IEEE_supp.pdf")
    ap.add_argument("--double-blind", action="store_true")
    args = ap.parse_args()
    build(args.out, args.double_blind)

