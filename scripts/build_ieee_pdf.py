"""Builds HybridMIRNet_IEEE_Paper.pdf using ReportLab with automatic IEEE top-float scheduling.

Reads freshly plagiarism-audited prose, captions, and Algorithm 1 from
scripts/ieee_paper_content_v2.py and verified per-image statistics from
experiments/eval_results/verified_paper_stats.json.
"""
import json
import os
import statistics
import sys

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    ActionFlowable,
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    FrameBreak,
    Image as RLImage,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ieee_paper_content_v2 as ipc

OUT_PDF = os.path.join(ROOT, "HybridMIRNet_IEEE_Paper.pdf")
STATS_JSON = os.path.join(ROOT, "experiments", "eval_results", "verified_paper_stats.json")

PAGE_W, PAGE_H = A4
MARGIN_X = 0.50 * inch
MARGIN_Y = 0.54 * inch
GUTTER = 0.18 * inch
CONTENT_W = PAGE_W - 2 * MARGIN_X
COL_W = (CONTENT_W - GUTTER) / 2.0
FULL_H = PAGE_H - 2 * MARGIN_Y
HEADER_H = 1.18 * inch

NAVY = colors.HexColor("#0F294A")
SLATE_BG = colors.HexColor("#F1F5F9")
ZEBRA_BG = colors.HexColor("#F8FAFC")
BORDER_GRAY = colors.HexColor("#CBD5E1")
DARK_INK = colors.HexColor("#111827")
MUTED_INK = colors.HexColor("#475569")

# Typography tuned cleanly to classic IEEE two-column density
s_title = ParagraphStyle(
    "Title",
    fontName="Times-Bold",
    fontSize=16.0,
    leading=19.0,
    alignment=TA_CENTER,
    textColor=DARK_INK,
    spaceAfter=4,
)
s_author = ParagraphStyle(
    "Author",
    fontName="Times-Roman",
    fontSize=10.2,
    leading=12.2,
    alignment=TA_CENTER,
    textColor=DARK_INK,
    spaceAfter=2,
)
s_aff = ParagraphStyle(
    "Aff",
    fontName="Times-Italic",
    fontSize=8.4,
    leading=10.4,
    alignment=TA_CENTER,
    textColor=MUTED_INK,
    spaceAfter=4,
)
s_abs = ParagraphStyle(
    "Abs",
    fontName="Times-Roman",
    fontSize=8.7,
    leading=10.5,
    alignment=TA_JUSTIFY,
    textColor=DARK_INK,
    spaceAfter=5,
)
s_h1 = ParagraphStyle(
    "H1",
    fontName="Times-Bold",
    fontSize=10.2,
    leading=12.2,
    alignment=TA_CENTER,
    textColor=NAVY,
    spaceBefore=8,
    spaceAfter=4,
)
s_h2 = ParagraphStyle(
    "H2",
    fontName="Times-BoldItalic",
    fontSize=9.4,
    leading=11.4,
    alignment=TA_LEFT,
    textColor=DARK_INK,
    spaceBefore=6,
    spaceAfter=3,
)
s_body = ParagraphStyle(
    "Body",
    fontName="Times-Roman",
    fontSize=9.5,
    leading=11.75,
    alignment=TA_JUSTIFY,
    textColor=DARK_INK,
    spaceAfter=3.6,
)
s_cap = ParagraphStyle(
    "Cap",
    fontName="Times-Roman",
    fontSize=8.0,
    leading=9.9,
    alignment=TA_JUSTIFY,
    textColor=DARK_INK,
    spaceBefore=2.5,
    spaceAfter=3.5,
)
s_cap_wide = ParagraphStyle(
    "CapWide",
    fontName="Times-Roman",
    fontSize=8.2,
    leading=10.1,
    alignment=TA_JUSTIFY,
    textColor=DARK_INK,
    spaceBefore=3,
    spaceAfter=2.5,
)
s_tbl_cap = ParagraphStyle(
    "TblCap",
    fontName="Times-Bold",
    fontSize=8.1,
    leading=10.0,
    alignment=TA_CENTER,
    textColor=NAVY,
    spaceBefore=4.5,
    spaceAfter=2.5,
    keepWithNext=True,
)
s_tbl_note = ParagraphStyle(
    "TblNote",
    fontName="Times-Italic",
    fontSize=7.2,
    leading=8.8,
    alignment=TA_LEFT,
    textColor=MUTED_INK,
    spaceBefore=2.5,
    spaceAfter=4.5,
)
s_eqnum = ParagraphStyle(
    "EqNum",
    fontName="Times-Roman",
    fontSize=9.2,
    leading=10.8,
    alignment=TA_RIGHT,
    textColor=DARK_INK,
)
s_alg_hdr = ParagraphStyle(
    "AlgHdr",
    fontName="Times-Bold",
    fontSize=8.0,
    leading=9.8,
    alignment=TA_LEFT,
    textColor=NAVY,
)
s_alg_line = ParagraphStyle(
    "AlgLine",
    fontName="Times-Roman",
    fontSize=7.85,
    leading=10.8,
    alignment=TA_LEFT,
    textColor=DARK_INK,
    leftIndent=4,
    firstLineIndent=-4,
)
s_ref = ParagraphStyle(
    "Ref",
    fontName="Times-Roman",
    fontSize=8.35,
    leading=10.6,
    alignment=TA_JUSTIFY,
    textColor=DARK_INK,
    leftIndent=14,
    firstLineIndent=-14,
    spaceAfter=2.9,
)


def fig_image(rel_path: str, width: float = COL_W, max_h: float | None = None) -> RLImage:
    path = os.path.join(ROOT, rel_path)
    with PILImage.open(path) as im:
        iw, ih = im.size
    height = width * (ih / iw)
    if max_h is not None and height > max_h:
        height = max_h
        width = height * (iw / ih)
    img = RLImage(path, width=width, height=height)
    img.hAlign = "CENTER"
    return img


def fig_block(rel_path: str, caption: str, width: float = COL_W, max_h: float | None = None, wide: bool = False) -> KeepTogether:
    st = s_cap_wide if wide else s_cap
    return KeepTogether([
        fig_image(rel_path, width=width, max_h=max_h),
        Paragraph(caption, st),
    ])


def eq_box(eq_idx: int) -> KeepTogether:
    """Render pre-typeset opaque equation PNG at uniform x-height with right-aligned equation number."""
    path = os.path.join(ROOT, "paper_figures", "equations", f"eq_{eq_idx:02d}.png")
    with PILImage.open(path) as im:
        iw, ih = im.size
    # Uniform height = 0.285 in at 360 DPI opaque white bg; cap width at 3.07 in
    target_h = 0.285 * inch
    target_w = target_h * (iw / ih)
    max_w = COL_W - 0.42 * inch
    if target_w > max_w:
        target_w = max_w
        target_h = target_w * (ih / iw)
    img = RLImage(path, width=target_w, height=target_h)
    img.hAlign = "CENTER"
    tbl = Table(
        [[img, Paragraph(f"({eq_idx})", s_eqnum)]],
        colWidths=[COL_W - 0.38 * inch, 0.38 * inch],
    )
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
    ]))
    return KeepTogether([Spacer(1, 2.0), tbl, Spacer(1, 3.0)])


def add_heading(story: list, text: str, style: ParagraphStyle, min_space: float = 46.0):
    """Avoid orphan headings without trapping whole long paragraphs inside keepWithNext."""
    story.append(CondPageBreak(min_space))
    story.append(Paragraph(text, style))


def ieee_table(
    data: list[list[str]],
    col_widths: list[float],
    bold_last_row: bool = False,
    bold_rows: list[int] | None = None,
    font_size: float = 7.1,
    vpad: float = 2.6,
    align_left_cols: set[int] | None = None,
) -> Table:
    align_left = align_left_cols if align_left_cols is not None else {0}
    t = Table(data, colWidths=col_widths, repeatRows=1)
    styles = [
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), font_size),
        ("LEADING", (0, 0), (-1, 0), font_size + 1.6),
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 1), (-1, -1), font_size),
        ("LEADING", (0, 1), (-1, -1), font_size + 1.5),
        ("TEXTCOLOR", (0, 1), (-1, -1), DARK_INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
        ("TOPPADDING", (0, 0), (-1, -1), vpad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), vpad),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.75, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, NAVY),
    ]
    for c in range(len(col_widths)):
        al = "LEFT" if c in align_left else "CENTER"
        styles.append(("ALIGN", (c, 0), (c, -1), al))
    for r in range(2, len(data), 2):
        styles.append(("BACKGROUND", (0, r), (-1, r), ZEBRA_BG))
    if bold_last_row and len(data) > 1:
        styles.append(("FONTNAME", (0, -1), (-1, -1), "Times-Bold"))
        styles.append(("LINEABOVE", (0, -1), (-1, -1), 0.55, BORDER_GRAY))
    if bold_rows:
        for r in bold_rows:
            styles.append(("FONTNAME", (0, r), (-1, r), "Times-Bold"))
    t.setStyle(TableStyle(styles))
    return t


def algorithm_box(title: str, lines: list[str]) -> KeepTogether:
    inner = [[Paragraph(title, s_alg_hdr)]]
    for ln in lines:
        inner.append([Paragraph(ln, s_alg_line)])
    tbl = Table(inner, colWidths=[COL_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_BG),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, BORDER_GRAY),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.55),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.55),
    ]))
    return KeepTogether([Spacer(1, 2), tbl, Spacer(1, 3)])


def draw_chrome(canvas, doc):
    canvas.saveState()
    if doc.page >= 2:
        y_hdr = PAGE_H - MARGIN_Y + 8
        canvas.setFont("Times-Roman", 7.6)
        canvas.setFillColor(MUTED_INK)
        canvas.drawString(
            MARGIN_X,
            y_hdr,
            "HYBRIDMIRNET: PROGRESSIVE ILLUMINATION CURVE CONDITIONING AND SPATIO-CHANNEL FUSION",
        )
        canvas.drawRightString(PAGE_W - MARGIN_X, y_hdr, f"Page {doc.page}")
        canvas.setStrokeColor(BORDER_GRAY)
        canvas.setLineWidth(0.55)
        canvas.line(MARGIN_X, y_hdr - 3.5, PAGE_W - MARGIN_X, y_hdr - 3.5)
    canvas.restoreState()


class _EnqueueFloat(ActionFlowable):
    """Queue a full-width top figure/table without forcing a premature page break."""

    def __init__(self, tpl_id: str, items: list):
        super().__init__(("enqueue_float", tpl_id, items))

    def apply(self, doc):
        _, tpl_id, items = self.action
        doc._float_queue.append((tpl_id, items))


class _FlushFloats(ActionFlowable):
    """Drain any remaining queued floats cleanly before terminal sections."""

    def __init__(self):
        super().__init__(("flush_floats",))

    def apply(self, doc):
        pass


class IEEEFloatDocTemplate(BaseDocTemplate):
    """BaseDocTemplate that schedules wide figures strictly into the top band of subsequent pages."""

    def __init__(self, filename, **kw):
        super().__init__(filename, **kw)
        self._float_queue: list[tuple[str, list]] = []
        self._pending_top_items: list = []
        self._flowables_ref: list = []
        self._tpl_heights: dict[str, float] = {}

    def build(self, flowables, filename=None, **kw):
        self._flowables_ref = flowables
        super().build(flowables, filename=filename, **kw)

    def handle_pageEnd(self):
        has_more = len(self._flowables_ref) > 0
        # If there are queued floats and remaining body flowables (even just references), schedule next top band
        if self._float_queue and has_more:
            tpl_id, items = self._float_queue.pop(0)
            self.handle_nextPageTemplate(tpl_id)
            self._pending_top_items = list(items) + [FrameBreak(), NextPageTemplate("TwoCol")]
        else:
            if self.pageTemplate.id != "TwoCol":
                self.handle_nextPageTemplate("TwoCol")
            self._pending_top_items = []
        super().handle_pageEnd()

    def handle_pageBegin(self):
        super().handle_pageBegin()
        if self._pending_top_items:
            self._flowables_ref[0:0] = self._pending_top_items
            self._pending_top_items = []

    def handle_flowable(self, flowables):
        if flowables and isinstance(flowables[0], _FlushFloats):
            del flowables[0]
            # Wait: only inject pending floats now if flowables still ends smoothly
            if self._float_queue:
                # Switch to the queued float's page immediately ONLY if we need it before references
                tpl_id, items = self._float_queue.pop(0)
                self.handle_nextPageTemplate(tpl_id)
                self._pending_top_items = list(items) + [FrameBreak(), NextPageTemplate("TwoCol")]
                flowables.insert(0, NextPageTemplate(tpl_id))
                # Do not force premature blank gaps if current frame still almost empty—just trigger FrameBreak cycle
                flowables[0:0] = [FrameBreak()] * max(1, len(self.pageTemplate.frames) - self.pageTemplate.frames.index(self.frame))
                return
        super().handle_flowable(flowables)


def make_top_template(
    doc: IEEEFloatDocTemplate,
    tpl_id: str,
    rel_paths: list[tuple[str, str, float | None]],
    gap_between: float = 5.0,
) -> tuple[str, list]:
    """Create a Top+TwoCol PageTemplate sized strictly to its image(s) + wrapped caption(s)."""
    items: list = []
    total_h = 0.0
    for idx, (rel_path, caption_html, max_h) in enumerate(rel_paths):
        if idx > 0:
            items.append(Spacer(1, gap_between))
            total_h += gap_between
        img = fig_image(rel_path, width=CONTENT_W, max_h=max_h)
        cap = Paragraph(caption_html, s_cap_wide)
        _, ch = cap.wrap(CONTENT_W, FULL_H)
        # Account for cap's spaceBefore (3) and spaceAfter (2)
        items.extend([img, cap])
        total_h += img.drawHeight + ch + 5.5

    band_h = total_h + 6.0
    bot_h = FULL_H - band_h - 6.0
    if bot_h < 1.2 * inch:
        raise ValueError(f"Top band {tpl_id} too tall ({band_h/inch:.2f} in), leaving only {bot_h/inch:.2f} in")

    f_top = Frame(
        MARGIN_X,
        PAGE_H - MARGIN_Y - band_h,
        CONTENT_W,
        band_h,
        id=f"{tpl_id}_top",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    f_l = Frame(
        MARGIN_X,
        MARGIN_Y,
        COL_W,
        bot_h,
        id=f"{tpl_id}_l",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    f_r = Frame(
        MARGIN_X + COL_W + GUTTER,
        MARGIN_Y,
        COL_W,
        bot_h,
        id=f"{tpl_id}_r",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id=tpl_id, frames=[f_top, f_l, f_r], onPage=draw_chrome)])
    doc._tpl_heights[tpl_id] = band_h / inch
    return tpl_id, items


def load_eval15_stats() -> tuple[list[dict], dict]:
    with open(STATS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = sorted(data["eval15_per_image"], key=lambda r: int(os.path.splitext(r["image"])[0]))
    return rows, data


def build_pdf():
    doc = IEEEFloatDocTemplate(
        OUT_PDF,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_Y,
        bottomMargin=MARGIN_Y,
    )

    f1_top = Frame(MARGIN_X, PAGE_H - MARGIN_Y - HEADER_H, CONTENT_W, HEADER_H, id="p1_h", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=2)
    col_h_p1 = PAGE_H - 2 * MARGIN_Y - HEADER_H - 4
    f1_l = Frame(MARGIN_X, MARGIN_Y, COL_W, col_h_p1, id="p1_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f1_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, col_h_p1, id="p1_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    f2_l = Frame(MARGIN_X, MARGIN_Y, COL_W, FULL_H, id="p2_l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f2_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, FULL_H, id="p2_r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=[f1_top, f1_l, f1_r], onPage=draw_chrome),
        PageTemplate(id="TwoCol", frames=[f2_l, f2_r], onPage=draw_chrome),
    ])

    FC = ipc.FIG_CAPTIONS
    TC = ipc.TABLE_CAPTIONS

    # Register exact-fit TopBand templates for all 17 figures cleanly
    t_f02, items_f02 = make_top_template(doc, "Top_F02", [("paper_figures/ieee_v2/fig02_arch_master.png", FC["Fig02"], 3.05 * inch)])
    t_f03, items_f03 = make_top_template(doc, "Top_F03", [("paper_figures/ieee_v2/fig03_submodules_verified.png", FC["Fig03"], 3.25 * inch)])
    t_f04, items_f04 = make_top_template(doc, "Top_F04", [("paper_figures/ieee_v2/fig03b_stage1_loss_macnet.png", FC["Fig04"], 3.12 * inch)])
    t_f05, items_f05 = make_top_template(doc, "Top_F05", [("paper_figures/ieee_v2/fig03c_mirnet_msrb_macnet.png", FC["Fig05"], 3.05 * inch)])
    t_f06_07, items_f06_07 = make_top_template(doc, "Top_F06_07", [
        ("paper_figures/ieee_v2/fig04_curve_jacobian_compute.png", FC["Fig06"], 2.75 * inch),
        ("paper_figures/ieee_v2/fig05_training_130ep_all.png", FC["Fig07"], 2.18 * inch),
    ], gap_between=4.0)
    t_f08_09, items_f08_09 = make_top_template(doc, "Top_F08_09", [
        ("paper_figures/ieee_v2/fig06_benchmark_and_perceptual.png", FC["Fig08"], 2.40 * inch),
        ("paper_figures/ieee_v2/fig10_per_scene_eval15.png", FC["Fig09"], 1.98 * inch),
    ], gap_between=4.0)
    t_f10, items_f10 = make_top_template(doc, "Top_F10", [("paper_figures/ieee_v2/fig07_lol_zoom_fixed.png", FC["Fig10"], 4.45 * inch)])
    t_f11, items_f11 = make_top_template(doc, "Top_F11", [("paper_figures/ieee_v2/fig7_dual_roi.jpg", FC["Fig11"], 3.38 * inch)])
    t_f12_13, items_f12_13 = make_top_template(doc, "Top_F12_13", [
        ("paper_figures/ieee_v2/fig08_luminance_decomp.png", FC["Fig12"], 2.65 * inch),
        ("paper_figures/ieee_v2/fig10_ablation_hist.jpg", FC["Fig13"], 3.22 * inch),
    ], gap_between=5.0)
    t_f14_15, items_f14_15 = make_top_template(doc, "Top_F14_15", [
        ("paper_figures/ieee_v2/fig09_heatmaps_contrast.png", FC["Fig14"], 3.12 * inch),
        ("paper_figures/ieee_v2/fig11_ablation_dual_split.png", FC["Fig15"], 2.30 * inch),
    ], gap_between=5.0)
    t_f16_17, items_f16_17 = make_top_template(doc, "Top_F16_17", [
        ("paper_figures/ieee_v2/fig12_realworld.jpg", FC["Fig16"], 3.02 * inch),
        ("paper_figures/ieee_v2/fig14_deployment_pipeline.png", FC["Fig17"], 2.28 * inch),
    ], gap_between=5.0)

    eval15_rows, full_stats = load_eval15_stats()
    story: list = []

    # ── Page 1 Top Header ────────────────────────────────────────────────────────
    hdr_rule = Table([[""]], colWidths=[CONTENT_W], rowHeights=[1.6])
    hdr_rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story.extend([
        Paragraph(ipc.TITLE, s_title),
        Paragraph(ipc.AUTHORS, s_author),
        Paragraph(ipc.AFFILIATION, s_aff),
        hdr_rule,
        NextPageTemplate("TwoCol"),
        FrameBreak(),
    ])

    # ── Abstract & Index Terms ──────────────────────────────────────────────────
    for p in ipc.SECTIONS["Abstract"]:
        story.append(Paragraph(p, s_abs))

    # ── Section I: Introduction + Fig. 1 (Single-Column) ────────────────────────
    add_heading(story, "I. INTRODUCTION", s_h1)
    intro = ipc.SECTIONS["I_Introduction"]
    for idx, p in enumerate(intro):
        story.append(Paragraph(p, s_body))
        if idx == 4:
            # Place Fig. 1 cleanly inside Section I (Column 2 of Page 1)
            story.append(fig_block("paper_figures/ieee_v2/fig01_motivation_fixed.png", FC["Fig01"], width=COL_W))

    # ── Section II: Related Work ────────────────────────────────────────────────
    add_heading(story, "II. RELATED WORK", s_h1, min_space=105.0)
    for p in ipc.SECTIONS["II_Related_Work"]:
        if p.startswith("<i>") and p.endswith("</i>"):
            add_heading(story, p, s_h2)
        else:
            story.append(Paragraph(p, s_body))

    # ── Section III: Methodology ────────────────────────────────────────────────
    add_heading(story, "III. PROPOSED HYBRIDMIRNET ARCHITECTURE", s_h1, min_space=105.0)
    story.append(_EnqueueFloat(t_f02, items_f02))
    meth = ipc.SECTIONS["III_Methodology"]
    # Map exact paragraph indices in meth to equations (1)-(13), tables I-II, floats F03-F04, Algorithm 1
    # Check paragraph positions cleanly:
    for idx, p in enumerate(meth):
        if p.startswith("<i>") and p.endswith("</i>"):
            add_heading(story, p, s_h2)
        else:
            story.append(Paragraph(p, s_body))
        if idx == 2:
            # After Table I summary paragraph -> emit Table I + queue Fig. 3
            story.append(KeepTogether([
                Paragraph(TC["Tab01"], s_tbl_cap),
                ieee_table([
                    ["Stage / Module", "Parameters", "Output Tensor", "600×400 GMACs"],
                    ["1: Illum. Curve Net", "74,317 (0.23%)", "I_illum(3), F(64)", "17.061 (0.93%)"],
                    ["2: MIRNet (3 RRGs)", "32,212,944 (98.97%)", "I_mir(3), F_mir(64)", "1,755.746 (95.72%)"],
                    ["3: OrigEnc + AFF", "185,795 (0.57%)", "F_fused (64)", "43.384 (2.37%)"],
                    ["4: Residual Head", "75,715 (0.23%)", "Î (B, 3, H, W)", "18.109 (0.99%)"],
                    ["Total HybridMIRNet", "32,548,771 (100%)", "Î (B, 3, H, W)", "1,834.301 (100%)"],
                ], [1.14 * inch, 0.88 * inch, 0.78 * inch, 0.71 * inch], bold_last_row=True, font_size=6.4, vpad=2.3),
            ]))
            story.append(Spacer(1, 3))
            story.append(_EnqueueFloat(t_f03, items_f03))
        elif idx == 4:
            story.append(eq_box(1))
            story.append(_EnqueueFloat(t_f04, items_f04))
        elif idx == 5:
            story.append(eq_box(2))
        elif idx == 6:
            story.append(eq_box(3))
        elif idx == 7:
            story.append(eq_box(4))
        elif idx == 9:
            story.append(eq_box(5))
            story.append(eq_box(6))
            story.append(_EnqueueFloat(t_f05, items_f05))
        elif idx == 11:
            story.append(eq_box(7))
        elif idx == 14:
            story.append(eq_box(8))
            story.append(eq_box(9))
            story.append(_EnqueueFloat(t_f06_07, items_f06_07))
        elif idx == 17:
            story.append(eq_box(10))
            story.append(KeepTogether([
                Paragraph(TC["Tab02"], s_tbl_cap),
                ieee_table([
                    ["Layer / Operation", "Channels", "Output Shape", "Params"],
                    ["body[0..1]: Conv 3×3 + PReLU", "64 → 64", "(B, 64, H, W)", "36,992"],
                    ["body[2..3]: Conv 3×3 + PReLU + Skip", "64 → 64", "(B, 64, H, W)", "36,992"],
                    ["to_rgb: Conv2d 3×3", "64 → 3", "(B, 3, H, W)", "1,731"],
                    ["clamp(I_mir + ΔI_refine, 0, 1)", "3 → 3", "(B, 3, H, W)", "0"],
                    ["Total Stage-4 Head", "64 → 3", "(B, 3, H, W)", "75,715"],
                ], [1.46 * inch, 0.56 * inch, 0.86 * inch, 0.63 * inch], bold_last_row=True, font_size=6.6, vpad=2.3),
            ]))
            story.append(Spacer(1, 3))
        elif idx == 18:
            story.append(eq_box(11))
            story.append(eq_box(12))
        elif idx == 19:
            story.append(eq_box(13))
        elif idx == 21:
            story.append(algorithm_box(ipc.ALGORITHM_1_TITLE, ipc.ALGORITHM_1_LINES))

    # ── Section IV: Experimental Setup & Benchmarks ─────────────────────────────
    add_heading(story, "IV. EXPERIMENTS AND QUANTITATIVE BENCHMARKS", s_h1, min_space=110.0)
    exp = ipc.SECTIONS["IV_Experiments_Benchmarks"]
    for idx, p in enumerate(exp):
        if p.startswith("<i>") and p.endswith("</i>"):
            add_heading(story, p, s_h2)
        else:
            story.append(Paragraph(p, s_body))
        if idx == 2:
            story.append(KeepTogether([
                Paragraph(TC["Tab03"], s_tbl_cap),
                ieee_table([
                    ["Stage", "Epochs", "Crop / BS", "Cosine LR", "Loss (L1, SSIM, Col, Sm, VGG)"],
                    ["Stage 1 (Base)", "1–100", "128² / 4", "2e-4→1e-6", "(1.0, 0.25, 0.10, 0.05, 0.00)"],
                    ["Stage 2 (Perc.)", "101–115", "192² / 1×4", "5e-5→1e-6", "(1.0, 0.35, 0.15, 0.50, 0.05)"],
                    ["Stage 3 (Final)", "116–130", "192² / 1×4", "3e-5→1e-6", "(1.5, 0.50, 0.00, 0.10, 0.00)"],
                ], [0.76 * inch, 0.44 * inch, 0.62 * inch, 0.54 * inch, 1.15 * inch], font_size=6.5, vpad=2.5),
            ]))
            story.append(Spacer(1, 3))
        elif idx == 4:
            story.append(_EnqueueFloat(t_f08_09, items_f08_09))
            story.append(KeepTogether([
                Paragraph(TC["Tab04"], s_tbl_cap),
                ieee_table([
                    ["Method", "Venue", "Params", "PSNR ↑", "SSIM ↑"],
                    ["Raw Input (eval15)", "Measured", "—", "7.77", "0.1914"],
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
                    ["HybridMIRNet (1-Pass)", "Proposed", "32.55M", "22.0190", "0.8400"],
                    ["HybridMIRNet (4× TTA)", "Secondary", "32.55M", "22.0243", "0.8414"],
                ], [1.22 * inch, 0.66 * inch, 0.50 * inch, 0.58 * inch, 0.55 * inch], bold_rows=[13], font_size=6.7, vpad=2.3),
                Paragraph("Competitors [5]–[23] report published LOL eval15 metrics; Raw Input and HybridMIRNet are directly measured.", s_tbl_note),
            ]))
            story.append(Spacer(1, 3))
        elif idx == 9:
            # Build Table V directly from verified JSON after failure discussion fills Left Col cleanly
            t5_data = [["Scene", "Raw PSNR/SSIM", "Cfg A PSNR/SSIM", "Hybrid PSNR/SSIM"]]
            for r in eval15_rows:
                t5_data.append([
                    r["image"],
                    f"{r['raw_psnr']:.2f} / {r['raw_ssim']:.4f}",
                    f"{r['A_psnr']:.2f} / {r['A_ssim']:.4f}",
                    f"{r['D_psnr']:.2f} / {r['D_ssim']:.4f}",
                ])
            m_rp = statistics.mean(r["raw_psnr"] for r in eval15_rows)
            m_rs = statistics.mean(r["raw_ssim"] for r in eval15_rows)
            m_ap = statistics.mean(r["A_psnr"] for r in eval15_rows)
            m_as = statistics.mean(r["A_ssim"] for r in eval15_rows)
            m_dp = statistics.mean(r["D_psnr"] for r in eval15_rows)
            m_ds = statistics.mean(r["D_ssim"] for r in eval15_rows)
            t5_data.append(["Mean (15)", f"{m_rp:.2f} / {m_rs:.4f}", f"{m_ap:.2f} / {m_as:.4f}", f"{m_dp:.4f} / {m_ds:.4f}"])
            story.append(KeepTogether([
                Paragraph(TC["Tab05"], s_tbl_cap),
                ieee_table(t5_data, [0.64 * inch, 0.94 * inch, 0.97 * inch, 0.96 * inch], bold_last_row=True, font_size=6.3, vpad=1.6),
                Paragraph("Config A uses repaired loader (W=100.0, p=1.08e-2 PSNR; W=120.0, p=3.05e-5 SSIM).", s_tbl_note),
            ]))
            story.append(_EnqueueFloat(t_f10, items_f10))

            # Build Table VI directly from verified JSON (follows Table V cleanly)
            t6_data = [["Scene", "LPIPS↓", "ΔE76↓", "MS-SSIM↑", "FSIM↑", "VIF↑", "GMSD↓"]]
            for r in eval15_rows:
                t6_data.append([
                    r["image"],
                    f"{r['D_lpips']:.4f}",
                    f"{r['D_de76']:.2f}",
                    f"{r['D_msssim']:.4f}",
                    f"{r['D_fsim']:.4f}",
                    f"{r['D_vif']:.4f}",
                    f"{r['D_gmsd']:.4f}",
                ])
            t6_data.append([
                "Median",
                f"{statistics.median(r['D_lpips'] for r in eval15_rows):.4f}",
                f"{statistics.median(r['D_de76'] for r in eval15_rows):.2f}",
                f"{statistics.median(r['D_msssim'] for r in eval15_rows):.4f}",
                f"{statistics.median(r['D_fsim'] for r in eval15_rows):.4f}",
                f"{statistics.median(r['D_vif'] for r in eval15_rows):.4f}",
                f"{statistics.median(r['D_gmsd'] for r in eval15_rows):.4f}",
            ])
            t6_data.append([
                "Mean",
                f"{statistics.mean(r['D_lpips'] for r in eval15_rows):.4f}",
                f"{statistics.mean(r['D_de76'] for r in eval15_rows):.2f}",
                f"{statistics.mean(r['D_msssim'] for r in eval15_rows):.4f}",
                f"{statistics.mean(r['D_fsim'] for r in eval15_rows):.4f}",
                f"{statistics.mean(r['D_vif'] for r in eval15_rows):.4f}",
                f"{statistics.mean(r['D_gmsd'] for r in eval15_rows):.4f}",
            ])
            sd_p = statistics.stdev(r["D_psnr"] for r in eval15_rows)
            sd_s = statistics.stdev(r["D_ssim"] for r in eval15_rows)
            sd_l = statistics.stdev(r["D_lpips"] for r in eval15_rows)
            sd_d = statistics.stdev(r["D_de76"] for r in eval15_rows)
            story.append(KeepTogether([
                Paragraph(TC["Tab06"], s_tbl_cap),
                ieee_table(t6_data, [0.54 * inch, 0.48 * inch, 0.44 * inch, 0.56 * inch, 0.50 * inch, 0.49 * inch, 0.50 * inch], bold_last_row=True, font_size=6.25, vpad=1.7),
                Paragraph(f"Sample std (ddof=1): PSNR ±{sd_p:.2f} dB, SSIM ±{sd_s:.4f}, LPIPS ±{sd_l:.4f}, ΔE76 ±{sd_d:.2f}; 4× TTA: 22.0243 / 0.8414.", s_tbl_note),
            ]))

    # ── Section V: Diagnostics, Ablations & Deployment ──────────────────────────
    add_heading(story, "V. DIAGNOSTICS, ABLATIONS, AND DEPLOYMENT", s_h1, min_space=110.0)
    diag = ipc.SECTIONS["V_Diagnostics_Ablations_Deployment"]
    for idx, p in enumerate(diag):
        if p.startswith("<i>") and p.endswith("</i>"):
            add_heading(story, p, s_h2)
        else:
            story.append(Paragraph(p, s_body))
        if idx == 1:
            story.append(_EnqueueFloat(t_f11, items_f11))
            story.append(_EnqueueFloat(t_f12_13, items_f12_13))
        elif idx == 4:
            story.append(_EnqueueFloat(t_f14_15, items_f14_15))
        elif idx == 7:
            story.append(KeepTogether([
                Paragraph(TC["Tab07"], s_tbl_cap),
                ieee_table([
                    ["Split / Model Config (15 ep)", "PSNR↑", "SSIM↑", "LPIPS↓", "ΔE76↓"],
                    ["val35 — Config B: MIRNet (1s)", "21.06", "0.8346", "0.2698", "12.14"],
                    ["val35 — Config C: No AFF (1s)", "19.03", "0.8078", "0.2690", "14.36"],
                    ["val35 — Config D: Hybrid (3s)", "20.99±.40", "0.8356±.005", "0.2247±.012", "12.30±.32"],
                    ["eval15 — Config B: MIRNet (1s)", "19.24", "0.7795", "0.2833", "16.31"],
                    ["eval15 — Config C: No AFF (1s)", "18.62", "0.7710", "0.2788", "17.21"],
                    ["eval15 — Config D: Hybrid (3s)", "19.23±.16", "0.7886±.004", "0.2438±.015", "16.09±.35"],
                ], [1.48 * inch, 0.52 * inch, 0.55 * inch, 0.52 * inch, 0.44 * inch], bold_rows=[3, 6], font_size=6.3, vpad=2.4),
                Paragraph("Std uses ddof=1; PIQ SSIM on val35: 0.8900 / 0.8631 / 0.8887±0.0052; LPIPS D vs B p=7.28e-10.", s_tbl_note),
            ]))
            story.append(_EnqueueFloat(t_f16_17, items_f16_17))
        elif idx == 8:
            story.append(KeepTogether([
                Paragraph(TC["Tab08"], s_tbl_cap),
                ieee_table([
                    ["Stage / Verification Condition", "PSNR↑", "SSIM↑", "LPIPS↓", "ΔE76↓"],
                    ["Raw Low-Light Input", "7.77", "0.1914", "0.5596", "47.32"],
                    ["Config A (ep 1 best, fixed load)", "19.0423", "0.5678", "0.3321", "16.98"],
                    ["Stage 1 (100 ep, 128×128)", "21.34", "0.8340", "—", "—"],
                    ["Stage 2 (115 ep, +VGG16)", "21.40", "0.8352", "0.1572", "12.88"],
                    ["Ctrl: w_color=0 only (450-img 15 ep)", "21.3731", "0.8366", "0.1446", "12.14"],
                    ["Stage 3 Single-Pass (130 ep)", "22.0190", "0.8400", "0.1433", "11.68"],
                    ["Stage 3 + 4× TTA (Secondary)", "22.0243", "0.8414", "0.1439", "11.68"],
                ], [1.46 * inch, 0.52 * inch, 0.50 * inch, 0.52 * inch, 0.51 * inch], bold_rows=[6], font_size=6.3, vpad=2.4),
                Paragraph("Ctrl w_color=0 trains 15 ep on 450-scene LOL_split/train (LPIPS drops from Stage-2 0.1572 to 0.1446); Stage 1–3 train on our485; Config A ep-20 latest = 18.84/0.6403.", s_tbl_note),
            ]))
            story.append(Spacer(1, 3))
        elif idx == 10:
            story.append(KeepTogether([
                Paragraph(TC["Tab09"], s_tbl_cap),
                ieee_table([
                    ["Unpaired Split & Metric", "Raw Input", "Config A", "HybridMIRNet"],
                    ["LIME (n=10) BRISQUE ↓", "19.63±12.66", "19.62±12.95", "27.48±11.69"],
                    ["LIME (n=10) CLIP-IQA ↑", "0.6956±.22", "0.6528±.22", "0.6642±.20"],
                    ["DICM (n=21) BRISQUE ↓", "12.82±10.95", "25.19±22.89", "19.40±10.92"],
                    ["DICM (n=21) CLIP-IQA ↑", "0.5811±.22", "0.4975±.22", "0.5927±.22"],
                ], [1.22 * inch, 0.76 * inch, 0.76 * inch, 0.77 * inch], font_size=6.4, vpad=2.5),
            ]))
            story.append(Spacer(1, 3))
        elif idx == 12:
            pass
        elif idx == 13:
            story.append(KeepTogether([
                Paragraph(TC["Tab10"], s_tbl_cap),
                ieee_table([
                    ["600×400 Resource Metric", "Config A (Curve)", "Config D (Hybrid)"],
                    ["Total Trainable Params", "74,317 (0.07M)", "32,548,771 (32.55M)"],
                    ["Forward Compute (GMACs)", "17.061 (0.93%)", "1,834.301 (100%)"],
                    ["CPU Latency (FP32)", "339.4 ms", "17,912.1 ms"],
                    ["GPU Latency (FP32 / FP16)", "32.2 / 21.4 ms", "1,199.3 / 855.5 ms"],
                    ["Peak GPU VRAM (FP32 / FP16)", "333.8 / 190.3 MB", "1,236.0 / 957.4 MB"],
                ], [1.38 * inch, 0.94 * inch, 1.19 * inch], font_size=6.5, vpad=2.5),
                Paragraph("Isolated inference memory; end-to-end eval loop averages 1.28 s/img for Config D.", s_tbl_note),
            ]))
            story.append(Spacer(1, 3))

    # ── Section VI: Conclusion & Acknowledgment ─────────────────────────────────
    add_heading(story, "VI. CONCLUSION", s_h1)
    for p in ipc.SECTIONS["VI_Conclusion"]:
        story.append(Paragraph(p, s_body))

    # ── References [1]–[32] ──────────────────────────────────────────────────────
    add_heading(story, "REFERENCES", s_h1)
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
    print(f"Built {OUT_PDF} across {doc.page} pages; remaining floats in queue: {len(doc._float_queue)}")
    if doc._float_queue:
        print("WARNING unplaced floats:", [x[0] for x in doc._float_queue])


if __name__ == "__main__":
    build_pdf()
