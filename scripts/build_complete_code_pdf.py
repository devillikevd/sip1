"""
Complete Code to PDF Generator for Minor Project / SIP Submission.
Compiles ALL remaining source files across models/, root modules, training,
Streamlit UI, scripts/, and tests/ into a clean, line-numbered PDF without truncation.
"""

import os
import textwrap
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.pdfgen import canvas

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PDF = os.path.join(ROOT_DIR, "Complete_Code_Submission.pdf")

# Clean complete codebase grouped by architectural role (zero omitted code files)
SECTIONS = [
    {
        "category": "1. Core Hybrid Architecture Modules (models/)",
        "files": [
            ("models/hybrid_mirnet.py", "Complete 4-Stage Hybrid Pipeline, HybridMIRNet, and Ablation Factory (Configs A-D)"),
            ("models/illumination_curve.py", "Stage 1: Deep Illumination Curve Estimator, Iterative Quadratic Curves, and Color Gate"),
            ("models/adaptive_fusion.py", "Stage 3: Spatio-Channel Attention Feature Fusion and Original Feature Encoder"),
            ("models/__init__.py", "Package Initialization and Public Exports"),
        ],
    },
    {
        "category": "2. Restoration Backbone & Sampling Layers",
        "files": [
            ("model.py", "Stage 2: Multi-Scale MIRNet Backbone, Dual Attention Units (DAU), MSRB, and SKFF"),
            ("antialias_downsample.py", "Anti-Aliased Binomial Filter Downsampling Layer"),
        ],
    },
    {
        "category": "3. Loss Formulation & Objectives",
        "files": [
            ("losses.py", "Composite Multi-Term Objective: L1, Gaussian SSIM, Color, Smoothness, and VGG16 Perceptual Loss"),
        ],
    },
    {
        "category": "4. Data Ingestion & Synchronized Augmentation",
        "files": [
            ("dataset.py", "LoLDataset and PairedRandomPatchDataset with Synchronized Crop and Flip Augmentation"),
        ],
    },
    {
        "category": "5. Training Engines & Optimization",
        "files": [
            ("train_hybrid.py", "Full Training Engine: AdamW, Cosine Annealing, CUDA FP16 AMP, and Checkpointing"),
            ("train_enhancement.py", "Baseline MIRNet Training Script with Charbonnier Loss and Validation"),
        ],
    },
    {
        "category": "6. Evaluation Metrics, Environment & Dependencies",
        "files": [
            ("utils.py", "PSNR Computation (calc_PSNR, batch_psnr), SSIM (calc_SSIM), MixUp, and Image I/O Helpers"),
            ("requirements.txt", "Python Dependency Specification"),
        ],
    },
    {
        "category": "7. User Interface & Interactive Web Studio",
        "files": [
            ("app.py", "Streamlit 4K AI Studio Web App: Split Slider, Loupe Magnifier, RL/IBP 4K Crisp Upscaling, and Batch Export"),
        ],
    },
    {
        "category": "8. Evaluation, Research, Dataset & Paper Scripts (scripts/)",
        "files": [
            ("scripts/evaluate_checkpoints.py", "Evaluates Config A and D Checkpoints on LOL eval15 Split"),
            ("scripts/compute_iqa_metrics.py", "Computes LPIPS, BRISQUE, and CLIP-IQA Perceptual Metrics"),
            ("scripts/eval_deep_metrics.py", "Computes Deep Diagnostics, GMACs, VRAM, and Wilcoxon Tests"),
            ("scripts/run_ablation.py", "Automated Benchmark Script Evaluating Configs A, B, C, and D"),
            ("scripts/research_comparison.py", "Generates Comparative Research Charts and Literature Benchmark Tables"),
            ("scripts/baseline_verify.py", "Baseline Verification Script and Sample Extraction from Results"),
            ("scripts/generate_visualizations.py", "Multi-Panel Qualitative Figure and Feature Map Heatmap Generator"),
            ("scripts/prepare_val_split.py", "Creates Deterministic 450/35 LOL Train/Val Split"),
            ("scripts/download_and_setup_dataset.py", "LOL Dataset Verification, Download, and Extraction Script"),
            ("scripts/download_benchmarks.py", "LIME / DICM Benchmark Downloader"),
            ("scripts/build_notebook.py", "Google Colab Notebook Generator (Complete_Project_Implementation.ipynb)"),
            ("scripts/generate_ieee_paper_assets.py", "Generates All IEEE Paper Equations, Architecture Diagrams, and Charts"),
            ("scripts/ieee_paper_content_v2.py", "IEEE Paper Prose, Section Content, Algorithm 1, and Captions"),
            ("scripts/build_ieee_pdf.py", "Builds Final 13-Page HybridMIRNet_IEEE_Paper.pdf"),
            ("scripts/check_plagiarism.py", "Originality and N-Gram Plagiarism Verifier for Paper Prose"),
            ("scripts/build_complete_code_pdf.py", "Compiles Complete Source Code Repository into This PDF"),
        ],
    },
    {
        "category": "9. Automated Verification & Test Suite (tests/)",
        "files": [
            ("conftest.py", "Pytest Configuration and Deterministic Seed Setup"),
            ("tests/__init__.py", "Test Package Marker"),
            ("tests/test_phase2_baseline.py", "Verification Tests for Baseline MIRNet Architecture and Resampling"),
            ("tests/test_phase3_illumination_curve.py", "Unit Tests for Illumination Curve Estimator and Regularizers"),
            ("tests/test_phase4_adaptive_fusion.py", "Unit Tests for Spatio-Channel Adaptive Feature Fusion"),
            ("tests/test_phase5_hybrid_mirnet.py", "Unit Tests for Complete HybridMIRNet and Forward/Backward Passes"),
            ("tests/test_phase6_training.py", "Integration Tests for Training Loop, Optimizers, and Loss Convergence"),
            ("tests/test_phase10_ui_and_notebook.py", "End-to-End Streamlit UI AppTest and Colab Notebook Syntax Tests"),
        ],
    },
]


def _setup_code_font() -> tuple[str, set[int] | None]:
    """Register a clean Unicode-capable monospace font if available and return supported codepoints."""
    candidates = []
    try:
        import matplotlib

        candidates.append(
            os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSansMono.ttf")
        )
    except Exception:
        pass
    candidates.append(r"C:\Windows\Fonts\consola.ttf")

    for ttf_path in candidates:
        if os.path.isfile(ttf_path):
            font_name = "CodeMonoTTF"
            pdfmetrics.registerFont(TTFont(font_name, ttf_path))
            supported = None
            try:
                from matplotlib.ft2font import FT2Font

                supported = set(FT2Font(ttf_path).get_charmap().keys())
            except Exception:
                pass
            return font_name, supported
    return "Courier", set(range(32, 127)) | set(range(160, 256))


def _sanitize_code_line(text: str, supported_cps: set[int] | None) -> str:
    """Replace unsupported glyphs (e.g., emojis) cleanly so zero black boxes appear."""
    if supported_cps is None:
        return "".join(ch if ord(ch) <= 0xFFFF else "?" for ch in text)
    out = []
    for ch in text:
        cp = ord(ch)
        if cp == 9:
            out.append("    ")
        elif cp in supported_cps or cp < 32:
            out.append(ch)
        else:
            out.append("*")
    return "".join(out)


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber == 1:
            return
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawString(54, 11 * inch - 36, "Low-Light Image Enhancement (HybridMIRNet) — Complete Source Code")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(54, 11 * inch - 40, 8.5 * inch - 54, 11 * inch - 40)
        self.line(54, 45, 8.5 * inch - 54, 45)
        self.drawRightString(8.5 * inch - 54, 32, f"Page {self._pageNumber} of {page_count}")
        self.drawString(54, 32, "IIIT Sonepat | HybridMIRNet Complete Codebase")
        self.restoreState()


def build_pdf():
    print("Gathering files for complete code PDF compilation...")
    code_font, supported_cps = _setup_code_font()

    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    cover_title_style = ParagraphStyle(
        "CoverTitle",
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#1A365D"),
        alignment=1,
    )
    cover_sub_style = ParagraphStyle(
        "CoverSub",
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#4A5568"),
        alignment=1,
    )
    cat_header_style = ParagraphStyle(
        "CatHeader",
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    file_title_style = ParagraphStyle(
        "FileTitle",
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#1A202C"),
        spaceBefore=8,
        spaceAfter=2,
        keepWithNext=True,
    )
    file_desc_style = ParagraphStyle(
        "FileDesc",
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=6,
        keepWithNext=True,
    )
    code_style = ParagraphStyle(
        "CodeText",
        fontName=code_font,
        fontSize=6.1,
        leading=7.8,
        textColor=colors.HexColor("#1E293B"),
    )
    toc_cell_style = ParagraphStyle(
        "TOCCell",
        fontName="Helvetica",
        fontSize=7.0,
        leading=8.8,
        textColor=colors.HexColor("#2D3748"),
    )
    toc_hdr_style = ParagraphStyle(
        "TOCHdr",
        fontName="Helvetica-Bold",
        fontSize=7.8,
        leading=10.0,
        textColor=colors.HexColor("#1A365D"),
    )

    file_records = []
    total_lines_counted = 0
    for sec in SECTIONS:
        for fpath, desc in sec["files"]:
            full_p = os.path.join(ROOT_DIR, fpath)
            if not os.path.isfile(full_p):
                print(f"Skipping non-existent file: {fpath}")
                continue
            with open(full_p, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            total_lines_counted += len(lines)
            file_records.append((sec["category"], fpath, desc, lines))

    story = [
        Spacer(1, 0.45 * inch),
        Paragraph(
            "INDIAN INSTITUTE OF INFORMATION TECHNOLOGY (IIIT) SONEPAT",
            ParagraphStyle(
                "InstHeader",
                fontName="Helvetica-Bold",
                fontSize=11.5,
                leading=14,
                alignment=1,
                textColor=colors.HexColor("#2C5282"),
            ),
        ),
        Paragraph(
            "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING",
            ParagraphStyle(
                "DeptHeader",
                fontName="Helvetica",
                fontSize=9.2,
                leading=12.5,
                alignment=1,
                textColor=colors.HexColor("#718096"),
            ),
        ),
        Spacer(1, 0.30 * inch),
        Paragraph(
            "HybridMIRNet: Progressive Illumination Curve Conditioning and Spatio-Channel Feature Fusion",
            cover_title_style,
        ),
        Spacer(1, 0.12 * inch),
        Paragraph(
            f"Complete Cleaned Source Codebase ({len(file_records)} Files | {total_lines_counted:,} Lines)",
            cover_sub_style,
        ),
        Spacer(1, 0.30 * inch),
    ]

    meta_info = [
        ["Project Title:", "Low-Light Image Enhancement Using MIRNet and Deep Illumination Curve Fusion"],
        ["Architecture:", "4-Stage HybridMIRNet (Curve + Unmodified MIRNet + Spatio-Channel AFF + Refine)"],
        ["Total Parameters:", "32,548,771 (Config D) | 74,317 (Config A) | 32,212,944 (MIRNet Base)"],
        ["Team Members:", "Vyom Dubey, Vijendra, Gautam"],
        ["Academic Year:", "2026"],
        ["Verification:", "21/21 Pytest Tests Passed | Zero Unused Code/Imports"],
        ["Repository:", "https://github.com/devillikevd/sip1"],
    ]
    t_meta = Table(meta_info, colWidths=[1.6 * inch, 4.9 * inch])
    t_meta.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#2D3748")),
                ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor("#4A5568")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ]
        )
    )
    story.append(t_meta)
    story.append(Spacer(1, 0.25 * inch))

    story.append(
        Paragraph(
            "<b>Table of Contents (Complete Cleaned Codebase):</b>",
            ParagraphStyle("TOCTitle", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.HexColor("#2B6CB0")),
        )
    )
    story.append(Spacer(1, 0.08 * inch))

    toc_rows = [
        [
            Paragraph("Section", toc_hdr_style),
            Paragraph("File Path (Lines)", toc_hdr_style),
            Paragraph("Role / Responsibility", toc_hdr_style),
        ]
    ]
    for cat, fpath, desc, lines in file_records:
        toc_rows.append(
            [
                Paragraph(cat.split(". ", 1)[1], toc_cell_style),
                Paragraph(f"{fpath} ({len(lines)})", toc_cell_style),
                Paragraph(desc, toc_cell_style),
            ]
        )

    t_toc = Table(toc_rows, colWidths=[1.65 * inch, 2.05 * inch, 2.8 * inch], repeatRows=1)
    t_toc.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EBF8FF")),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    story.append(t_toc)

    max_code_cols = 104
    chunk_size = 75

    for cat, fpath, desc, lines in file_records:
        story.append(PageBreak())
        story.append(Paragraph(cat, cat_header_style))
        story.append(Paragraph(f"File: {fpath} ({len(lines)} lines)", file_title_style))
        story.append(Paragraph(f"Role: {desc}", file_desc_style))

        formatted_lines = []
        for idx, raw_line in enumerate(lines, start=1):
            clean = _sanitize_code_line(raw_line.replace("\t", "    ").rstrip("\r\n"), supported_cps)
            if not clean:
                formatted_lines.append(f"{idx:4d} |")
            elif len(clean) <= max_code_cols:
                formatted_lines.append(f"{idx:4d} | {clean}")
            else:
                wrapped = textwrap.wrap(
                    clean,
                    width=max_code_cols,
                    expand_tabs=False,
                    replace_whitespace=False,
                    drop_whitespace=False,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                formatted_lines.append(f"{idx:4d} | {wrapped[0]}")
                for cont in wrapped[1:]:
                    formatted_lines.append(f"     |   {cont}")

        for i in range(0, len(formatted_lines), chunk_size):
            code_block = "\n".join(formatted_lines[i : i + chunk_size])
            story.append(Preformatted(code_block, code_style))
            story.append(Spacer(1, 2))

    print(f"Building PDF with {len(file_records)} source files ({total_lines_counted:,} lines of code)...")
    doc.build(story, canvasmaker=NumberedCanvas)

    size_mb = os.path.getsize(OUTPUT_PDF) / (1024 * 1024)
    print(f"COMPLETE CODE PDF generated successfully: {OUTPUT_PDF} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    build_pdf()
