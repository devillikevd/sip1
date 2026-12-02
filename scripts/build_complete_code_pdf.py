"""
Complete Code to PDF Generator for Minor Project / SIP Submission.
Compiles ALL project source files across models, backbone, losses, datasets,
training, UI, scripts, and tests into a clean, numbered, professional PDF.
"""

import os
import sys
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Preformatted,
    Table,
    TableStyle,
    PageBreak,
)
from reportlab.pdfgen import canvas

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PDF = os.path.join(ROOT_DIR, "Complete_Code_Submission.pdf")
LEGACY_PDF = os.path.join(ROOT_DIR, "Code_Submission.pdf")

# All files grouped by architectural role
SECTIONS = [
    {
        "category": "1. Core Hybrid Architecture Modules (models/)",
        "files": [
            ("models/hybrid_mirnet.py", "Complete 4-Stage Hybrid Pipeline, HybridMIRNet, and Ablation Factory (Configs A-D)"),
            ("models/illumination_curve.py", "Stage 1: Deep Illumination Curve Estimator, Iterative Quadratic Curves, and Color Preserving Gate"),
            ("models/adaptive_fusion.py", "Stage 3: Spatio-Channel Attention Feature Fusion and Original Feature Encoder"),
            ("models/__init__.py", "Package Initialization and Module Exports"),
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
            ("losses.py", "Composite Multi-Term Objective: L1 Reconstruction, Gaussian SSIM, Angular Color, and Smoothness Loss"),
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
            ("train_hybrid.py", "Full Training Engine: AdamW, Cosine Annealing, CUDA FP16 Mixed Precision (AMP), and Checkpoints"),
            ("train_enhancement.py", "Baseline MIRNet Training Script with Charbonnier Loss and Validation"),
        ],
    },
    {
        "category": "6. Evaluation Metrics & Image Processing Utilities",
        "files": [
            ("utils.py", "PSNR Computation (calc_PSNR, batch_psnr), SSIM (calc_SSIM), and Image I/O Helpers"),
        ],
    },
    {
        "category": "7. User Interface & Interactive Web Studio",
        "files": [
            ("app.py", "Streamlit 4K AI Studio Web App: Split Slider, 3x Magnifier, Histograms, and Multi-Format 4K Export"),
        ],
    },
    {
        "category": "8. Research, Evaluation & Audit Scripts (scripts/)",
        "files": [
            ("scripts/run_ablation.py", "Automated Benchmark Script Evaluating Configs A, B, C, and D on LOL Dataset"),
            ("scripts/research_comparison.py", "Generates Comparative Research Charts and Literature Benchmark Tables"),
            ("scripts/baseline_verify.py", "Baseline Verification Script and Sample Extraction from Results"),
            ("scripts/generate_visualizations.py", "Multi-Panel Qualitative Figure and Feature Map Heatmap Generator"),
            ("scripts/audit_stages.py", "Stage-by-Stage Tensor Shape, Parameter Count, and Gradient Flow Auditor"),
            ("scripts/download_and_setup_dataset.py", "LOL Dataset Verification, Download, and Extraction Script"),
        ],
    },
    {
        "category": "9. Automated Verification & Test Suite (tests/)",
        "files": [
            ("conftest.py", "Pytest Configuration and Deterministic Seed Setup"),
            ("tests/test_phase5_hybrid_mirnet.py", "Unit Tests for Complete HybridMIRNet and Forward/Backward Passes"),
            ("tests/test_phase3_illumination_curve.py", "Unit Tests for Illumination Curve Estimator and Regularizers"),
            ("tests/test_phase4_adaptive_fusion.py", "Unit Tests for Spatio-Channel Adaptive Feature Fusion"),
            ("tests/test_phase6_training.py", "Integration Tests for Training Loop, Optimizers, and Loss Convergence"),
            ("tests/test_phase2_baseline.py", "Verification Tests for Baseline MIRNet Architecture and Resampling"),
        ],
    },
]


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
            return  # Skip cover
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        
        # Header line & title
        self.drawString(54, 11 * inch - 36, "Low-Light Image Enhancement (HybridMIRNet) — Complete Source Code")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(54, 11 * inch - 40, 8.5 * inch - 54, 11 * inch - 40)
        
        # Footer
        self.line(54, 45, 8.5 * inch - 54, 45)
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * inch - 54, 32, page_str)
        self.drawString(54, 32, "IIIT Sonepat | Project Code Submission")
        self.restoreState()


def build_pdf():
    print("Gathering files for complete code PDF compilation...")
    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    cover_title_style = ParagraphStyle(
        "CoverTitle",
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=26,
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
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )

    file_title_style = ParagraphStyle(
        "FileTitle",
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#1A202C"),
        spaceBefore=10,
        spaceAfter=3,
        keepWithNext=True,
    )

    file_desc_style = ParagraphStyle(
        "FileDesc",
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=8,
        keepWithNext=True,
    )

    code_style = ParagraphStyle(
        "CodeText",
        fontName="Courier",
        fontSize=6.2,
        leading=8.0,
        textColor=colors.HexColor("#2D3748"),
    )

    story = []

    # ─────────────────────────────────────────────────────────────
    # 1. COVER PAGE
    # ─────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.6 * inch))
    story.append(Paragraph(
        "INDIAN INSTITUTE OF INFORMATION TECHNOLOGY SONEPAT",
        ParagraphStyle("InstHeader", fontName="Helvetica-Bold", fontSize=12, leading=15, alignment=1, textColor=colors.HexColor("#2C5282"))
    ))
    story.append(Paragraph(
        "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING",
        ParagraphStyle("DeptHeader", fontName="Helvetica", fontSize=9.5, leading=13, alignment=1, textColor=colors.HexColor("#718096"))
    ))
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph(
        "Low-Light Image Enhancement Using MIRNet and Deep Illumination Curve Fusion",
        cover_title_style
    ))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph(
        "Complete Project Source Code & Implementation Dossier",
        cover_sub_style
    ))
    story.append(Spacer(1, 0.4 * inch))

    # Meta Table
    meta_info = [
        ["Project Title:", "Low-Light Image Enhancement (HybridMIRNet)"],
        ["Target Benchmark:", "LOL (LOw-Light) Dataset (485 Train + 15 Val Pairs)"],
        ["Architecture:", "4-Stage Hybrid (Curve + MIRNet + Adaptive Fusion + Refine)"],
        ["Total Parameters:", "32,548,771 Trainable Parameters"],
        ["Team Members:", "Vyom Dubey, Vijendra, Gautam"],
        ["Evaluators / Faculty:", "Dr. B. Mohan (bmohan@iiitsonepat.ac.in)\nDr. Ramesh S. (rameshs@iiitsonepat.ac.in)"],
        ["Academic Year:", "2026"],
        ["Submission Date:", "November 24, 2026"],
    ]
    t_meta = Table(meta_info, colWidths=[1.8 * inch, 4.5 * inch])
    t_meta.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#2D3748")),
        ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor("#4A5568")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 0.3 * inch))

    # Table of Contents
    story.append(Paragraph("<b>Comprehensive Table of Contents (All Included Files):</b>", ParagraphStyle("TOCTitle", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.HexColor("#2B6CB0"))))
    story.append(Spacer(1, 0.08 * inch))

    toc_rows = [["Section / Category", "File Path", "Description"]]
    for sec in SECTIONS:
        for fpath, desc in sec["files"]:
            full_p = os.path.join(ROOT_DIR, fpath)
            lines_cnt = 0
            if os.path.isfile(full_p):
                with open(full_p, "r", encoding="utf-8", errors="replace") as f:
                    lines_cnt = sum(1 for _ in f)
            toc_rows.append([sec["category"].split(". ")[1], f"{fpath} ({lines_cnt} lines)", desc])

    t_toc = Table(toc_rows, colWidths=[1.8 * inch, 1.9 * inch, 2.7 * inch])
    t_toc.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTSIZE", (0, 1), (-1, -1), 7),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EBF8FF")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t_toc)

    # ─────────────────────────────────────────────────────────────
    # 2. SOURCE CODE FILES
    # ─────────────────────────────────────────────────────────────
    total_files_added = 0
    total_lines_added = 0

    for sec in SECTIONS:
        for fpath, desc in sec["files"]:
            full_path = os.path.join(ROOT_DIR, fpath)
            if not os.path.isfile(full_path):
                print(f"Skipping non-existent file: {fpath}")
                continue

            story.append(PageBreak())
            story.append(Paragraph(sec["category"], cat_header_style))
            story.append(Paragraph(f"File: <code>{fpath}</code>", file_title_style))
            story.append(Paragraph(f"Role: {desc}", file_desc_style))

            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()

            total_files_added += 1
            total_lines_added += len(lines)

            # Chunk into paginatable blocks of lines
            chunk_size = 70
            for i in range(0, len(lines), chunk_size):
                chunk = lines[i : i + chunk_size]
                formatted_lines = []
                for idx, line in enumerate(chunk, start=i + 1):
                    clean = line.replace("\t", "    ").rstrip()
                    if len(clean) > 115:
                        clean = clean[:112] + "..."
                    formatted_lines.append(f"{idx:4d} | {clean}")

                code_block = "\n".join(formatted_lines)
                story.append(Preformatted(code_block, code_style))
                story.append(Spacer(1, 2))

    print(f"Building PDF with {total_files_added} source files ({total_lines_added:,} lines of code)...")
    doc.build(story, canvasmaker=NumberedCanvas)

    size_mb = os.path.getsize(OUTPUT_PDF) / (1024 * 1024)
    print(f"COMPLETE CODE PDF generated successfully: {OUTPUT_PDF} ({size_mb:.2f} MB)")

    # Also duplicate to Code_Submission.pdf so the user has both filenames covered
    import shutil
    shutil.copy2(OUTPUT_PDF, LEGACY_PDF)
    print(f"Synchronized copy to: {LEGACY_PDF}")


if __name__ == "__main__":
    build_pdf()

