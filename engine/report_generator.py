"""PDF, JSON, and CSV inspection report generators for INTELLIVISION 3D."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from engine.config import PROJECT_NAME, PROJECT_TAGLINE


def export_inspection_json(summary_dict: Dict[str, Any], registration_dict: Optional[Dict[str, Any]] = None) -> str:
    """Serialize inspection summary and registration diagnostics to formatted JSON."""
    payload = {
        "project": PROJECT_NAME,
        "summary": summary_dict,
        "registration": registration_dict or {},
    }
    return json.dumps(payload, indent=2)


def export_components_csv(summary_dict: Dict[str, Any]) -> str:
    """Export component-level verification results as a UTF-8 CSV string."""
    buf = io.StringIO()
    fieldnames = [
        "stencil_value",
        "component_id",
        "name",
        "family",
        "status",
        "detection_confidence",
        "connected_components",
        "fragment_count",
        "grad_ncc",
        "edge_support",
        "hog_similarity",
        "local_contrast",
        "core_grad_energy",
        "hole_likelihood",
        "fused_score",
        "expected_bbox",
        "expected_centroid",
        "detected_centroid",
        "local_displacement_px",
        "diagnostic_explanation",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    for c in summary_dict.get("components", []):
        sig = c.get("signals") or {}
        writer.writerow(
            {
                "stencil_value": c.get("stencil_value"),
                "component_id": c.get("component_id"),
                "name": c.get("name"),
                "family": c.get("family"),
                "status": c.get("status"),
                "detection_confidence": c.get("detection_confidence"),
                "connected_components": c.get("connected_components"),
                "fragment_count": len(c.get("fragments", [])),
                "grad_ncc": sig.get("grad_ncc", ""),
                "edge_support": sig.get("edge_support", ""),
                "hog_similarity": sig.get("hog_similarity", ""),
                "local_contrast": sig.get("local_contrast", ""),
                "core_grad_energy": sig.get("core_grad_energy", ""),
                "hole_likelihood": sig.get("hole_likelihood", ""),
                "fused_score": sig.get("fused_score", ""),
                "expected_bbox": c.get("expected_bbox"),
                "expected_centroid": c.get("expected_centroid"),
                "detected_centroid": c.get("detected_centroid"),
                "local_displacement_px": c.get("local_displacement_px"),
                "diagnostic_explanation": c.get("diagnostic_explanation", ""),
            }
        )
    return buf.getvalue()


def _fit_rl_image(img_path: Path, max_w_mm: float = 175.0, max_h_mm: float = 105.0) -> Optional[RLImage]:
    """Load an image safely and scale it proportionally for ReportLab PDF embedding."""
    if not img_path.exists():
        return None
    try:
        with PILImage.open(img_path) as im:
            w_px, h_px = im.size
        if w_px <= 0 or h_px <= 0:
            return None
        max_w = max_w_mm * mm
        max_h = max_h_mm * mm
        scale = min(max_w / float(w_px), max_h / float(h_px))
        return RLImage(str(img_path), width=w_px * scale, height=h_px * scale)
    except Exception:
        return None


def generate_pdf_report(
    summary_dict: Dict[str, Any],
    registration_dict: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    output_path: Optional[Path] = None,
) -> bytes:
    """Generate a professional INTELLIVISION 3D PDF inspection report and return PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"{PROJECT_NAME} Inspection Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "IVTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "IVSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "IVH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "IVBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_style = ParagraphStyle(
        "IVCell",
        parent=styles["Normal"],
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#1E293B"),
    )

    meta = metadata or {}
    story: List[Any] = []

    story.append(Paragraph(f"{PROJECT_NAME} — Assembly Inspection Report", title_style))
    story.append(Paragraph(PROJECT_TAGLINE, sub_style))

    # 1. Metadata & Summary Table
    story.append(Paragraph("1. Inspection Metadata & Summary", h2_style))
    meta_rows = [
        ["Dataset", str(summary_dict.get("dataset_name", "N/A")), "Real Photograph", str(summary_dict.get("real_image_name", "N/A"))],
        ["Overall Status", str(summary_dict.get("overall_status", "N/A")), "Timestamp", str(meta.get("created_at", "Live Run"))],
        ["Completeness", f"{summary_dict.get('completeness_pct', 0.0):.1f}%", "Processing Time", f"{meta.get('runtime_sec', 0.0):.2f} s"],
        ["Total Mapped", str(summary_dict.get("total_mapped", 0)), "Valid Masks", str(summary_dict.get("valid_masks", 0))],
        ["Present", str(summary_dict.get("present_count", 0)), "Missing", str(summary_dict.get("missing_count", 0))],
        ["Uncertain", str(summary_dict.get("uncertain_count", 0)), "Mask Anomalies", str(summary_dict.get("mask_anomalies", 0))],
    ]
    t_meta = Table(meta_rows, colWidths=[32 * mm, 56 * mm, 34 * mm, 56 * mm])
    t_meta.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_meta)

    # 2. Registration Diagnostics
    story.append(Paragraph("2. CAD-to-Real Registration Diagnostics", h2_style))
    ecc_val = registration_dict.get("ecc_correlation")
    ecc_str = f"{ecc_val:.3f}" if ecc_val is not None else "N/A"
    reg_rows = [
        ["Registration Status", str(registration_dict.get("status", "N/A")), "Algorithm", str(registration_dict.get("algorithm_used", "N/A"))],
        ["CAD->Real Edge", f"{registration_dict.get('cad_to_real_support', 0.0):.3f}", "Real->CAD Edge", f"{registration_dict.get('real_to_cad_support', 0.0):.3f}"],
        ["Symmetric Overlap", f"{registration_dict.get('symmetric_edge_overlap', 0.0):.3f}", "Boundary Clipping", f"{registration_dict.get('boundary_clipping_ratio', 0.0):.3f}"],
        ["ECC Correlation", ecc_str, "Alignment Evidence", f"{registration_dict.get('alignment_confidence', 0.0):.3f}"],
    ]
    t_reg = Table(reg_rows, colWidths=[34 * mm, 54 * mm, 36 * mm, 54 * mm])
    t_reg.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_reg)

    # 3. Visual Inspection Overlay
    artifacts = summary_dict.get("artifacts") or {}
    insp_img_path = artifacts.get("component_inspection")
    if insp_img_path:
        rl_img = _fit_rl_image(Path(insp_img_path), max_w_mm=176.0, max_h_mm=105.0)
        if rl_img is not None:
            story.append(Paragraph("3. Component Inspection Visual Overlay", h2_style))
            story.append(rl_img)
            story.append(Spacer(1, 4 * mm))

    # 4. Missing & Uncertain Component Details
    flagged = [
        c
        for c in summary_dict.get("components", [])
        if c.get("status") in ("MISSING", "UNCERTAIN", "MASK_ANOMALY")
    ]
    story.append(Paragraph(f"4. Flagged Components ({len(flagged)} items)", h2_style))
    if flagged:
        f_rows = [["#", "Component Name", "Status", "Evidence", "Signals (NCC / Edge / HOG / Cnt)", "Explanation"]]
        for c in flagged:
            sig = c.get("signals") or {}
            sig_txt = (
                f"{sig.get('grad_ncc', 0):.2f} / {sig.get('edge_support', 0):.2f} / "
                f"{sig.get('hog_similarity', 0):.2f} / {sig.get('local_contrast', 0):.2f}"
                if sig
                else "N/A"
            )
            f_rows.append(
                [
                    str(c.get("stencil_value")),
                    Paragraph(str(c.get("name", ""))[:32], cell_style),
                    str(c.get("status")),
                    f"{c.get('detection_confidence', 0.0):.2f}",
                    sig_txt,
                    Paragraph(str(c.get("diagnostic_explanation", ""))[:110], cell_style),
                ]
            )
        t_flag = Table(f_rows, colWidths=[10 * mm, 36 * mm, 24 * mm, 16 * mm, 38 * mm, 54 * mm], repeatRows=1)
        t_flag.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t_flag)
    else:
        story.append(Paragraph("No missing, uncertain, or mask-anomaly components detected.", body_style))

    # 5. Methodology & Limitations
    story.append(Paragraph("5. Methodology & Limitations", h2_style))
    story.append(
        Paragraph(
            "INTELLIVISION 3D aligns the digital CAD render to the physical photograph via "
            "dual-cue SIFT/RootSIFT + USAC_MAGSAC or multi-scale silhouette NCC + 2-stage ECC "
            "refinement, gated by geometric sanity and bidirectional edge overlap checks. "
            "Each valid CAD component is split into significant connected fragments, warped into "
            "real-image coordinates, and scored inside a bounded local search window using four "
            "independent signals (Gradient NCC, Edge Support, HOG Similarity, Local Contrast) plus "
            "core-vs-rim hole discrimination. Limitations: 2D RGB inspection does not measure true "
            "3D physical depth/dimensions; detection confidence is an uncalibrated evidence score; "
            "MASK_ANOMALY indicates a CAD source-mask issue rather than a physical defect.",
            body_style,
        )
    )

    doc.build(story)
    pdf_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)
    return pdf_bytes
