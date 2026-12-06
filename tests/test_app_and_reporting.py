"""Automated tests for pipeline service, SQLite persistence, PDF/JSON/CSV exports, and app imports."""

from __future__ import annotations

import csv
import importlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.cad_parser import CADParserError
from engine.pipeline import list_workspace_datasets, run_inspection
from engine.report_generator import (
    export_components_csv,
    export_inspection_json,
    generate_pdf_report,
)
from engine.storage import (
    delete_inspection,
    get_inspection,
    init_db,
    list_inspections,
    save_inspection,
)


def _create_synthetic_dataset(root: Path) -> tuple[Path, Path, Path, Path]:
    """Create a minimal valid CAD + Real dataset on disk for pipeline testing."""
    h, w = 240, 320
    cad = np.full((h, w, 3), 235, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    cv2.rectangle(cad, (40, 30), (280, 210), (120, 125, 130), -1)
    cv2.rectangle(cad, (40, 30), (280, 210), (30, 30, 30), 2)
    cv2.rectangle(mask, (40, 30), (280, 210), 1, -1)

    cv2.circle(cad, (160, 120), 22, (80, 85, 90), -1)
    cv2.circle(cad, (160, 120), 22, (20, 20, 20), 2)
    cv2.circle(mask, (160, 120), 22, 2, -1)

    cad_path = root / "FG_00.png"
    real_path = root / "BG_00.png"
    mask_path = root / "Mask_00_00.bmp"
    json_path = root / "0000.json"

    cv2.imwrite(str(cad_path), cad)
    cv2.imwrite(str(real_path), cad)
    cv2.imwrite(str(mask_path), mask)
    json_path.write_text(
        json.dumps(
            {
                "Mask_00_00.bmp": [
                    {"NodeId": 0, "Name": "plate", "StencilValue": 1},
                    {"NodeId": 0, "Name": "M10_nuts_1", "StencilValue": 2},
                    {"NodeId": 0, "Name": "missing_in_mask", "StencilValue": 3},
                ]
            }
        ),
        encoding="utf-8",
    )
    return json_path, mask_path, cad_path, real_path


def test_app_module_imports() -> None:
    """Core service, reporting, storage, and UI theme modules import cleanly."""
    for mod_name in (
        "engine.pipeline",
        "engine.storage",
        "engine.report_generator",
        "app.components.theme",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_workspace_dataset_discovery() -> None:
    """Both Dataset1 and TestCase2 are discovered dynamically from workspace root."""
    datasets = list_workspace_datasets()
    names = {d.dataset_name for d in datasets}
    assert "Dataset1" in names
    assert "TestCase2" in names


def test_pipeline_execution_sqlite_and_exports(tmp_path: Path) -> None:
    """run_inspection executes end-to-end, persists idempotently to SQLite, and exports PDF/JSON/CSV."""
    j_path, m_path, c_path, r_path = _create_synthetic_dataset(tmp_path)
    db_path = tmp_path / "test_inspections.db"

    bundle = run_inspection(
        dataset_name="UnitTestDS",
        json_path=j_path,
        mask_path=m_path,
        cad_image_path=c_path,
        real_image_path=r_path,
        save_artifacts=False,
        save_to_db=True,
        db_path=db_path,
    )
    assert bundle.inspection_id is not None
    assert bundle.summary["total_mapped"] == 3
    assert bundle.summary["mask_anomalies"] == 1

    # Idempotent save with same run_uid must not create duplicate DB rows
    dup_id = save_inspection(
        run_uid=bundle.run_uid,
        dataset_name=bundle.dataset_name,
        real_image_name=bundle.real_image_name,
        cad_image_path=bundle.cad_image_path,
        real_image_path=bundle.real_image_path,
        mask_path=bundle.mask_path,
        json_path=bundle.json_path,
        summary_dict=bundle.summary,
        registration_dict=bundle.registration,
        manifest_dict=bundle.manifest,
        runtime_sec=bundle.runtime_sec,
        db_path=db_path,
    )
    assert dup_id == bundle.inspection_id
    rows = list_inspections(db_path)
    assert len(rows) == 1

    fetched = get_inspection(bundle.inspection_id, db_path)
    assert fetched is not None
    assert fetched["summary"]["dataset_name"] == "UnitTestDS"

    # JSON export
    json_str = export_inspection_json(bundle.summary, bundle.registration)
    parsed_json = json.loads(json_str)
    assert parsed_json["project"] == "INTELLIVISION 3D"
    assert "VIZEXPERTS" not in json_str.upper()

    # CSV export
    csv_str = export_components_csv(bundle.summary)
    csv_rows = list(csv.DictReader(io.StringIO(csv_str)))
    assert len(csv_rows) == 3

    # PDF export
    pdf_path = tmp_path / "report.pdf"
    pdf_bytes = generate_pdf_report(
        bundle.summary,
        bundle.registration,
        metadata={"created_at": bundle.created_at, "runtime_sec": bundle.runtime_sec},
        output_path=pdf_path,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000

    assert delete_inspection(bundle.inspection_id, db_path)
    assert list_inspections(db_path) == []


def test_pdf_handles_missing_and_corrupted_artifacts(tmp_path: Path) -> None:
    """PDF generation degrades gracefully when referenced visual artifacts are missing or corrupt."""
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not_a_png")

    summary = {
        "dataset_name": "CorruptTest",
        "real_image_name": "BG_00.png",
        "overall_status": "REVIEW_REQUIRED_UNCERTAIN_PARTS",
        "completeness_pct": 50.0,
        "total_mapped": 1,
        "valid_masks": 1,
        "present_count": 0,
        "missing_count": 0,
        "uncertain_count": 1,
        "mask_anomalies": 0,
        "artifacts": {
            "component_inspection": str(corrupt_img),
            "missing_uncertain_evidence": str(tmp_path / "missing.png"),
        },
        "components": [
            {
                "stencil_value": 1,
                "name": "test_part",
                "status": "UNCERTAIN",
                "detection_confidence": 0.45,
                "signals": {"grad_ncc": 0.4, "edge_support": 0.4, "hog_similarity": 0.5, "local_contrast": 0.4},
                "diagnostic_explanation": "Ambiguous test case",
            }
        ],
    }
    reg = {"status": "SUCCESS", "algorithm_used": "TEST", "alignment_confidence": 0.8}
    pdf_bytes = generate_pdf_report(summary, reg)
    assert pdf_bytes.startswith(b"%PDF-")


def test_invalid_paths_in_pipeline_raise_error(tmp_path: Path) -> None:
    """Invalid dataset or image paths raise explicit errors."""
    init_db(tmp_path / "empty.db")
    with pytest.raises(CADParserError):
        run_inspection(
            dataset_name="Bad",
            json_path=tmp_path / "missing.json",
            mask_path=tmp_path / "missing.bmp",
            cad_image_path=tmp_path / "missing_cad.png",
            real_image_path=tmp_path / "missing_real.png",
            save_to_db=False,
        )
