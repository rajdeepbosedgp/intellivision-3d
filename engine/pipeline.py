"""Headless inspection service layer orchestrating CAD parsing, registration, detection, and storage."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.cad_parser import (
    DatasetPaths,
    discover_datasets,
    load_mask_image,
    parse_cad_assembly,
)
from engine.component_detector import verify_components
from engine.config import (
    INSPECTION_DIR,
    REGISTRATION_DIR,
    WORKSPACE_ROOT,
    ComponentDetectionConfig,
    RegistrationConfig,
)
from engine.image_preprocessor import load_image
from engine.registration import register_cad_to_real
from engine.storage import DEFAULT_DB_PATH, save_inspection


@dataclass
class InspectionBundle:
    """Complete result bundle returned by the inspection service layer."""

    run_uid: str
    created_at: str
    inspection_id: Optional[int]
    dataset_name: str
    real_image_name: str
    cad_image_path: str
    real_image_path: str
    mask_path: str
    json_path: str
    runtime_sec: float
    manifest: Dict[str, Any]
    registration: Dict[str, Any]
    summary: Dict[str, Any]


def list_workspace_datasets(workspace_root: Path = WORKSPACE_ROOT) -> List[DatasetPaths]:
    """Discover all valid CAD-to-Reality datasets in the workspace."""
    return discover_datasets(workspace_root)


def run_inspection(
    dataset_name: str,
    json_path: Path | str,
    mask_path: Path | str,
    cad_image_path: Path | str,
    real_image_path: Path | str,
    reg_config: Optional[RegistrationConfig] = None,
    det_config: Optional[ComponentDetectionConfig] = None,
    save_artifacts: bool = True,
    save_to_db: bool = True,
    db_path: Path = DEFAULT_DB_PATH,
) -> InspectionBundle:
    """Execute full end-to-end inspection: CAD Parse -> Registration -> Component Verification."""
    j_path = Path(json_path)
    m_path = Path(mask_path)
    c_path = Path(cad_image_path)
    r_path = Path(real_image_path)

    t0 = time.perf_counter()
    manifest = parse_cad_assembly(
        dataset_name=dataset_name,
        json_path=j_path,
        mask_path=m_path,
        cad_image_path=c_path,
    )
    cad_img = load_image(c_path)
    real_img = load_image(r_path)
    mask_img = load_mask_image(m_path)

    reg_out = REGISTRATION_DIR / dataset_name / r_path.stem if save_artifacts else None
    insp_out = INSPECTION_DIR / dataset_name / r_path.stem if save_artifacts else None

    reg_res = register_cad_to_real(
        cad_image=cad_img,
        real_image=real_img,
        cad_mask=mask_img,
        config=reg_config,
        output_dir=reg_out,
    )
    summary = verify_components(
        manifest=manifest,
        cad_image=cad_img,
        real_image=real_img,
        registration=reg_res,
        real_image_name=r_path.name,
        config=det_config,
        output_dir=insp_out,
    )
    elapsed = time.perf_counter() - t0

    manifest_dict = manifest.to_dict()
    reg_dict = reg_res.to_dict()
    summary_dict = summary.to_dict()
    run_uid = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    row_id: Optional[int] = None
    if save_to_db:
        row_id = save_inspection(
            run_uid=run_uid,
            dataset_name=dataset_name,
            real_image_name=r_path.name,
            cad_image_path=str(c_path),
            real_image_path=str(r_path),
            mask_path=str(m_path),
            json_path=str(j_path),
            summary_dict=summary_dict,
            registration_dict=reg_dict,
            manifest_dict=manifest_dict,
            runtime_sec=elapsed,
            created_at=created_at,
            db_path=db_path,
        )

    return InspectionBundle(
        run_uid=run_uid,
        created_at=created_at,
        inspection_id=row_id,
        dataset_name=dataset_name,
        real_image_name=r_path.name,
        cad_image_path=str(c_path),
        real_image_path=str(r_path),
        mask_path=str(m_path),
        json_path=str(j_path),
        runtime_sec=round(elapsed, 3),
        manifest=manifest_dict,
        registration=reg_dict,
        summary=summary_dict,
    )
