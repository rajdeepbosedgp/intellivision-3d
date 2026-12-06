"""Comprehensive tests for Phase 3 explainable component presence detection."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from engine.cad_parser import parse_cad_assembly
from engine.component_detector import verify_components
from engine.config import (
    ComponentDetectionConfig,
    ComponentStatus,
    RegistrationStatus,
)
from engine.registration import RegistrationResult


def _make_reg(
    status: RegistrationStatus = RegistrationStatus.SUCCESS,
    H: np.ndarray | None = None,
    conf: float = 0.85,
) -> RegistrationResult:
    return RegistrationResult(
        homography=np.eye(3, dtype=np.float64) if H is None and status != RegistrationStatus.FAILED else H,
        status=status,
        algorithm_used="SYNTHETIC_TEST",
        cad_keypoints=100,
        real_keypoints=100,
        good_matches=50,
        inlier_count=45,
        inlier_ratio=0.90,
        median_reproj_error=0.5,
        edge_overlap=0.85,
        cad_to_real_support=0.85,
        real_to_cad_support=0.85,
        symmetric_edge_overlap=0.85,
        projection_in_bounds_ratio=1.0,
        boundary_clipping_ratio=0.0,
        spatial_coverage=0.80,
        ecc_converged=True,
        ecc_correlation=0.80,
        alignment_confidence=conf,
        diagnostic_explanation="Synthetic test registration",
    )


def _draw_bolt_assembly(h: int = 300, w: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic CAD image and stencil mask with a plate and 2 bolts."""
    cad = np.full((h, w, 3), 230, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Plate (#1)
    cv2.rectangle(cad, (40, 40), (360, 260), (130, 135, 140), -1)
    cv2.rectangle(cad, (40, 40), (360, 260), (40, 40, 40), 2)
    cv2.rectangle(mask, (40, 40), (360, 260), 1, -1)

    # Bolt 1 (#2) at (120, 150)
    cv2.circle(cad, (120, 150), 26, (90, 95, 100), -1)
    cv2.circle(cad, (120, 150), 26, (25, 25, 25), 2)
    cv2.circle(cad, (120, 150), 12, (200, 200, 200), 2)
    cv2.circle(mask, (120, 150), 26, 2, -1)

    # Bolt 2 (#3) at (280, 150)
    cv2.circle(cad, (280, 150), 26, (90, 95, 100), -1)
    cv2.circle(cad, (280, 150), 26, (25, 25, 25), 2)
    cv2.circle(cad, (280, 150), 12, (200, 200, 200), 2)
    cv2.circle(mask, (280, 150), 26, 3, -1)

    return cad, mask


def _build_manifest(tmp_path: Path, mask: np.ndarray, entries: list[dict], top_key: str = "Mask"):
    mask_path = tmp_path / "Mask.bmp"
    cv2.imwrite(str(mask_path), mask)
    json_path = tmp_path / "map.json"
    json_path.write_text(json.dumps({top_key: entries}), encoding="utf-8")
    return parse_cad_assembly("SynthDS", json_path, mask_path)


def test_present_and_missing_components(tmp_path: Path) -> None:
    """Clearly present components -> PRESENT; painted-over absent bolt -> MISSING."""
    cad, mask = _draw_bolt_assembly()
    real = cad.copy()
    # Paint over Bolt 2 (#3) with flat plate color to simulate removal
    cv2.circle(real, (280, 150), 30, (130, 135, 140), -1)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "side_cover", "StencilValue": 1},
            {"NodeId": 0, "Name": "M10_nuts_1", "StencilValue": 2},
            {"NodeId": 0, "Name": "M10_nuts_2", "StencilValue": 3},
        ],
    )
    summary = verify_components(manifest, cad, real, _make_reg())

    by_id = {c.stencil_value: c for c in summary.components}
    assert by_id[1].status == ComponentStatus.PRESENT
    assert by_id[2].status == ComponentStatus.PRESENT
    assert by_id[3].status == ComponentStatus.MISSING
    assert summary.present_count == 2
    assert summary.missing_count == 1


def test_shifted_component_within_local_search(tmp_path: Path) -> None:
    """A component shifted by 10px (simulating 3D parallax) is still detected as PRESENT."""
    cad, mask = _draw_bolt_assembly()
    real = cad.copy()
    # Erase Bolt 2 at (280, 150) and redraw shifted by (+10, +6)
    cv2.circle(real, (280, 150), 30, (130, 135, 140), -1)
    cv2.circle(real, (290, 156), 26, (90, 95, 100), -1)
    cv2.circle(real, (290, 156), 26, (25, 25, 25), 2)
    cv2.circle(real, (290, 156), 12, (200, 200, 200), 2)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "large_washer_1", "StencilValue": 2},
            {"NodeId": 0, "Name": "large_washer_2", "StencilValue": 3},
        ],
    )
    summary = verify_components(manifest, cad, real, _make_reg())
    b2 = [c for c in summary.components if c.stencil_value == 3][0]
    assert b2.status == ComponentStatus.PRESENT
    assert b2.local_displacement_px is not None
    assert 6.0 <= b2.local_displacement_px <= 18.0


def test_glare_and_shadow_cause_uncertain(tmp_path: Path) -> None:
    """Extreme glare or deep shadow marks component UNCERTAIN rather than MISSING."""
    cad, mask = _draw_bolt_assembly()
    real = cad.copy()
    # Severe glare over Bolt 1 (#2)
    cv2.circle(real, (120, 150), 32, (255, 255, 255), -1)
    # Deep shadow over Bolt 2 (#3)
    cv2.circle(real, (280, 150), 32, (5, 5, 5), -1)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "M8_nuts_1", "StencilValue": 2},
            {"NodeId": 0, "Name": "M8_nuts_2", "StencilValue": 3},
        ],
    )
    summary = verify_components(manifest, cad, real, _make_reg())
    by_id = {c.stencil_value: c for c in summary.components}
    assert by_id[2].status == ComponentStatus.UNCERTAIN
    assert by_id[3].status == ComponentStatus.UNCERTAIN
    assert not by_id[2].visibility.is_observable
    assert not by_id[3].visibility.is_observable


def test_weak_and_failed_registration_propagation(tmp_path: Path) -> None:
    """FAILED registration -> all valid parts UNCERTAIN; LOW_CONFIDENCE -> never MISSING."""
    cad, mask = _draw_bolt_assembly()
    real = cad.copy()
    cv2.circle(real, (280, 150), 30, (130, 135, 140), -1)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "M10_nuts_1", "StencilValue": 2},
            {"NodeId": 0, "Name": "M10_nuts_2", "StencilValue": 3},
        ],
    )

    s_fail = verify_components(manifest, cad, real, _make_reg(RegistrationStatus.FAILED, H=None, conf=0.0))
    assert s_fail.overall_status == "REGISTRATION_FAILED"
    assert all(c.status == ComponentStatus.UNCERTAIN for c in s_fail.components)

    s_low = verify_components(manifest, cad, real, _make_reg(RegistrationStatus.LOW_CONFIDENCE, conf=0.40))
    assert s_low.missing_count == 0
    by_id = {c.stencil_value: c for c in s_low.components}
    assert by_id[3].status == ComponentStatus.UNCERTAIN


def test_partial_occlusion_and_low_contrast(tmp_path: Path) -> None:
    """Partial occlusion or washed-out low contrast produces lower confidence or UNCERTAIN."""
    cad, mask = _draw_bolt_assembly()
    real = cad.copy()
    # Occlude ~72% of Bolt 1 with a flat bar
    cv2.rectangle(real, (90, 120), (150, 164), (130, 135, 140), -1)
    # Wash out contrast on Bolt 2
    roi = real[120:180, 250:310].astype(np.float32)
    real[120:180, 250:310] = np.clip(132.0 + 0.15 * (roi - 132.0), 0, 255).astype(np.uint8)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "M10_nuts_1", "StencilValue": 2},
            {"NodeId": 0, "Name": "M10_nuts_2", "StencilValue": 3},
        ],
    )
    summary = verify_components(manifest, cad, real, _make_reg())
    by_id = {c.stencil_value: c for c in summary.components}
    assert by_id[2].status in (ComponentStatus.UNCERTAIN, ComponentStatus.MISSING)
    assert by_id[3].signals.local_contrast < 0.45


def test_ambiguous_neighboring_components_competing_peaks(tmp_path: Path) -> None:
    """Identical neighboring bolts within search window trigger competing_peak_ratio > 0.85."""
    cad = np.full((240, 320, 3), 200, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)
    for cx in (120, 150):
        cv2.circle(cad, (cx, 120), 10, (70, 70, 70), -1)
        cv2.circle(cad, (cx, 120), 10, (20, 20, 20), 2)
    cv2.circle(mask, (120, 120), 10, 1, -1)

    manifest = _build_manifest(tmp_path, mask, [{"NodeId": 0, "Name": "M8_nuts_1", "StencilValue": 1}])
    cfg = ComponentDetectionConfig(
        min_search_radius_px=35,
        max_search_radius_px=40,
        competing_peak_ratio_threshold=0.85,
    )
    summary = verify_components(manifest, cad, cad.copy(), _make_reg(), config=cfg)
    assert summary.components[0].signals.competing_peak_ratio >= 0.85


def test_empty_fragmented_unmapped_and_multi_schema(tmp_path: Path) -> None:
    """Empty masks -> MASK_ANOMALY; fragmented masks & different JSON schemas are preserved."""
    cad, mask = _draw_bolt_assembly()
    # Fragment stencil #2 into two regions and add unmapped stencil #99
    mask[60:80, 60:80] = 2
    mask[200:220, 60:80] = 99

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "frag_nut", "StencilValue": 2},
            {"NodeId": 0, "Name": "bolt_2", "StencilValue": 3},
            {"NodeId": 0, "Name": "empty_part", "StencilValue": 9},
        ],
        top_key="0000_00.bmp",
    )
    assert manifest.unmapped_mask_values == [99]
    summary = verify_components(manifest, cad, cad.copy(), _make_reg())
    by_id = {c.stencil_value: c for c in summary.components}
    assert by_id[9].status == ComponentStatus.MASK_ANOMALY
    assert by_id[2].connected_components >= 2
    assert summary.mask_anomalies == 1


def test_multi_fragment_all_present_and_tiny_noise(tmp_path: Path) -> None:
    """Multiple significant fragments all present -> PRESENT; tiny 4px noise speck ignored."""
    cad, mask = _draw_bolt_assembly()
    # Add a second significant fragment for stencil #2 (around (200, 100)) and a 2x2 noise speck
    cv2.circle(cad, (200, 90), 20, (90, 95, 100), -1)
    cv2.circle(cad, (200, 90), 20, (25, 25, 25), 2)
    cv2.circle(mask, (200, 90), 20, 2, -1)
    mask[50:52, 50:52] = 2  # 4px noise speck (< 12px min_fragment_area_px)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "split_nut", "StencilValue": 2},
            {"NodeId": 0, "Name": "M10_nuts_2", "StencilValue": 3},
        ],
    )
    summary = verify_components(manifest, cad, cad.copy(), _make_reg())
    by_id = {c.stencil_value: c for c in summary.components}
    split_comp = by_id[2]
    assert split_comp.status == ComponentStatus.PRESENT
    assert len(split_comp.fragments) == 2  # 4px noise speck filtered out


def test_one_missing_fragment_in_multi_fragment_component(tmp_path: Path) -> None:
    """One major fragment missing out of two equal fragments triggers UNCERTAIN disagreement."""
    cad, mask = _draw_bolt_assembly()
    cv2.circle(cad, (200, 90), 26, (90, 95, 100), -1)
    cv2.circle(cad, (200, 90), 26, (25, 25, 25), 2)
    cv2.circle(mask, (200, 90), 26, 2, -1)

    real = cad.copy()
    # Erase the second fragment at (200, 90)
    cv2.circle(real, (200, 90), 30, (130, 135, 140), -1)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "split_nut", "StencilValue": 2},
            {"NodeId": 0, "Name": "M10_nuts_2", "StencilValue": 3},
        ],
    )
    summary = verify_components(manifest, cad, real, _make_reg())
    split_comp = [c for c in summary.components if c.stencil_value == 2][0]
    assert split_comp.status == ComponentStatus.UNCERTAIN
    frag_statuses = {f.status for f in split_comp.fragments}
    assert ComponentStatus.PRESENT in frag_statuses
    assert ComponentStatus.MISSING in frag_statuses


def test_empty_mounting_hole_vs_actual_bolt(tmp_path: Path) -> None:
    """Empty dark mounting hole with circular rim is classified MISSING, while actual bolt is PRESENT."""
    cad, mask = _draw_bolt_assembly()
    # Add hex-like interior facets to Bolt 1 (#2) and Bolt 2 (#3) in CAD
    for cx in (120, 280):
        cv2.circle(cad, (cx, 150), 10, (195, 195, 195), -1)
        cv2.line(cad, (cx - 14, 150), (cx + 14, 150), (30, 30, 30), 2)
        cv2.line(cad, (cx, 136), (cx, 164), (30, 30, 30), 2)

    real = cad.copy()
    # Replace Bolt 2 (#3) with an empty mounting hole (r=24): circular rim + flat darker core
    cv2.circle(real, (280, 150), 28, (130, 135, 140), -1)
    cv2.circle(real, (280, 150), 24, (95, 98, 102), -1)
    cv2.circle(real, (280, 150), 24, (80, 82, 85), 1)

    manifest = _build_manifest(
        tmp_path,
        mask,
        [
            {"NodeId": 0, "Name": "plate", "StencilValue": 1},
            {"NodeId": 0, "Name": "Bolts_M8_1", "StencilValue": 2},
            {"NodeId": 0, "Name": "Bolts_M8_2", "StencilValue": 3},
        ],
    )
    summary = verify_components(manifest, cad, real, _make_reg())
    by_id = {c.stencil_value: c for c in summary.components}
    assert by_id[2].status == ComponentStatus.PRESENT
    assert by_id[3].status == ComponentStatus.MISSING
    assert by_id[3].signals.grad_ncc < 0.25

