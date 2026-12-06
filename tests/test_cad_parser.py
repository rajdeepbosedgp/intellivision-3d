"""Automated unit tests for engine.cad_parser and dataset schema handling."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.cad_parser import (
    CADParserError,
    load_json_mapping,
    parse_cad_assembly,
)
from engine.config import ComponentFamily, MaskValidationConfig


def _write_synthetic_mask(path: Path, array: np.ndarray) -> None:
    cv2.imwrite(str(path), array)


def test_json_different_top_level_structures(tmp_path: Path) -> None:
    """Parser must handle arbitrary dict keys and direct top-level lists."""
    entries = [{"NodeId": 0, "Name": "box", "StencilValue": 1}]

    p1 = tmp_path / "dict_key_a.json"
    p1.write_text(json.dumps({"Mask_00_00.bmp": entries}), encoding="utf-8")
    key1, out1 = load_json_mapping(p1)
    assert key1 == "Mask_00_00.bmp"
    assert len(out1) == 1

    p2 = tmp_path / "dict_key_b.json"
    p2.write_text(json.dumps({"0000_00.bmp": entries}), encoding="utf-8")
    key2, out2 = load_json_mapping(p2)
    assert key2 == "0000_00.bmp"
    assert len(out2) == 1

    p3 = tmp_path / "root_list.json"
    p3.write_text(json.dumps(entries), encoding="utf-8")
    key3, out3 = load_json_mapping(p3)
    assert key3 == "<root_list>"
    assert len(out3) == 1


def test_valid_mask_extraction_and_manifest(tmp_path: Path) -> None:
    """Valid mask regions yield accurate areas, bounding boxes, centroids, and families."""
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[10:30, 20:50] = 1  # 20x30 = 600 px
    mask[60:70, 80:90] = 2  # 10x10 = 100 px
    mask_path = tmp_path / "Mask.bmp"
    _write_synthetic_mask(mask_path, mask)

    cad = np.full((100, 120, 3), 200, dtype=np.uint8)
    cad_path = tmp_path / "FG.png"
    cv2.imwrite(str(cad_path), cad)

    json_path = tmp_path / "map.json"
    json_path.write_text(
        json.dumps(
            {
                "custom_key": [
                    {"NodeId": 0, "Name": "side_cover", "StencilValue": 1},
                    {"NodeId": 0, "Name": "M10_nuts_1", "StencilValue": 2},
                ]
            }
        ),
        encoding="utf-8",
    )

    manifest = parse_cad_assembly(
        dataset_name="SyntheticTest",
        json_path=json_path,
        mask_path=mask_path,
        cad_image_path=cad_path,
    )

    assert manifest.total_json_entries == 2
    assert manifest.valid_component_count == 2
    assert manifest.anomaly_component_count == 0
    assert not manifest.dimension_mismatch
    assert manifest.unmapped_mask_values == []

    c1, c2 = manifest.components
    assert c1.pixel_area == 600
    assert c1.bbox == (20, 10, 30, 20)
    assert c1.family == ComponentFamily.STRUCTURAL
    assert c2.pixel_area == 100
    assert c2.family == ComponentFamily.NUT_BOLT


def test_empty_mask_and_unmapped_pixel_values(tmp_path: Path) -> None:
    """Empty stencil masks are flagged as MASK_ANOMALY; unmapped mask pixels are reported."""
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    mask[40:50, 40:50] = 99  # Unmapped in JSON
    mask_path = tmp_path / "Mask.bmp"
    _write_synthetic_mask(mask_path, mask)

    json_path = tmp_path / "map.json"
    json_path.write_text(
        json.dumps(
            {
                "Mask": [
                    {"NodeId": 0, "Name": "large_washer_1", "StencilValue": 1},
                    {"NodeId": 0, "Name": "missing_in_mask_nut", "StencilValue": 2},
                ]
            }
        ),
        encoding="utf-8",
    )

    manifest = parse_cad_assembly("AnomalyTest", json_path, mask_path)
    assert manifest.valid_component_count == 1
    assert manifest.anomaly_component_count == 1
    assert manifest.unmapped_mask_values == [99]

    empty_comp = manifest.components[1]
    assert not empty_comp.mask_valid
    assert "EMPTY_MASK" in empty_comp.anomalies


def test_multiple_connected_regions_fragmentation(tmp_path: Path) -> None:
    """Multiple significant disconnected regions for one stencil trigger FRAGMENTED_MASK."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:15, 10:15] = 5  # 25 px
    mask[70:75, 70:75] = 5  # 25 px (0.5% of image -> stays UNKNOWN)
    mask_path = tmp_path / "Mask.bmp"
    _write_synthetic_mask(mask_path, mask)

    json_path = tmp_path / "map.json"
    json_path.write_text(
        json.dumps([{"NodeId": 0, "Name": "mystery_part", "StencilValue": 5}]),
        encoding="utf-8",
    )

    manifest = parse_cad_assembly(
        "FragTest",
        json_path,
        mask_path,
        config=MaskValidationConfig(),
    )
    comp = manifest.components[0]
    assert comp.connected_components == 2
    assert comp.significant_components == 2
    assert any(a.startswith("FRAGMENTED_MASK") for a in comp.anomalies)
    assert comp.family == ComponentFamily.UNKNOWN


def test_invalid_paths_raise_explicit_error(tmp_path: Path) -> None:
    """Missing JSON, mask, or CAD image paths must raise CADParserError."""
    valid_json = tmp_path / "ok.json"
    valid_json.write_text(json.dumps([{"Name": "x", "StencilValue": 1}]), encoding="utf-8")
    valid_mask = tmp_path / "ok.bmp"
    _write_synthetic_mask(valid_mask, np.ones((20, 20), dtype=np.uint8))

    with pytest.raises(CADParserError):
        parse_cad_assembly("BadJSON", tmp_path / "nope.json", valid_mask)

    with pytest.raises(CADParserError):
        parse_cad_assembly("BadMask", valid_json, tmp_path / "nope.bmp")

    with pytest.raises(CADParserError):
        parse_cad_assembly("BadCAD", valid_json, valid_mask, tmp_path / "nope.png")


def test_single_active_channel_bgr_mask(tmp_path: Path) -> None:
    """3-channel mask with stencil values in a single channel (e.g. Red ch2) is supported."""
    bgr_mask = np.zeros((60, 60, 3), dtype=np.uint8)
    bgr_mask[10:30, 10:30, 2] = 7  # 400 px in Red channel
    mask_path = tmp_path / "RedStencil.bmp"
    cv2.imwrite(str(mask_path), bgr_mask)

    json_path = tmp_path / "map.json"
    json_path.write_text(
        json.dumps({"Mask": [{"NodeId": 0, "Name": "Large_washer-1", "StencilValue": 7}]}),
        encoding="utf-8",
    )

    manifest = parse_cad_assembly("RedChannelTest", json_path, mask_path)
    assert manifest.valid_component_count == 1
    assert manifest.components[0].pixel_area == 400
    assert manifest.components[0].family == ComponentFamily.WASHER
