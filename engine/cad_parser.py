"""Schema-agnostic CAD parser and mask analyzer for INTELLIVISION 3D."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from engine.config import (
    FAMILY_KEYWORD_RULES,
    ComponentFamily,
    MaskValidationConfig,
)


class CADParserError(Exception):
    """Raised when CAD JSON, mask, or image files cannot be parsed."""


@dataclass
class ComponentRecord:
    """Structured metadata and geometry for a single CAD-mapped component."""

    component_id: str
    name: str
    stencil_value: int
    node_id: Optional[int]
    pixel_area: int
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid: Tuple[float, float]    # (cx, cy)
    width: int
    height: int
    aspect_ratio: float
    connected_components: int
    significant_components: int
    external_contours: int
    internal_contours: int
    family: ComponentFamily
    family_source: str  # "override", "name_rule", "geometry", or "unclassified"
    mask_valid: bool
    anomalies: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize component record to a JSON-compatible dictionary."""
        data = asdict(self)
        data["family"] = self.family.value
        data["bbox"] = list(self.bbox)
        data["centroid"] = [round(self.centroid[0], 2), round(self.centroid[1], 2)]
        data["aspect_ratio"] = round(self.aspect_ratio, 4)
        return data


@dataclass
class DatasetPaths:
    """Dynamically discovered file paths for a CAD-to-Reality dataset."""

    dataset_name: str
    root_dir: Path
    json_path: Path
    mask_path: Path
    cad_image_path: Optional[Path]
    real_image_paths: List[Path]


@dataclass
class AssemblyManifest:
    """Complete parsed CAD manifest, validation audit, and extracted mask."""

    dataset_name: str
    json_path: str
    json_top_level_key: str
    mask_path: str
    cad_image_path: Optional[str]
    mask_shape: Tuple[int, int]
    cad_image_shape: Optional[Tuple[int, int]]
    total_json_entries: int
    valid_component_count: int
    anomaly_component_count: int
    duplicate_stencil_values: List[int]
    duplicate_names: List[str]
    unmapped_mask_values: List[int]
    dimension_mismatch: bool
    components: List[ComponentRecord]
    mask_array: np.ndarray = field(repr=False)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize manifest metadata (excluding raw mask array) to JSON-ready dict."""
        return {
            "dataset_name": self.dataset_name,
            "json_path": self.json_path,
            "json_top_level_key": self.json_top_level_key,
            "mask_path": self.mask_path,
            "cad_image_path": self.cad_image_path,
            "mask_shape": list(self.mask_shape),
            "cad_image_shape": list(self.cad_image_shape) if self.cad_image_shape else None,
            "total_json_entries": self.total_json_entries,
            "valid_component_count": self.valid_component_count,
            "anomaly_component_count": self.anomaly_component_count,
            "duplicate_stencil_values": self.duplicate_stencil_values,
            "duplicate_names": self.duplicate_names,
            "unmapped_mask_values": self.unmapped_mask_values,
            "dimension_mismatch": self.dimension_mismatch,
            "components": [c.to_dict() for c in self.components],
        }


def _slugify(name: str, stencil_value: int) -> str:
    """Create a deterministic, filesystem-safe component identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return f"s{stencil_value:03d}_{cleaned}" if cleaned else f"s{stencil_value:03d}_part"


def load_json_mapping(json_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """Load component mapping from JSON regardless of top-level key structure.

    Supports:
      1. Dict mapping an arbitrary key (e.g. 'Mask_00_00.bmp' or '0000_00.bmp') to a list.
      2. Direct top-level list of component dictionaries.
    """
    if not json_path.exists():
        raise CADParserError(f"JSON mapping file not found: {json_path}")

    try:
        with json_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise CADParserError(f"Invalid JSON in {json_path}: {exc}") from exc

    if isinstance(raw, list):
        return "<root_list>", raw

    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, list):
                return str(key), value
        raise CADParserError(
            f"JSON dictionary in {json_path} does not contain a component list."
        )

    raise CADParserError(f"Unsupported JSON root type {type(raw).__name__} in {json_path}")


def load_mask_image(mask_path: Path) -> np.ndarray:
    """Load a segmentation mask as a single-channel integer array."""
    if not mask_path.exists():
        raise CADParserError(f"Mask file not found: {mask_path}")

    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise CADParserError(f"Failed to decode mask image: {mask_path}")

    if mask.ndim == 2:
        return mask

    if mask.ndim == 3:
        # Handle grayscale stored as 3-channel BGR/BGRA
        if np.array_equal(mask[:, :, 0], mask[:, :, 1]) and np.array_equal(
            mask[:, :, 0], mask[:, :, 2]
        ):
            return mask[:, :, 0]

        # Handle single-channel stencil encoded in one BGR channel (e.g., Red channel ch2)
        non_zero_channels = [c for c in range(3) if np.any(mask[:, :, c] != 0)]
        if len(non_zero_channels) == 1:
            return mask[:, :, non_zero_channels[0]]

        raise CADParserError(
            f"Mask {mask_path} has multiple active channels (shape={mask.shape}); "
            "expected single-channel or single-active-channel stencil mask."
        )

    raise CADParserError(f"Unsupported mask dimensions {mask.shape} in {mask_path}")


def classify_component_family(
    name: str,
    pixel_area: int,
    mask_total_area: int,
    aspect_ratio: float,
    internal_contours: int,
    config: MaskValidationConfig,
) -> Tuple[ComponentFamily, str]:
    """Classify a component into a family using overrides, name rules, and geometry."""
    if name in config.manual_family_overrides:
        return config.manual_family_overrides[name], "override"

    lowered = name.lower()
    for family, keywords in FAMILY_KEYWORD_RULES:
        if any(kw in lowered for kw in keywords):
            return family, "name_rule"

    # Geometric fallback only when mask has valid area
    if pixel_area > 0 and mask_total_area > 0:
        area_fraction = pixel_area / float(mask_total_area)
        if area_fraction >= 0.03:
            return ComponentFamily.STRUCTURAL, "geometry"
        if internal_contours >= 1 and 0.65 <= aspect_ratio <= 1.55:
            return ComponentFamily.WASHER, "geometry"

    return ComponentFamily.UNKNOWN, "unclassified"


def analyze_component_mask(
    entry: Dict[str, Any],
    mask: np.ndarray,
    mask_total_area: int,
    config: MaskValidationConfig,
) -> ComponentRecord:
    """Extract geometry, contours, connectivity, and anomalies for one JSON entry."""
    if "Name" not in entry or "StencilValue" not in entry:
        raise CADParserError(f"Component entry missing 'Name' or 'StencilValue': {entry}")

    name = str(entry["Name"])
    stencil_value = int(entry["StencilValue"])
    node_id = int(entry["NodeId"]) if "NodeId" in entry and entry["NodeId"] is not None else None
    component_id = _slugify(name, stencil_value)

    binary = (mask == stencil_value).astype(np.uint8)
    pixel_area = int(np.count_nonzero(binary))
    anomalies: List[str] = []

    if pixel_area == 0:
        anomalies.append("EMPTY_MASK")
        family, family_source = classify_component_family(
            name=name,
            pixel_area=0,
            mask_total_area=mask_total_area,
            aspect_ratio=0.0,
            internal_contours=0,
            config=config,
        )
        return ComponentRecord(
            component_id=component_id,
            name=name,
            stencil_value=stencil_value,
            node_id=node_id,
            pixel_area=0,
            bbox=(0, 0, 0, 0),
            centroid=(0.0, 0.0),
            width=0,
            height=0,
            aspect_ratio=0.0,
            connected_components=0,
            significant_components=0,
            external_contours=0,
            internal_contours=0,
            family=family,
            family_source=family_source,
            mask_valid=False,
            anomalies=anomalies,
        )

    # Connected components (excluding background label 0)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cc_count = max(0, num_labels - 1)
    region_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    significant_regions = [
        a
        for a in region_areas
        if a >= config.fragmentation_min_region_px
        and a >= pixel_area * config.fragmentation_secondary_ratio
    ]

    if cc_count > 1 and len(significant_regions) > 1:
        anomalies.append(f"FRAGMENTED_MASK:{len(significant_regions)}_regions")

    if pixel_area < config.min_valid_area_px:
        anomalies.append(f"TINY_MASK:{pixel_area}px")

    # Overall bounding box & centroid across all pixels of this stencil
    ys, xs = np.nonzero(binary)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    w = x_max - x_min + 1
    h = y_max - y_min + 1
    cx = float(xs.mean())
    cy = float(ys.mean())
    aspect_ratio = float(w) / float(h) if h > 0 else 0.0

    # External and internal contours (holes)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    ext_count = 0
    int_count = 0
    if hierarchy is not None and len(contours) > 0:
        for h_entry in hierarchy[0]:
            # hierarchy[0][i] = [Next, Previous, First_Child, Parent]
            if h_entry[3] == -1:
                ext_count += 1
            else:
                int_count += 1

    family, family_source = classify_component_family(
        name=name,
        pixel_area=pixel_area,
        mask_total_area=mask_total_area,
        aspect_ratio=aspect_ratio,
        internal_contours=int_count,
        config=config,
    )

    mask_valid = pixel_area >= config.min_valid_area_px

    return ComponentRecord(
        component_id=component_id,
        name=name,
        stencil_value=stencil_value,
        node_id=node_id,
        pixel_area=pixel_area,
        bbox=(x_min, y_min, w, h),
        centroid=(cx, cy),
        width=w,
        height=h,
        aspect_ratio=aspect_ratio,
        connected_components=cc_count,
        significant_components=len(significant_regions),
        external_contours=ext_count,
        internal_contours=int_count,
        family=family,
        family_source=family_source,
        mask_valid=mask_valid,
        anomalies=anomalies,
    )


def parse_cad_assembly(
    dataset_name: str,
    json_path: Path,
    mask_path: Path,
    cad_image_path: Optional[Path] = None,
    config: Optional[MaskValidationConfig] = None,
) -> AssemblyManifest:
    """Parse CAD JSON + segmentation mask into a validated AssemblyManifest."""
    cfg = config or MaskValidationConfig()
    top_key, entries = load_json_mapping(json_path)
    mask = load_mask_image(mask_path)

    cad_shape: Optional[Tuple[int, int]] = None
    dimension_mismatch = False
    if cad_image_path is not None:
        if not cad_image_path.exists():
            raise CADParserError(f"CAD reference image not found: {cad_image_path}")
        cad_img = cv2.imread(str(cad_image_path), cv2.IMREAD_COLOR)
        if cad_img is None:
            raise CADParserError(f"Failed to decode CAD image: {cad_image_path}")
        cad_shape = (int(cad_img.shape[0]), int(cad_img.shape[1]))
        dimension_mismatch = cad_shape != (int(mask.shape[0]), int(mask.shape[1]))

    mask_total_area = int(mask.shape[0] * mask.shape[1])

    # Track duplicates
    seen_stencils: Dict[int, int] = {}
    seen_names: Dict[str, int] = {}
    for e in entries:
        sv = int(e.get("StencilValue", -1))
        nm = str(e.get("Name", ""))
        seen_stencils[sv] = seen_stencils.get(sv, 0) + 1
        seen_names[nm] = seen_names.get(nm, 0) + 1

    duplicate_stencils = sorted(sv for sv, cnt in seen_stencils.items() if cnt > 1)
    duplicate_names = sorted(nm for nm, cnt in seen_names.items() if cnt > 1)

    components: List[ComponentRecord] = []
    for entry in entries:
        rec = analyze_component_mask(
            entry=entry,
            mask=mask,
            mask_total_area=mask_total_area,
            config=cfg,
        )
        if rec.stencil_value in duplicate_stencils:
            rec.anomalies.append("DUPLICATE_STENCIL_VALUE")
        if rec.name in duplicate_names:
            rec.anomalies.append("DUPLICATE_NAME")
        components.append(rec)

    mapped_stencils = {c.stencil_value for c in components}
    unique_mask_values = {int(v) for v in np.unique(mask) if int(v) > 0}
    unmapped_mask_values = sorted(unique_mask_values - mapped_stencils)

    valid_count = sum(1 for c in components if c.mask_valid)
    anomaly_count = sum(1 for c in components if not c.mask_valid or len(c.anomalies) > 0)

    return AssemblyManifest(
        dataset_name=dataset_name,
        json_path=str(json_path),
        json_top_level_key=top_key,
        mask_path=str(mask_path),
        cad_image_path=str(cad_image_path) if cad_image_path else None,
        mask_shape=(int(mask.shape[0]), int(mask.shape[1])),
        cad_image_shape=cad_shape,
        total_json_entries=len(entries),
        valid_component_count=valid_count,
        anomaly_component_count=anomaly_count,
        duplicate_stencil_values=duplicate_stencils,
        duplicate_names=duplicate_names,
        unmapped_mask_values=unmapped_mask_values,
        dimension_mismatch=dimension_mismatch,
        components=components,
        mask_array=mask,
    )


def discover_datasets(workspace_root: Path) -> List[DatasetPaths]:
    """Dynamically discover CAD-to-Reality datasets in a workspace directory.

    Identifies any directory containing a JSON mapping and a mask file without
    hardcoding dataset folder names or image filenames.
    """
    datasets: List[DatasetPaths] = []
    ignore_dirs = {".venv", ".git", "outputs", "engine", "app", "scripts", "tests", "architecture", "__pycache__"}

    candidate_dirs: List[Path] = [workspace_root]
    for p in sorted(workspace_root.rglob("*")):
        if p.is_dir() and not any(part in ignore_dirs for part in p.parts):
            candidate_dirs.append(p)

    for folder in candidate_dirs:
        json_files = sorted(folder.glob("*.json"))
        bmp_masks = sorted(folder.glob("*Mask*.bmp")) or sorted(folder.glob("*.bmp"))
        if not json_files or not bmp_masks:
            continue

        json_path = json_files[0]
        mask_path = bmp_masks[0]

        cad_candidates = sorted(folder.glob("FG_*.png")) + sorted(folder.glob("*CAD*.png"))
        cad_path = cad_candidates[0] if cad_candidates else None

        real_candidates = (
            sorted(folder.glob("BG_*.png"))
            + sorted(folder.glob("*Real*.png"))
            + sorted(folder.glob("*Real*.jpg"))
            + sorted(folder.glob("*Real*.jpeg"))
        )
        # Deduplicate while preserving order
        seen_real: set[Path] = set()
        real_paths: List[Path] = []
        for rp in real_candidates:
            if rp not in seen_real:
                seen_real.add(rp)
                real_paths.append(rp)

        ds_name = "Dataset1" if folder == workspace_root else folder.name
        datasets.append(
            DatasetPaths(
                dataset_name=ds_name,
                root_dir=folder,
                json_path=json_path,
                mask_path=mask_path,
                cad_image_path=cad_path,
                real_image_paths=real_paths,
            )
        )

    return datasets
