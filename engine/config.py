"""Configuration, component family rules, and status definitions for INTELLIVISION 3D."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_NAME: str = "INTELLIVISION 3D"
PROJECT_TAGLINE: str = "AI-Powered CAD-to-Reality Assembly Inspection System"

WORKSPACE_ROOT: Path = Path(__file__).resolve().parent.parent
OUTPUTS_DIR: Path = WORKSPACE_ROOT / "outputs"
FORENSICS_DIR: Path = OUTPUTS_DIR / "forensics"


class ComponentStatus(str, Enum):
    """Five-state verification status for each CAD-mapped component."""

    PRESENT = "PRESENT"
    MISSING = "MISSING"
    UNCERTAIN = "UNCERTAIN"
    MISPLACED = "MISPLACED"
    MASK_ANOMALY = "MASK_ANOMALY"


class ComponentFamily(str, Enum):
    """Extensible geometric/functional component families."""

    STRUCTURAL = "STRUCTURAL"
    WASHER = "WASHER"
    NUT_BOLT = "NUT_BOLT"
    UNKNOWN = "UNKNOWN"


# BGR colors for OpenCV visualization (consistent across overlays & UI)
STATUS_COLORS_BGR: Dict[ComponentStatus, Tuple[int, int, int]] = {
    ComponentStatus.PRESENT: (72, 199, 116),       # Green
    ComponentStatus.MISSING: (72, 72, 235),        # Red
    ComponentStatus.UNCERTAIN: (45, 179, 245),     # Amber
    ComponentStatus.MISPLACED: (235, 140, 52),     # Blue/Orange highlight
    ComponentStatus.MASK_ANOMALY: (160, 160, 160), # Neutral Grey
}


@dataclass(frozen=True)
class FamilyVerificationParams:
    """Configurable verification weights and thresholds per component family.

    NOTE: Default thresholds below are unvalidated initial hypotheses only.
    They must be calibrated empirically against dataset diagnostic distributions
    in Phase 3 before reporting any inspection performance.
    """

    w_grad_ncc: float
    w_edge_overlap: float
    w_hog_sim: float
    w_local_contrast: float
    present_threshold_hypothesis: float
    missing_threshold_hypothesis: float
    search_radius_scale: float
    min_search_radius_px: int


DEFAULT_FAMILY_PARAMS: Dict[ComponentFamily, FamilyVerificationParams] = {
    ComponentFamily.STRUCTURAL: FamilyVerificationParams(
        w_grad_ncc=0.35,
        w_edge_overlap=0.30,
        w_hog_sim=0.20,
        w_local_contrast=0.15,
        present_threshold_hypothesis=0.60,
        missing_threshold_hypothesis=0.35,
        search_radius_scale=0.12,
        min_search_radius_px=15,
    ),
    ComponentFamily.WASHER: FamilyVerificationParams(
        w_grad_ncc=0.30,
        w_edge_overlap=0.35,
        w_hog_sim=0.20,
        w_local_contrast=0.15,
        present_threshold_hypothesis=0.58,
        missing_threshold_hypothesis=0.35,
        search_radius_scale=0.35,
        min_search_radius_px=14,
    ),
    ComponentFamily.NUT_BOLT: FamilyVerificationParams(
        w_grad_ncc=0.30,
        w_edge_overlap=0.30,
        w_hog_sim=0.25,
        w_local_contrast=0.15,
        present_threshold_hypothesis=0.58,
        missing_threshold_hypothesis=0.35,
        search_radius_scale=0.40,
        min_search_radius_px=14,
    ),
    ComponentFamily.UNKNOWN: FamilyVerificationParams(
        w_grad_ncc=0.30,
        w_edge_overlap=0.30,
        w_hog_sim=0.25,
        w_local_contrast=0.15,
        present_threshold_hypothesis=0.60,
        missing_threshold_hypothesis=0.35,
        search_radius_scale=0.25,
        min_search_radius_px=15,
    ),
}


@dataclass
class MaskValidationConfig:
    """Thresholds for CAD mask integrity and fragmentation checks."""

    min_valid_area_px: int = 16
    fragmentation_min_region_px: int = 10
    fragmentation_secondary_ratio: float = 0.05
    manual_family_overrides: Dict[str, ComponentFamily] = field(default_factory=dict)


# Keyword rules evaluated in order; geometric features act as a fallback/corroboration.
FAMILY_KEYWORD_RULES: List[Tuple[ComponentFamily, Tuple[str, ...]]] = [
    (ComponentFamily.WASHER, ("washer",)),
    (ComponentFamily.NUT_BOLT, ("nut", "bolt", "screw", "fastener", "hex")),
    (ComponentFamily.STRUCTURAL, ("box", "cover", "plate", "bracket", "housing", "frame", "base")),
]
