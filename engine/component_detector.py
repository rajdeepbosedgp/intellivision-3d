"""Explainable fragment-aware component presence verification engine for INTELLIVISION 3D."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from engine.cad_parser import AssemblyManifest
from engine.config import (
    DEFAULT_FAMILY_PARAMS,
    PROJECT_NAME,
    STATUS_COLORS_BGR,
    ComponentDetectionConfig,
    ComponentFamily,
    ComponentStatus,
    FamilyVerificationParams,
    RegistrationStatus,
)
from engine.image_preprocessor import (
    apply_clahe,
    compute_canny_edges,
    compute_sobel_magnitude,
    denoise_gaussian,
    to_bgr,
    to_grayscale,
)
from engine.registration import RegistrationResult
from engine.spatial_analysis import (
    WarpedComponentGeometry,
    compute_local_displacement,
    extract_component_fragments,
    warp_binary_mask_to_target,
)


@dataclass
class SignalBreakdown:
    """Individual and fused visual evidence scores for a fragment or component."""

    grad_ncc: float
    edge_support: float
    hog_similarity: float
    local_contrast: float
    fused_score: float
    signal_spread: float
    competing_peak_ratio: float
    core_grad_energy: float = 0.0
    hole_likelihood: float = 0.0


@dataclass
class VisibilityAssessment:
    """Observability check for a component or fragment's expected real-image region."""

    in_bounds_fraction: float
    glare_fraction: float
    shadow_fraction: float
    observability_score: float
    is_observable: bool
    notes: str


@dataclass
class FragmentInspectionResult:
    """Inspection result for a single connected fragment of a CAD component."""

    fragment_id: str
    fragment_index: int
    cad_area: int
    area_weight: float
    status: ComponentStatus
    signals: Optional[SignalBreakdown]
    detection_confidence: float
    expected_bbox: Tuple[int, int, int, int]
    expected_centroid: Tuple[float, float]
    detected_centroid: Optional[Tuple[float, float]]
    local_displacement_px: Optional[float]
    visibility: Optional[VisibilityAssessment]
    diagnostic_explanation: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize fragment result to JSON-compatible dict."""
        d = asdict(self)
        d["status"] = self.status.value
        d["area_weight"] = round(self.area_weight, 4)
        d["detection_confidence"] = round(self.detection_confidence, 4)
        d["expected_bbox"] = list(self.expected_bbox)
        d["expected_centroid"] = [round(self.expected_centroid[0], 2), round(self.expected_centroid[1], 2)]
        if self.detected_centroid is not None:
            d["detected_centroid"] = [round(self.detected_centroid[0], 2), round(self.detected_centroid[1], 2)]
        if self.local_displacement_px is not None:
            d["local_displacement_px"] = round(self.local_displacement_px, 2)
        if self.signals is not None:
            for k, v in d["signals"].items():
                d["signals"][k] = round(float(v), 4)
        if self.visibility is not None:
            for k in ("in_bounds_fraction", "glare_fraction", "shadow_fraction", "observability_score"):
                d["visibility"][k] = round(float(d["visibility"][k]), 4)
        return d


@dataclass
class ComponentInspectionResult:
    """Structured inspection outcome for a single CAD-mapped component."""

    component_id: str
    name: str
    stencil_value: int
    family: ComponentFamily
    connected_components: int
    status: ComponentStatus
    signals: Optional[SignalBreakdown]
    detection_confidence: float  # Uncalibrated evidence score in [0.0, 1.0]
    expected_bbox: Tuple[int, int, int, int]
    expected_centroid: Tuple[float, float]
    detected_centroid: Optional[Tuple[float, float]]
    local_displacement_px: Optional[float]
    normalized_displacement: Optional[float]
    visibility: Optional[VisibilityAssessment]
    diagnostic_explanation: str
    fragments: List[FragmentInspectionResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        d = asdict(self)
        d["family"] = self.family.value
        d["status"] = self.status.value
        d["expected_bbox"] = list(self.expected_bbox)
        d["expected_centroid"] = [round(self.expected_centroid[0], 2), round(self.expected_centroid[1], 2)]
        if self.detected_centroid is not None:
            d["detected_centroid"] = [round(self.detected_centroid[0], 2), round(self.detected_centroid[1], 2)]
        if self.local_displacement_px is not None:
            d["local_displacement_px"] = round(self.local_displacement_px, 2)
        if self.normalized_displacement is not None:
            d["normalized_displacement"] = round(self.normalized_displacement, 4)
        d["detection_confidence"] = round(self.detection_confidence, 4)
        if self.signals is not None:
            for k, v in d["signals"].items():
                d["signals"][k] = round(float(v), 4)
        if self.visibility is not None:
            for k in ("in_bounds_fraction", "glare_fraction", "shadow_fraction", "observability_score"):
                d["visibility"][k] = round(float(d["visibility"][k]), 4)
        d["fragments"] = [f.to_dict() for f in self.fragments]
        return d


@dataclass
class AssemblyInspectionSummary:
    """Dataset-level component verification summary and diagnostics."""

    dataset_name: str
    real_image_name: str
    registration_status: RegistrationStatus
    registration_confidence: float
    total_mapped: int
    valid_masks: int
    mask_anomalies: int
    present_count: int
    missing_count: int
    uncertain_count: int
    completeness_pct: float
    overall_status: str
    components: List[ComponentInspectionResult]
    artifacts: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize summary and all component results to JSON-compatible dictionary."""
        return {
            "project": PROJECT_NAME,
            "dataset_name": self.dataset_name,
            "real_image_name": self.real_image_name,
            "registration_status": self.registration_status.value,
            "registration_confidence": round(self.registration_confidence, 4),
            "total_mapped": self.total_mapped,
            "valid_masks": self.valid_masks,
            "mask_anomalies": self.mask_anomalies,
            "present_count": self.present_count,
            "missing_count": self.missing_count,
            "uncertain_count": self.uncertain_count,
            "completeness_pct": round(self.completeness_pct, 2),
            "overall_status": self.overall_status,
            "artifacts": self.artifacts,
            "components": [c.to_dict() for c in self.components],
        }


def _compute_hog_descriptor(gray_patch: np.ndarray, bins: int = 8) -> np.ndarray:
    """Compute a 2x2-cell gradient orientation histogram descriptor for any patch size."""
    if gray_patch.size == 0 or gray_patch.shape[0] < 4 or gray_patch.shape[1] < 4:
        return np.zeros(4 * bins, dtype=np.float32)

    gx = cv2.Sobel(gray_patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_patch, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)

    h, w = gray_patch.shape[:2]
    mh, mw = max(1, h // 2), max(1, w // 2)
    cells = [(0, mh, 0, mw), (0, mh, mw, w), (mh, h, 0, mw), (mh, h, mw, w)]
    hist_parts: List[np.ndarray] = []
    for y0, y1, x0, x1 in cells:
        hist, _ = np.histogram(
            ang[y0:y1, x0:x1].ravel(),
            bins=bins,
            range=(0.0, 180.0),
            weights=mag[y0:y1, x0:x1].ravel(),
        )
        hist_parts.append(hist.astype(np.float32))

    vec = np.concatenate(hist_parts)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.zeros_like(vec)


def _assess_visibility(
    real_hsv: np.ndarray,
    expected_mask: np.ndarray,
    in_bounds_fraction: float,
    cfg: ComponentDetectionConfig,
) -> VisibilityAssessment:
    """Evaluate observability (in-bounds, glare, deep shadow) inside expected mask."""
    mask_bool = expected_mask > 0
    area = int(np.count_nonzero(mask_bool))
    if area == 0 or in_bounds_fraction < cfg.min_in_bounds_fraction:
        return VisibilityAssessment(
            in_bounds_fraction=in_bounds_fraction,
            glare_fraction=0.0,
            shadow_fraction=0.0,
            observability_score=0.0,
            is_observable=False,
            notes=f"Insufficient in-bounds coverage ({in_bounds_fraction:.2f})",
        )

    s_vals = real_hsv[:, :, 1][mask_bool]
    v_vals = real_hsv[:, :, 2][mask_bool]

    glare = float(np.mean((v_vals >= cfg.glare_v_threshold) & (s_vals <= cfg.glare_s_threshold)))
    shadow = float(np.mean(v_vals <= cfg.shadow_v_threshold))
    degraded = glare + shadow
    obs_score = float(np.clip(in_bounds_fraction * (1.0 - 0.85 * degraded), 0.0, 1.0))

    notes_parts: List[str] = []
    if glare > 0.25:
        notes_parts.append(f"glare={glare:.2f}")
    if shadow > 0.25:
        notes_parts.append(f"shadow={shadow:.2f}")
    is_obs = degraded <= cfg.max_glare_or_shadow_fraction and in_bounds_fraction >= cfg.min_in_bounds_fraction
    notes = "; ".join(notes_parts) if notes_parts else "clear_view"

    return VisibilityAssessment(
        in_bounds_fraction=in_bounds_fraction,
        glare_fraction=glare,
        shadow_fraction=shadow,
        observability_score=obs_score,
        is_observable=is_obs,
        notes=notes,
    )


def _local_search_and_score(
    warped_geom: WarpedComponentGeometry,
    warped_cad_gray: np.ndarray,
    warped_cad_sobel: np.ndarray,
    warped_cad_edges: np.ndarray,
    real_gray: np.ndarray,
    real_sobel: np.ndarray,
    real_edges: np.ndarray,
    family: ComponentFamily,
    family_params: FamilyVerificationParams,
    reg_status: RegistrationStatus,
    cfg: ComponentDetectionConfig,
) -> Tuple[SignalBreakdown, Tuple[int, int]]:
    """Run bounded local search around expected bbox and compute 4 signals + core/hole cues."""
    h_img, w_img = real_gray.shape[:2]
    bx, by, bw, bh = warped_geom.expected_bbox

    rim = 3
    tx0 = max(0, bx - rim)
    ty0 = max(0, by - rim)
    tx1 = min(w_img, bx + bw + rim)
    ty1 = min(h_img, by + bh + rim)
    tw, th = tx1 - tx0, ty1 - ty0

    radius = int(
        np.clip(
            family_params.search_radius_scale * max(bw, bh),
            cfg.min_search_radius_px,
            cfg.max_search_radius_px,
        )
    )
    if reg_status == RegistrationStatus.LOW_CONFIDENCE:
        radius += cfg.low_conf_reg_radius_bonus_px

    sx0 = max(0, tx0 - radius)
    sy0 = max(0, ty0 - radius)
    sx1 = min(w_img, tx1 + radius)
    sy1 = min(h_img, ty1 + radius)

    tmpl_sobel = warped_cad_sobel[ty0:ty1, tx0:tx1]
    search_sobel = real_sobel[sy0:sy1, sx0:sx1]

    best_dx, best_dy = 0, 0
    grad_ncc = 0.0
    competing_ratio = 0.0

    if (
        tw >= 6
        and th >= 6
        and search_sobel.shape[0] >= th
        and search_sobel.shape[1] >= tw
        and float(tmpl_sobel.std()) > 1e-3
    ):
        res = cv2.matchTemplate(search_sobel, tmpl_sobel, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        grad_ncc = float(np.clip(max_val, 0.0, 1.0))

        best_rx0 = sx0 + int(max_loc[0])
        best_ry0 = sy0 + int(max_loc[1])
        best_dx = best_rx0 - tx0
        best_dy = best_ry0 - ty0

        if res.shape[0] > 3 and res.shape[1] > 3 and max_val > 0.25:
            excl_r = max(5, int(0.45 * min(bw, bh)))
            res_sup = res.copy()
            py, px = int(max_loc[1]), int(max_loc[0])
            res_sup[
                max(0, py - excl_r) : min(res.shape[0], py + excl_r + 1),
                max(0, px - excl_r) : min(res.shape[1], px + excl_r + 1),
            ] = -1.0
            _, second_val, _, _ = cv2.minMaxLoc(res_sup)
            if second_val > 0.0:
                competing_ratio = float(np.clip(second_val / max(1e-5, max_val), 0.0, 1.0))

    rx0 = int(np.clip(tx0 + best_dx, 0, max(0, w_img - tw)))
    ry0 = int(np.clip(ty0 + best_dy, 0, max(0, h_img - th)))
    rx1, ry1 = min(w_img, rx0 + tw), min(h_img, ry0 + th)
    eff_w = min(tw, rx1 - rx0)
    eff_h = min(th, ry1 - ry0)

    comp_mask_patch = warped_geom.expected_mask[ty0 : ty0 + eff_h, tx0 : tx0 + eff_w]
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    comp_mask_rim = cv2.dilate(comp_mask_patch, dil_k) > 0

    cad_edge_patch = (warped_cad_edges[ty0 : ty0 + eff_h, tx0 : tx0 + eff_w] > 0) & comp_mask_rim
    real_edge_patch = real_edges[ry0 : ry0 + eff_h, rx0 : rx0 + eff_w] > 0
    k_tol = max(3, cfg.edge_support_dilation_px * 2 + 1)
    real_edge_dil = cv2.dilate(
        real_edge_patch.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_tol, k_tol)),
    ) > 0
    total_cad_e = int(np.count_nonzero(cad_edge_patch))
    if total_cad_e >= 8:
        edge_support = float(np.count_nonzero(cad_edge_patch & real_edge_dil)) / float(total_cad_e)
    else:
        edge_support = float(np.clip(np.mean(real_edge_dil[comp_mask_rim]) * 2.5, 0.0, 1.0)) if np.any(comp_mask_rim) else 0.0

    cad_hog = _compute_hog_descriptor(warped_cad_gray[ty0 : ty0 + eff_h, tx0 : tx0 + eff_w])
    real_hog = _compute_hog_descriptor(real_gray[ry0 : ry0 + eff_h, rx0 : rx0 + eff_w])
    hog_sim = float(np.clip(np.dot(cad_hog, real_hog), 0.0, 1.0))

    real_sobel_patch = real_sobel[ry0 : ry0 + eff_h, rx0 : rx0 + eff_w]
    real_gray_patch = real_gray[ry0 : ry0 + eff_h, rx0 : rx0 + eff_w]
    core_mask = comp_mask_patch > 0
    if not np.any(core_mask):
        core_mask = comp_mask_rim

    if np.any(core_mask):
        sobel_vals = real_sobel_patch[core_mask]
        gray_vals = real_gray_patch[core_mask]
        p90_grad = float(np.percentile(sobel_vals, 90))
        std_int = float(np.std(gray_vals))
        local_contrast = 0.65 * float(np.clip(p90_grad / 85.0, 0.0, 1.0)) + 0.35 * float(np.clip(std_int / 28.0, 0.0, 1.0))
    else:
        local_contrast = 0.0

    # Core-vs-rim & plate-context analysis for fastener-vs-empty-hole discrimination
    erode_r = max(3, int(min(eff_w, eff_h) * 0.22))
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
    inner_core = cv2.erode(comp_mask_patch, erode_k) > 0
    if np.count_nonzero(inner_core) < 9:
        inner_core = core_mask

    core_grad_energy = 0.0
    if np.any(inner_core):
        core_p90 = float(np.percentile(real_sobel_patch[inner_core], 90))
        core_grad_energy = float(np.clip(core_p90 / 75.0, 0.0, 1.0))

    hole_likelihood = 0.0
    if family in (ComponentFamily.NUT_BOLT, ComponentFamily.WASHER) and np.any(inner_core):
        # Surrounding plate ring outside component bbox
        pad_p = max(8, max(eff_w, eff_h) // 3)
        px0, py0 = max(0, rx0 - pad_p), max(0, ry0 - pad_p)
        px1, py1 = min(w_img, rx0 + eff_w + pad_p), min(h_img, ry0 + eff_h + pad_p)
        plate_patch = real_gray[py0:py1, px0:px1]
        plate_med = float(np.median(plate_patch)) if plate_patch.size > 0 else float(np.mean(real_gray_patch))
        core_mean = float(np.mean(real_gray_patch[inner_core]))
        darker_core = float(np.clip((plate_med - core_mean) / 25.0, 0.0, 1.0))

        # Empty mounting hole signature: circular rim edges present, but weak bolt-head NCC
        # and flat/darker core lacking hex-head facets/highlights.
        weak_ncc = float(np.clip((0.40 - grad_ncc) / 0.25, 0.0, 1.0))
        flat_core = float(np.clip((0.45 - core_grad_energy) / 0.28, 0.0, 1.0))
        rim_present = 1.0 if 0.15 <= edge_support <= 0.50 else 0.35
        hole_likelihood = float(np.clip((0.40 * weak_ncc + 0.40 * flat_core + 0.20 * darker_core) * rim_present, 0.0, 1.0))

    fused = (
        family_params.w_grad_ncc * grad_ncc
        + family_params.w_edge_overlap * edge_support
        + family_params.w_hog_sim * hog_sim
        + family_params.w_local_contrast * local_contrast
    )
    scores_vec = [grad_ncc, edge_support, hog_sim, local_contrast]
    spread = float(max(scores_vec) - min(scores_vec))

    signals = SignalBreakdown(
        grad_ncc=grad_ncc,
        edge_support=edge_support,
        hog_similarity=hog_sim,
        local_contrast=local_contrast,
        fused_score=float(np.clip(fused, 0.0, 1.0)),
        signal_spread=spread,
        competing_peak_ratio=competing_ratio,
        core_grad_energy=core_grad_energy,
        hole_likelihood=hole_likelihood,
    )
    return signals, (best_dx, best_dy)


def _classify_signals(
    signals: SignalBreakdown,
    vis: VisibilityAssessment,
    reg_status: RegistrationStatus,
    cfg: ComponentDetectionConfig,
) -> Tuple[ComponentStatus, float, str]:
    """Classify a single fragment or unfragmented region into PRESENT/MISSING/UNCERTAIN."""
    present_thresh = cfg.present_threshold
    if reg_status == RegistrationStatus.LOW_CONFIDENCE:
        present_thresh += cfg.low_conf_reg_present_margin

    ambiguous_match = signals.competing_peak_ratio >= cfg.competing_peak_ratio_threshold
    conflicting = signals.signal_spread >= cfg.conflict_spread_threshold

    if signals.fused_score >= present_thresh and not (ambiguous_match and signals.fused_score < present_thresh + 0.10):
        conf = float(np.clip(signals.fused_score * vis.observability_score, 0.0, 1.0))
        msg = (
            f"PRESENT (fused={signals.fused_score:.2f} >= {present_thresh:.2f}): "
            f"NCC={signals.grad_ncc:.2f}, Edge={signals.edge_support:.2f}, "
            f"HOG={signals.hog_similarity:.2f}, Cnt={signals.local_contrast:.2f}."
        )
        return ComponentStatus.PRESENT, conf, msg

    if (
        reg_status == RegistrationStatus.SUCCESS
        and signals.fused_score <= cfg.missing_threshold
        and signals.grad_ncc <= 0.45
        and signals.edge_support <= cfg.missing_max_edge_support
        and signals.local_contrast <= cfg.missing_max_contrast
    ):
        conf = float(np.clip((1.0 - signals.fused_score) * vis.observability_score, 0.0, 1.0))
        msg = (
            f"MISSING (fused={signals.fused_score:.2f} <= {cfg.missing_threshold:.2f}): "
            f"low edge ({signals.edge_support:.2f}) & structural contrast ({signals.local_contrast:.2f})."
        )
        return ComponentStatus.MISSING, conf, msg

    # Empty mounting-hole discrimination for fasteners
    if (
        reg_status == RegistrationStatus.SUCCESS
        and signals.hole_likelihood >= 0.55
        and signals.grad_ncc <= cfg.hole_max_grad_ncc
        and signals.core_grad_energy <= cfg.hole_max_core_grad
        and signals.fused_score <= cfg.hole_max_fused_score
    ):
        conf = float(np.clip((0.5 * (1.0 - signals.fused_score) + 0.5 * signals.hole_likelihood) * vis.observability_score, 0.0, 1.0))
        msg = (
            f"MISSING (EMPTY_HOLE_DETECTED: fused={signals.fused_score:.2f}, hole_like={signals.hole_likelihood:.2f}): "
            f"rim edges ({signals.edge_support:.2f}) without fastener head relief "
            f"(NCC={signals.grad_ncc:.2f}, core_grad={signals.core_grad_energy:.2f})."
        )
        return ComponentStatus.MISSING, conf, msg

    why_parts: List[str] = [f"fused={signals.fused_score:.2f}"]
    if reg_status == RegistrationStatus.LOW_CONFIDENCE:
        why_parts.append("low_reg_conf")
    if ambiguous_match:
        why_parts.append(f"competing_peak={signals.competing_peak_ratio:.2f}")
    if conflicting:
        why_parts.append(f"signal_spread={signals.signal_spread:.2f}")
    if signals.hole_likelihood > 0.30:
        why_parts.append(f"hole_like={signals.hole_likelihood:.2f}")
    conf = float(np.clip(signals.fused_score * vis.observability_score, 0.0, 1.0))
    return ComponentStatus.UNCERTAIN, conf, "UNCERTAIN (" + ", ".join(why_parts) + ")."


def _aggregate_fragment_results(
    frag_results: List[FragmentInspectionResult],
    cfg: ComponentDetectionConfig,
) -> Tuple[ComponentStatus, Optional[SignalBreakdown], float, Tuple[int, int, int, int], Tuple[float, float], Optional[Tuple[float, float]], Optional[float], Optional[float], Optional[VisibilityAssessment], str]:
    """Aggregate fragment-level outcomes into a single component-level decision."""
    if len(frag_results) == 1:
        f = frag_results[0]
        disp, norm_disp = compute_local_displacement(f.expected_centroid, f.detected_centroid, f.expected_bbox)
        return (
            f.status,
            f.signals,
            f.detection_confidence,
            f.expected_bbox,
            f.expected_centroid,
            f.detected_centroid,
            disp,
            norm_disp,
            f.visibility,
            f.diagnostic_explanation,
        )

    # Compute union bbox & weighted centroid across fragments for reporting
    valid_boxes = [f.expected_bbox for f in frag_results if f.expected_bbox[2] > 0 and f.expected_bbox[3] > 0]
    if valid_boxes:
        x0 = min(b[0] for b in valid_boxes)
        y0 = min(b[1] for b in valid_boxes)
        x1 = max(b[0] + b[2] for b in valid_boxes)
        y1 = max(b[1] + b[3] for b in valid_boxes)
        union_bbox = (x0, y0, x1 - x0, y1 - y0)
    else:
        union_bbox = (0, 0, 0, 0)

    exp_cx = sum(f.expected_centroid[0] * f.area_weight for f in frag_results)
    exp_cy = sum(f.expected_centroid[1] * f.area_weight for f in frag_results)
    exp_centroid = (exp_cx, exp_cy)

    scored_frags = [f for f in frag_results if f.signals is not None and f.visibility is not None]
    if not scored_frags:
        return (
            ComponentStatus.UNCERTAIN,
            None,
            0.0,
            union_bbox,
            exp_centroid,
            None,
            None,
            None,
            frag_results[0].visibility,
            f"UNCERTAIN across {len(frag_results)} fragments: none reliably observable.",
        )

    w_sum = sum(f.area_weight for f in scored_frags)
    norm_w = [f.area_weight / max(1e-6, w_sum) for f in scored_frags]

    agg_signals = SignalBreakdown(
        grad_ncc=sum(f.signals.grad_ncc * w for f, w in zip(scored_frags, norm_w)),
        edge_support=sum(f.signals.edge_support * w for f, w in zip(scored_frags, norm_w)),
        hog_similarity=sum(f.signals.hog_similarity * w for f, w in zip(scored_frags, norm_w)),
        local_contrast=sum(f.signals.local_contrast * w for f, w in zip(scored_frags, norm_w)),
        fused_score=sum(f.signals.fused_score * w for f, w in zip(scored_frags, norm_w)),
        signal_spread=max(f.signals.signal_spread for f in scored_frags),
        competing_peak_ratio=max(f.signals.competing_peak_ratio for f in scored_frags),
        core_grad_energy=sum(f.signals.core_grad_energy * w for f, w in zip(scored_frags, norm_w)),
        hole_likelihood=sum(f.signals.hole_likelihood * w for f, w in zip(scored_frags, norm_w)),
    )

    present_w = sum(f.area_weight for f in frag_results if f.status == ComponentStatus.PRESENT)
    missing_w = sum(f.area_weight for f in frag_results if f.status == ComponentStatus.MISSING)
    uncertain_w = sum(f.area_weight for f in frag_results if f.status == ComponentStatus.UNCERTAIN)
    has_major_missing = any(
        f.status == ComponentStatus.MISSING and f.area_weight >= cfg.fragment_major_disagree_weight
        for f in frag_results
    )
    has_major_present = any(
        f.status == ComponentStatus.PRESENT and f.area_weight >= cfg.fragment_major_disagree_weight
        for f in frag_results
    )

    avg_obs = sum(f.visibility.observability_score * w for f, w in zip(scored_frags, norm_w))
    agg_vis = VisibilityAssessment(
        in_bounds_fraction=sum(f.visibility.in_bounds_fraction * w for f, w in zip(scored_frags, norm_w)),
        glare_fraction=sum(f.visibility.glare_fraction * w for f, w in zip(scored_frags, norm_w)),
        shadow_fraction=sum(f.visibility.shadow_fraction * w for f, w in zip(scored_frags, norm_w)),
        observability_score=avg_obs,
        is_observable=any(f.visibility.is_observable for f in scored_frags),
        notes=f"aggregated_{len(frag_results)}_fragments",
    )

    det_frags = [f for f in scored_frags if f.detected_centroid is not None]
    if det_frags:
        dw_sum = sum(f.area_weight for f in det_frags)
        det_c = (
            sum(f.detected_centroid[0] * f.area_weight for f in det_frags) / max(1e-6, dw_sum),
            sum(f.detected_centroid[1] * f.area_weight for f in det_frags) / max(1e-6, dw_sum),
        )
    else:
        det_c = None

    if present_w >= cfg.fragment_majority_weight and not has_major_missing:
        status = ComponentStatus.PRESENT
        conf = float(np.clip(agg_signals.fused_score * avg_obs, 0.0, 1.0))
        msg = f"PRESENT ({len(frag_results)} fragments, present_w={present_w:.2f}, fused={agg_signals.fused_score:.2f})."
    elif missing_w >= cfg.fragment_majority_weight and not has_major_present:
        status = ComponentStatus.MISSING
        conf = float(np.clip((1.0 - agg_signals.fused_score) * avg_obs, 0.0, 1.0))
        msg = f"MISSING ({len(frag_results)} fragments, missing_w={missing_w:.2f}, fused={agg_signals.fused_score:.2f})."
        det_c = None
    else:
        status = ComponentStatus.UNCERTAIN
        conf = float(np.clip(agg_signals.fused_score * avg_obs, 0.0, 1.0))
        msg = (
            f"UNCERTAIN ({len(frag_results)} fragments: present_w={present_w:.2f}, "
            f"missing_w={missing_w:.2f}, uncertain_w={uncertain_w:.2f})."
        )

    disp, norm_disp = compute_local_displacement(exp_centroid, det_c, union_bbox)
    return status, agg_signals, conf, union_bbox, exp_centroid, det_c, disp, norm_disp, agg_vis, msg


def _save_inspection_visuals(
    real_orig_bgr: np.ndarray,
    cad_orig_bgr: np.ndarray,
    manifest: AssemblyManifest,
    summary: AssemblyInspectionSummary,
    output_dir: Path,
) -> Dict[str, str]:
    """Generate annotated real-image inspection overlay and missing/uncertain evidence sheet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}

    h_orig, w_orig = real_orig_bgr.shape[:2]
    scale = min(1.0, 1600.0 / float(max(h_orig, w_orig)))
    dw, dh = max(1, int(round(w_orig * scale))), max(1, int(round(h_orig * scale)))
    vis = cv2.resize(real_orig_bgr, (dw, dh), interpolation=cv2.INTER_AREA)

    for res in summary.components:
        if res.status == ComponentStatus.MASK_ANOMALY:
            continue

        # Draw fragment-level boxes when fragmented so wide union boxes don't clutter
        items_to_draw = res.fragments if len(res.fragments) > 1 else [res]
        for item in items_to_draw:
            bx, by, bw, bh = item.expected_bbox
            if bw <= 0 or bh <= 0:
                continue
            sx, sy, sw, sh = int(bx * scale), int(by * scale), int(bw * scale), int(bh * scale)
            color = STATUS_COLORS_BGR[item.status]
            cv2.rectangle(vis, (sx, sy), (sx + sw, sy + sh), color, 2)

            ex, ey = int(item.expected_centroid[0] * scale), int(item.expected_centroid[1] * scale)
            cv2.drawMarker(vis, (ex, ey), color, cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
            if item.detected_centroid is not None and item.status == ComponentStatus.PRESENT:
                dx, dy = int(item.detected_centroid[0] * scale), int(item.detected_centroid[1] * scale)
                cv2.circle(vis, (dx, dy), 3, color, -1)

            tag = (
                f"#{res.stencil_value}.{item.fragment_index} {item.status.value[0]}"
                if isinstance(item, FragmentInspectionResult)
                else f"#{res.stencil_value} {res.status.value[0]}"
            )
            cv2.putText(vis, tag, (sx, max(16, sy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 2, cv2.LINE_AA)
            cv2.putText(vis, tag, (sx, max(16, sy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    legend_w = 435
    header_h = 84
    panel_h = max(dh, 40 + len(summary.components) * 22)
    canvas = np.full((header_h + panel_h, dw + legend_w, 3), (22, 25, 30), dtype=np.uint8)
    canvas[header_h : header_h + dh, :dw] = vis

    cv2.putText(
        canvas,
        f"{PROJECT_NAME} | {summary.dataset_name} — {summary.real_image_name} | {summary.overall_status}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Present: {summary.present_count} | Missing: {summary.missing_count} | "
        f"Uncertain: {summary.uncertain_count} | MaskAnom: {summary.mask_anomalies} | "
        f"Reg: {summary.registration_status.value} ({summary.registration_confidence:.2f})",
        (16, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (185, 195, 210),
        1,
        cv2.LINE_AA,
    )

    for idx, res in enumerate(summary.components):
        y = header_h + 24 + idx * 22
        col = STATUS_COLORS_BGR[res.status]
        cv2.rectangle(canvas, (dw + 14, y - 11), (dw + 28, y + 2), col, -1)
        conf_txt = f"{res.detection_confidence:.2f}" if res.status != ComponentStatus.MASK_ANOMALY else "N/A"
        frag_tag = f"[{len(res.fragments)}f]" if len(res.fragments) > 1 else ""
        txt = f"#{res.stencil_value:02d} {res.name[:20]:20s} {frag_tag:4s} {res.status.value:12s} {conf_txt}"
        cv2.putText(canvas, txt, (dw + 36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (225, 228, 235), 1, cv2.LINE_AA)

    main_vis_path = output_dir / "component_inspection.png"
    cv2.imwrite(str(main_vis_path), canvas)
    artifacts["component_inspection"] = str(main_vis_path)

    flagged = [
        r
        for r in summary.components
        if r.status in (ComponentStatus.MISSING, ComponentStatus.UNCERTAIN, ComponentStatus.MASK_ANOMALY)
    ]
    if flagged:
        card_w, card_h = 540, 220
        cols = 2
        rows = math.ceil(len(flagged) / cols)
        sheet = np.full((52 + rows * card_h, cols * card_w, 3), (22, 25, 30), dtype=np.uint8)
        cv2.putText(
            sheet,
            f"{PROJECT_NAME} | Flagged Component Evidence ({len(flagged)} items)",
            (16, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        comp_map = {c.stencil_value: c for c in manifest.components}
        for i, res in enumerate(flagged):
            r_idx, c_idx = divmod(i, cols)
            x0, y0 = c_idx * card_w + 8, 52 + r_idx * card_h + 8
            cw, ch = card_w - 16, card_h - 16
            card = np.full((ch, cw, 3), (34, 38, 46), dtype=np.uint8)
            col = STATUS_COLORS_BGR[res.status]
            cv2.rectangle(card, (0, 0), (cw - 1, ch - 1), col, 2)

            cad_comp = comp_map.get(res.stencil_value)
            if cad_comp and cad_comp.mask_valid:
                cbx, cby, cbw, cbh = cad_comp.bbox
                pad = max(16, int(0.35 * max(cbw, cbh)))
                cx0, cy0 = max(0, cbx - pad), max(0, cby - pad)
                cx1 = min(cad_orig_bgr.shape[1], cbx + cbw + pad)
                cy1 = min(cad_orig_bgr.shape[0], cby + cbh + pad)
                cad_crop = cv2.resize(cad_orig_bgr[cy0:cy1, cx0:cx1], (115, 115), interpolation=cv2.INTER_AREA)
                card[12:127, 12:127] = cad_crop

            rbx, rby, rbw, rbh = res.expected_bbox
            if rbw > 0 and rbh > 0:
                pad_r = max(16, int(0.35 * max(rbw, rbh)))
                rx0, ry0 = max(0, rbx - pad_r), max(0, rby - pad_r)
                rx1 = min(real_orig_bgr.shape[1], rbx + rbw + pad_r)
                ry1 = min(real_orig_bgr.shape[0], rby + rbh + pad_r)
                if rx1 > rx0 and ry1 > ry0:
                    real_crop = cv2.resize(real_orig_bgr[ry0:ry1, rx0:rx1], (115, 115), interpolation=cv2.INTER_AREA)
                    card[12:127, 138:253] = real_crop

            cv2.putText(card, f"#{res.stencil_value:02d} {res.name[:24]}", (266, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(card, f"Status: {res.status.value} ({res.detection_confidence:.2f})", (266, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            if res.signals is not None:
                s = res.signals
                cv2.putText(card, f"NCC:{s.grad_ncc:.2f} Edge:{s.edge_support:.2f} HOG:{s.hog_similarity:.2f}", (266, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 220), 1, cv2.LINE_AA)
                cv2.putText(card, f"Cnt:{s.local_contrast:.2f} Core:{s.core_grad_energy:.2f} Hole:{s.hole_likelihood:.2f}", (266, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 220), 1, cv2.LINE_AA)
                cv2.putText(card, f"Fused:{s.fused_score:.2f} Frags:{len(res.fragments)}", (266, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 220), 1, cv2.LINE_AA)
            cv2.putText(card, res.diagnostic_explanation[:72], (12, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (185, 195, 205), 1, cv2.LINE_AA)

            sheet[y0 : y0 + ch, x0 : x0 + cw] = card

        ev_path = output_dir / "missing_uncertain_evidence.png"
        cv2.imwrite(str(ev_path), sheet)
        artifacts["missing_uncertain_evidence"] = str(ev_path)

    return artifacts


def verify_components(
    manifest: AssemblyManifest,
    cad_image: np.ndarray,
    real_image: np.ndarray,
    registration: RegistrationResult,
    real_image_name: str = "real_image",
    config: Optional[ComponentDetectionConfig] = None,
    family_params_map: Optional[Dict[ComponentFamily, FamilyVerificationParams]] = None,
    output_dir: Optional[Path] = None,
) -> AssemblyInspectionSummary:
    """Verify presence/absence of all CAD-mapped components with fragment-aware analysis."""
    cfg = config or ComponentDetectionConfig()
    fparams = family_params_map or DEFAULT_FAMILY_PARAMS

    cad_bgr_orig = to_bgr(cad_image)
    real_bgr_orig = to_bgr(real_image)
    h_r_orig, w_r_orig = real_bgr_orig.shape[:2]

    scale_r = min(1.0, float(cfg.max_working_dim) / float(max(h_r_orig, w_r_orig)))
    w_r_work = max(1, int(round(w_r_orig * scale_r)))
    h_r_work = max(1, int(round(h_r_orig * scale_r)))
    inv_s = 1.0 / scale_r

    real_work_bgr = (
        cv2.resize(real_bgr_orig, (w_r_work, h_r_work), interpolation=cv2.INTER_AREA)
        if scale_r < 1.0
        else real_bgr_orig.copy()
    )
    real_work_hsv = cv2.cvtColor(real_work_bgr, cv2.COLOR_BGR2HSV)
    real_work_gray = to_grayscale(real_work_bgr)
    real_work_clean = denoise_gaussian(real_work_gray, 5)
    real_work_sobel = compute_sobel_magnitude(real_work_clean)
    real_work_edges = compute_canny_edges(real_work_clean, cfg.canny_low, cfg.canny_high)
    real_work_clahe = apply_clahe(real_work_gray)

    reg_ok = (
        registration.status != RegistrationStatus.FAILED
        and registration.homography is not None
    )

    if reg_ok:
        S_real = np.diag([scale_r, scale_r, 1.0])
        H_cad_to_real_work = S_real @ registration.homography.astype(np.float64)

        warped_cad_bgr = cv2.warpPerspective(cad_bgr_orig, H_cad_to_real_work, (w_r_work, h_r_work))
        warped_cad_gray = to_grayscale(warped_cad_bgr)
        warped_cad_clean = denoise_gaussian(warped_cad_gray, 5)
        warped_cad_sobel = compute_sobel_magnitude(warped_cad_clean)
        warped_cad_edges = compute_canny_edges(warped_cad_clean, cfg.canny_low, cfg.canny_high)
        warped_cad_clahe = apply_clahe(warped_cad_gray)
    else:
        H_cad_to_real_work = None
        warped_cad_clahe = np.zeros_like(real_work_clahe)
        warped_cad_sobel = np.zeros_like(real_work_sobel)
        warped_cad_edges = np.zeros_like(real_work_edges)

    results: List[ComponentInspectionResult] = []
    for comp in manifest.components:
        if not comp.mask_valid:
            results.append(
                ComponentInspectionResult(
                    component_id=comp.component_id,
                    name=comp.name,
                    stencil_value=comp.stencil_value,
                    family=comp.family,
                    connected_components=comp.connected_components,
                    status=ComponentStatus.MASK_ANOMALY,
                    signals=None,
                    detection_confidence=0.0,
                    expected_bbox=(0, 0, 0, 0),
                    expected_centroid=(0.0, 0.0),
                    detected_centroid=None,
                    local_displacement_px=None,
                    normalized_displacement=None,
                    visibility=None,
                    diagnostic_explanation="CAD mask anomaly: " + ", ".join(comp.anomalies),
                )
            )
            continue

        if not reg_ok or H_cad_to_real_work is None:
            results.append(
                ComponentInspectionResult(
                    component_id=comp.component_id,
                    name=comp.name,
                    stencil_value=comp.stencil_value,
                    family=comp.family,
                    connected_components=comp.connected_components,
                    status=ComponentStatus.UNCERTAIN,
                    signals=None,
                    detection_confidence=0.0,
                    expected_bbox=(0, 0, 0, 0),
                    expected_centroid=(0.0, 0.0),
                    detected_centroid=None,
                    local_displacement_px=None,
                    normalized_displacement=None,
                    visibility=None,
                    diagnostic_explanation="Global registration FAILED; cannot evaluate expected region.",
                )
            )
            continue

        fragments = extract_component_fragments(
            comp, manifest.mask_array, min_fragment_area_px=max(40, cfg.min_fragment_area_px)
        )
        params = fparams.get(comp.family, fparams[ComponentFamily.UNKNOWN])
        frag_results: List[FragmentInspectionResult] = []

        for frag in fragments:
            geom = warp_binary_mask_to_target(
                frag.cad_mask, frag.cad_centroid, H_cad_to_real_work, (h_r_work, w_r_work)
            )
            orig_bbox = (
                int(round(geom.expected_bbox[0] * inv_s)),
                int(round(geom.expected_bbox[1] * inv_s)),
                int(round(geom.expected_bbox[2] * inv_s)),
                int(round(geom.expected_bbox[3] * inv_s)),
            )
            orig_exp_c = (geom.expected_centroid[0] * inv_s, geom.expected_centroid[1] * inv_s)
            vis = _assess_visibility(real_work_hsv, geom.expected_mask, geom.in_bounds_fraction, cfg)

            if geom.is_empty_projection or not vis.is_observable:
                frag_results.append(
                    FragmentInspectionResult(
                        fragment_id=frag.fragment_id,
                        fragment_index=frag.fragment_index,
                        cad_area=frag.cad_area,
                        area_weight=frag.area_weight,
                        status=ComponentStatus.UNCERTAIN,
                        signals=None,
                        detection_confidence=0.0,
                        expected_bbox=orig_bbox,
                        expected_centroid=orig_exp_c,
                        detected_centroid=None,
                        local_displacement_px=None,
                        visibility=vis,
                        diagnostic_explanation=f"Fragment not observable ({vis.notes}).",
                    )
                )
                continue

            signals, (dx_w, dy_w) = _local_search_and_score(
                warped_geom=geom,
                warped_cad_gray=warped_cad_clahe,
                warped_cad_sobel=warped_cad_sobel,
                warped_cad_edges=warped_cad_edges,
                real_gray=real_work_clahe,
                real_sobel=real_work_sobel,
                real_edges=real_work_edges,
                family=comp.family,
                family_params=params,
                reg_status=registration.status,
                cfg=cfg,
            )

            f_status, f_conf, f_msg = _classify_signals(signals, vis, registration.status, cfg)
            det_c_orig = (
                (geom.expected_centroid[0] + dx_w) * inv_s,
                (geom.expected_centroid[1] + dy_w) * inv_s,
            ) if f_status != ComponentStatus.MISSING else None
            disp_px, _ = compute_local_displacement(orig_exp_c, det_c_orig, orig_bbox)

            frag_results.append(
                FragmentInspectionResult(
                    fragment_id=frag.fragment_id,
                    fragment_index=frag.fragment_index,
                    cad_area=frag.cad_area,
                    area_weight=frag.area_weight,
                    status=f_status,
                    signals=signals,
                    detection_confidence=f_conf,
                    expected_bbox=orig_bbox,
                    expected_centroid=orig_exp_c,
                    detected_centroid=det_c_orig,
                    local_displacement_px=disp_px,
                    visibility=vis,
                    diagnostic_explanation=f_msg,
                )
            )

        (
            comp_status,
            agg_signals,
            comp_conf,
            comp_bbox,
            comp_exp_c,
            comp_det_c,
            comp_disp,
            comp_norm_disp,
            comp_vis,
            comp_msg,
        ) = _aggregate_fragment_results(frag_results, cfg)

        results.append(
            ComponentInspectionResult(
                component_id=comp.component_id,
                name=comp.name,
                stencil_value=comp.stencil_value,
                family=comp.family,
                connected_components=comp.connected_components,
                status=comp_status,
                signals=agg_signals,
                detection_confidence=comp_conf,
                expected_bbox=comp_bbox,
                expected_centroid=comp_exp_c,
                detected_centroid=comp_det_c,
                local_displacement_px=comp_disp,
                normalized_displacement=comp_norm_disp,
                visibility=comp_vis,
                diagnostic_explanation=comp_msg,
                fragments=frag_results,
            )
        )

    present_cnt = sum(1 for r in results if r.status == ComponentStatus.PRESENT)
    missing_cnt = sum(1 for r in results if r.status == ComponentStatus.MISSING)
    uncertain_cnt = sum(1 for r in results if r.status == ComponentStatus.UNCERTAIN)
    anom_cnt = sum(1 for r in results if r.status == ComponentStatus.MASK_ANOMALY)
    valid_cnt = manifest.valid_component_count

    completeness = (float(present_cnt) / float(valid_cnt) * 100.0) if valid_cnt > 0 else 0.0

    if registration.status == RegistrationStatus.FAILED:
        overall = "REGISTRATION_FAILED"
    elif missing_cnt > 0:
        overall = "DEFECT_DETECTED_MISSING_PARTS"
    elif uncertain_cnt > 0:
        overall = "REVIEW_REQUIRED_UNCERTAIN_PARTS"
    else:
        overall = "PASS_ALL_VALID_COMPONENTS_PRESENT"

    summary = AssemblyInspectionSummary(
        dataset_name=manifest.dataset_name,
        real_image_name=real_image_name,
        registration_status=registration.status,
        registration_confidence=registration.alignment_confidence,
        total_mapped=manifest.total_json_entries,
        valid_masks=valid_cnt,
        mask_anomalies=anom_cnt,
        present_count=present_cnt,
        missing_count=missing_cnt,
        uncertain_count=uncertain_cnt,
        completeness_pct=completeness,
        overall_status=overall,
        components=results,
    )

    if output_dir is not None:
        summary.artifacts = _save_inspection_visuals(
            real_orig_bgr=real_bgr_orig,
            cad_orig_bgr=cad_bgr_orig,
            manifest=manifest,
            summary=summary,
            output_dir=output_dir,
        )

    return summary
