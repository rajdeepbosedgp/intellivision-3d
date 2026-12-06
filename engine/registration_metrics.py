"""Geometric validation and alignment quality metrics for INTELLIVISION 3D."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from engine.config import RegistrationConfig


@dataclass
class HomographyValidation:
    """Result of geometric sanity checks on a candidate 3x3 homography."""

    is_valid: bool
    reasons: List[str] = field(default_factory=list)
    determinant_2x2: float = 0.0
    scale_x: float = 0.0
    scale_y: float = 0.0
    aspect_distortion: float = 0.0
    condition_number: float = 0.0
    perspective_norm: float = 0.0
    area_ratio: float = 0.0


@dataclass
class EdgeSupportMetrics:
    """Bidirectional edge support and projection completeness metrics."""

    cad_to_real_support: float
    real_to_cad_support: float
    symmetric_edge_overlap: float
    projection_in_bounds_ratio: float
    boundary_clipping_ratio: float


def validate_homography(
    H: Optional[np.ndarray],
    src_shape: Tuple[int, int],
    dst_shape: Tuple[int, int],
    config: RegistrationConfig,
    src_roi_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> HomographyValidation:
    """Reject singular, non-finite, reflected, collapsed, or overly distorted homographies."""
    if H is None or H.shape != (3, 3):
        return HomographyValidation(is_valid=False, reasons=["HOMOGRAPHY_NONE_OR_BAD_SHAPE"])

    if not np.all(np.isfinite(H)):
        return HomographyValidation(is_valid=False, reasons=["NON_FINITE_MATRIX"])

    if abs(float(H[2, 2])) < 1e-8:
        return HomographyValidation(is_valid=False, reasons=["DEGENERATE_H22"])

    Hn = H.astype(np.float64) / float(H[2, 2])
    A = Hn[:2, :2]
    det = float(np.linalg.det(A))
    reasons: List[str] = []

    if det <= 1e-6:
        reasons.append(f"REFLECTION_OR_SINGULAR_DET({det:.4f})")

    try:
        _, svals, _ = np.linalg.svd(A)
        s1, s2 = float(svals[0]), float(svals[1])
    except np.linalg.LinAlgError:
        return HomographyValidation(is_valid=False, reasons=["SVD_FAILED"], determinant_2x2=det)

    if s2 <= 1e-6:
        return HomographyValidation(
            is_valid=False,
            reasons=["COLLAPSED_SINGULAR_VALUE"],
            determinant_2x2=det,
        )

    aspect = s1 / s2
    cond = float(np.linalg.cond(Hn))
    persp = float(np.hypot(Hn[2, 0], Hn[2, 1]))

    if s2 < config.min_scale or s1 > config.max_scale:
        reasons.append(f"SCALE_OUT_OF_BOUNDS({s2:.2f}..{s1:.2f})")
    if aspect > config.max_aspect_distortion:
        reasons.append(f"ASPECT_DISTORTION_HIGH({aspect:.2f})")
    if cond > config.max_condition_number and cond > 1e6:
        reasons.append(f"EXTREME_CONDITION_NUMBER({cond:.1e})")
    if persp > config.max_perspective_norm:
        reasons.append(f"EXTREME_PERSPECTIVE({persp:.5f})")

    h_s, w_s = src_shape
    if src_roi_bbox is not None:
        rx, ry, rw, rh = src_roi_bbox
        corners = np.array(
            [[rx, ry], [rx + rw, ry], [rx + rw, ry + rh], [rx, ry + rh]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        src_area = float(max(1, rw * rh))
    else:
        corners = np.array(
            [[0, 0], [w_s, 0], [w_s, h_s], [0, h_s]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        src_area = float(max(1, w_s * h_s))

    warped = cv2.perspectiveTransform(corners, Hn).reshape(-1, 2)
    if not np.all(np.isfinite(warped)):
        reasons.append("WARPED_CORNERS_NON_FINITE")
        area_ratio = 0.0
    else:
        poly = warped.astype(np.float32)
        if not cv2.isContourConvex(poly):
            reasons.append("NON_CONVEX_PROJECTION")
        warped_area = float(cv2.contourArea(poly))
        area_ratio = warped_area / src_area
        min_ar = config.min_scale ** 2
        max_ar = config.max_scale ** 2
        if area_ratio < min_ar or area_ratio > max_ar:
            reasons.append(f"AREA_RATIO_OUT_OF_BOUNDS({area_ratio:.2f})")

        h_d, w_d = dst_shape
        if (
            warped[:, 0].max() < 0
            or warped[:, 0].min() > w_d
            or warped[:, 1].max() < 0
            or warped[:, 1].min() > h_d
        ):
            reasons.append("PROJECTION_OUTSIDE_TARGET_FRAME")

    return HomographyValidation(
        is_valid=len(reasons) == 0,
        reasons=reasons,
        determinant_2x2=det,
        scale_x=s1,
        scale_y=s2,
        aspect_distortion=aspect,
        condition_number=cond,
        perspective_norm=persp,
        area_ratio=area_ratio,
    )


def compute_reprojection_errors(
    H: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    inlier_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Compute (median, mean) reprojection error in pixels over inlier correspondences."""
    if len(src_pts) == 0:
        return float("inf"), float("inf")

    pts_src = src_pts.reshape(-1, 1, 2).astype(np.float32)
    pts_dst = dst_pts.reshape(-1, 2).astype(np.float32)
    projected = cv2.perspectiveTransform(pts_src, H).reshape(-1, 2)
    errs = np.linalg.norm(projected - pts_dst, axis=1)

    if inlier_mask is not None:
        mask = inlier_mask.ravel().astype(bool)
        if np.any(mask):
            errs = errs[mask]

    if len(errs) == 0:
        return float("inf"), float("inf")
    return float(np.median(errs)), float(np.mean(errs))


def compute_spatial_coverage(
    pts: np.ndarray,
    img_shape: Tuple[int, int],
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> float:
    """Measure spatial distribution of points across a grid (0.0 to 1.0)."""
    if pts is None or len(pts) == 0:
        return 0.0
    h, w = img_shape
    if h <= 0 or w <= 0:
        return 0.0

    coords = pts.reshape(-1, 2)
    cols = np.clip((coords[:, 0] / float(w) * grid_cols).astype(int), 0, grid_cols - 1)
    rows = np.clip((coords[:, 1] / float(h) * grid_rows).astype(int), 0, grid_rows - 1)
    occupied = len(set(zip(rows.tolist(), cols.tolist())))
    return float(occupied) / float(grid_rows * grid_cols)


def compute_projection_completeness(
    H: np.ndarray,
    src_shape: Tuple[int, int],
    dst_shape: Tuple[int, int],
    fg_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Compute (in_bounds_ratio, boundary_clipping_ratio) for warped CAD foreground."""
    if H is None:
        return 0.0, 1.0

    h_s, w_s = src_shape
    h_d, w_d = dst_shape
    if fg_mask is not None and np.count_nonzero(fg_mask) > 0:
        ys, xs = np.nonzero(fg_mask)
        # Subsample for speed on large masks while preserving exact coverage estimate
        step = max(1, len(xs) // 4000)
        pts = np.column_stack([xs[::step], ys[::step]]).astype(np.float32).reshape(-1, 1, 2)
    else:
        xs = np.linspace(0, w_s - 1, 20, dtype=np.float32)
        ys = np.linspace(0, h_s - 1, 20, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack([gx.ravel(), gy.ravel()]).reshape(-1, 1, 2)

    warped = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    if len(warped) == 0 or not np.all(np.isfinite(warped)):
        return 0.0, 1.0

    in_bounds = (
        (warped[:, 0] >= 0)
        & (warped[:, 0] < w_d)
        & (warped[:, 1] >= 0)
        & (warped[:, 1] < h_d)
    )
    in_bounds_ratio = float(np.mean(in_bounds))
    return in_bounds_ratio, 1.0 - in_bounds_ratio


def compute_bidirectional_edge_support(
    cad_edges: np.ndarray,
    real_edges: np.ndarray,
    H: np.ndarray,
    fg_mask: Optional[np.ndarray] = None,
    dilation_px: int = 4,
) -> EdgeSupportMetrics:
    """Compute CAD->Real, Real->CAD, symmetric F1 edge overlap, and clipping ratios."""
    if H is None or cad_edges.size == 0 or real_edges.size == 0:
        return EdgeSupportMetrics(0.0, 0.0, 0.0, 0.0, 1.0)

    h_s, w_s = cad_edges.shape[:2]
    h_d, w_d = real_edges.shape[:2]

    in_bounds_ratio, clipping_ratio = compute_projection_completeness(
        H, (h_s, w_s), (h_d, w_d), fg_mask=fg_mask
    )

    masked_cad = (
        cv2.bitwise_and(cad_edges, cad_edges, mask=fg_mask)
        if fg_mask is not None
        else cad_edges
    )
    warped_cad_edges = cv2.warpPerspective(
        masked_cad, H, (w_d, h_d), flags=cv2.INTER_NEAREST
    )
    cad_edge_pixels = warped_cad_edges > 0
    total_cad_edges = int(np.count_nonzero(cad_edge_pixels))
    if total_cad_edges < 20:
        return EdgeSupportMetrics(0.0, 0.0, 0.0, in_bounds_ratio, clipping_ratio)

    k = max(3, dilation_px * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    real_edge_pixels = real_edges > 0
    dilated_real = cv2.dilate(real_edge_pixels.astype(np.uint8), kernel) > 0
    cad_to_real = float(np.count_nonzero(cad_edge_pixels & dilated_real)) / float(total_cad_edges)

    # Real->CAD support evaluated inside the warped CAD foreground ROI
    if fg_mask is not None:
        warped_fg = cv2.warpPerspective(fg_mask, H, (w_d, h_d), flags=cv2.INTER_NEAREST) > 0
    else:
        warped_fg = np.ones((h_d, w_d), dtype=bool)

    real_in_roi = real_edge_pixels & warped_fg
    total_real_in_roi = int(np.count_nonzero(real_in_roi))
    if total_real_in_roi < 20:
        real_to_cad = 0.0
    else:
        dilated_cad = cv2.dilate(cad_edge_pixels.astype(np.uint8), kernel) > 0
        real_to_cad = float(np.count_nonzero(real_in_roi & dilated_cad)) / float(total_real_in_roi)

    if cad_to_real + real_to_cad > 1e-6:
        sym = (2.0 * cad_to_real * real_to_cad) / (cad_to_real + real_to_cad)
    else:
        sym = 0.0

    return EdgeSupportMetrics(
        cad_to_real_support=cad_to_real,
        real_to_cad_support=real_to_cad,
        symmetric_edge_overlap=sym,
        projection_in_bounds_ratio=in_bounds_ratio,
        boundary_clipping_ratio=clipping_ratio,
    )


def compute_edge_overlap(
    cad_edges: np.ndarray,
    real_edges: np.ndarray,
    H: np.ndarray,
    fg_mask: Optional[np.ndarray] = None,
    dilation_px: int = 4,
) -> float:
    """Backward-compatible wrapper returning CAD-to-Real edge support."""
    return compute_bidirectional_edge_support(
        cad_edges, real_edges, H, fg_mask=fg_mask, dilation_px=dilation_px
    ).cad_to_real_support


def compute_alignment_confidence(
    inlier_ratio: float,
    edge_metrics: EdgeSupportMetrics,
    spatial_coverage: float,
    median_reproj_error: Optional[float],
    ecc_correlation: Optional[float],
    max_reproj_thresh: float = 5.0,
    saturation_ref: float = 0.80,
) -> float:
    """Compute an evidence-based alignment score in [0.0, 1.0].

    Note: This is a deterministic heuristic score reflecting measured geometric
    correspondence, bidirectional edge support, and projection completeness —
    not a calibrated statistical probability.
    """
    ref = max(0.30, saturation_ref)
    cad_edge_norm = float(np.clip(edge_metrics.cad_to_real_support / ref, 0.0, 1.0))
    sym_edge_norm = float(np.clip(edge_metrics.symmetric_edge_overlap / ref, 0.0, 1.0))
    ecc_score = float(np.clip(ecc_correlation, 0.0, 1.0)) if ecc_correlation is not None else 0.0
    completeness = float(np.clip(edge_metrics.projection_in_bounds_ratio, 0.0, 1.0))

    if median_reproj_error is not None:
        reproj_score = (
            float(np.clip(1.0 - (median_reproj_error / max(1.0, max_reproj_thresh * 1.5)), 0.0, 1.0))
            if np.isfinite(median_reproj_error)
            else 0.0
        )
        raw = (
            0.25 * sym_edge_norm
            + 0.15 * cad_edge_norm
            + 0.25 * float(np.clip(inlier_ratio / 0.65, 0.0, 1.0))
            + 0.15 * float(np.clip(spatial_coverage / 0.65, 0.0, 1.0))
            + 0.15 * reproj_score
            + 0.05 * ecc_score
        )
    else:
        # Silhouette/ECC fallback: require strong symmetric edge support AND ECC correlation
        raw = (
            0.40 * sym_edge_norm
            + 0.20 * cad_edge_norm
            + 0.40 * ecc_score
        )

    return float(np.clip(raw * completeness, 0.0, 1.0))
