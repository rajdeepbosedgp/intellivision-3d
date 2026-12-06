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
        # Note: unnormalized pixel homographies naturally have large cond due to translation;
        # check extreme conditioning only as a hard blow-up guard, while aspect guards A.
        reasons.append(f"EXTREME_CONDITION_NUMBER({cond:.1e})")
    if persp > config.max_perspective_norm:
        reasons.append(f"EXTREME_PERSPECTIVE({persp:.5f})")

    # Check warped quadrilateral convexity and area ratio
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

        # Ensure projected quad stays reasonably near destination frame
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


def compute_edge_overlap(
    cad_edges: np.ndarray,
    real_edges: np.ndarray,
    H: np.ndarray,
    fg_mask: Optional[np.ndarray] = None,
    dilation_px: int = 4,
) -> float:
    """Compute fraction of warped CAD foreground edges supported by real image edges."""
    if H is None or cad_edges.size == 0 or real_edges.size == 0:
        return 0.0

    h_d, w_d = real_edges.shape[:2]
    masked_cad = cv2.bitwise_and(cad_edges, cad_edges, mask=fg_mask) if fg_mask is not None else cad_edges

    warped_cad_edges = cv2.warpPerspective(
        masked_cad, H, (w_d, h_d), flags=cv2.INTER_NEAREST
    )
    cad_edge_pixels = warped_cad_edges > 0
    total_cad_edges = int(np.count_nonzero(cad_edge_pixels))
    if total_cad_edges < 20:
        return 0.0

    k = max(3, dilation_px * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated_real = cv2.dilate((real_edges > 0).astype(np.uint8), kernel)

    supported = int(np.count_nonzero(cad_edge_pixels & (dilated_real > 0)))
    return float(supported) / float(total_cad_edges)


def compute_alignment_confidence(
    inlier_ratio: float,
    edge_overlap: float,
    spatial_coverage: float,
    median_reproj_error: Optional[float],
    ecc_correlation: Optional[float],
    max_reproj_thresh: float = 5.0,
) -> float:
    """Compute an evidence-based alignment score in [0.0, 1.0].

    Note: This is a deterministic heuristic score reflecting measured geometric
    correspondence and edge support, not a calibrated statistical probability.
    """
    reproj_score = 0.0
    if median_reproj_error is not None and np.isfinite(median_reproj_error):
        reproj_score = float(np.clip(1.0 - (median_reproj_error / max(1.0, max_reproj_thresh * 1.5)), 0.0, 1.0))

    ecc_score = float(np.clip(ecc_correlation, 0.0, 1.0)) if ecc_correlation is not None else 0.0

    if median_reproj_error is not None:
        # Feature-based registration: weight geometric + edge + coverage + ECC
        score = (
            0.35 * float(np.clip(edge_overlap / 0.55, 0.0, 1.0))
            + 0.25 * float(np.clip(inlier_ratio / 0.65, 0.0, 1.0))
            + 0.20 * float(np.clip(spatial_coverage / 0.65, 0.0, 1.0))
            + 0.15 * reproj_score
            + 0.05 * ecc_score
        )
    else:
        # Silhouette/ECC fallback: edge overlap & ECC correlation carry the evidence
        score = (
            0.65 * float(np.clip(edge_overlap / 0.50, 0.0, 1.0))
            + 0.35 * ecc_score
        )

    return float(np.clip(score, 0.0, 1.0))
