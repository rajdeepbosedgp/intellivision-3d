"""2D spatial geometry, coordinate warping, and displacement analysis for INTELLIVISION 3D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from engine.cad_parser import ComponentRecord


@dataclass
class WarpedComponentGeometry:
    """CAD component geometry projected into real-image coordinates."""

    expected_mask: np.ndarray              # Binary uint8 (0 or 255) in working/target space
    expected_bbox: Tuple[int, int, int, int]  # (x, y, w, h) clamped to image bounds
    expected_centroid: Tuple[float, float]    # (cx, cy) in target coordinates
    expected_area: int
    in_bounds_fraction: float
    is_empty_projection: bool


def warp_component_to_target(
    component: ComponentRecord,
    cad_mask_array: np.ndarray,
    H_cad_to_target: np.ndarray,
    target_shape: Tuple[int, int],
) -> WarpedComponentGeometry:
    """Warp a single CAD component mask into target-image coordinates via H."""
    h_t, w_t = target_shape
    binary_cad = np.where(cad_mask_array == component.stencil_value, np.uint8(255), np.uint8(0))
    total_cad_px = int(np.count_nonzero(binary_cad))

    if total_cad_px == 0:
        return WarpedComponentGeometry(
            expected_mask=np.zeros((h_t, w_t), dtype=np.uint8),
            expected_bbox=(0, 0, 0, 0),
            expected_centroid=(0.0, 0.0),
            expected_area=0,
            in_bounds_fraction=0.0,
            is_empty_projection=True,
        )

    # Warp component centroid analytically to measure in-bounds completeness
    cx_c, cy_c = component.centroid
    pt_arr = np.array([[[cx_c, cy_c]]], dtype=np.float32)
    warped_c = cv2.perspectiveTransform(pt_arr, H_cad_to_target.astype(np.float64))[0, 0]
    exp_cx, exp_cy = float(warped_c[0]), float(warped_c[1])

    warped_mask = cv2.warpPerspective(
        binary_cad,
        H_cad_to_target.astype(np.float64),
        (w_t, h_t),
        flags=cv2.INTER_NEAREST,
    )
    in_bounds_px = int(np.count_nonzero(warped_mask))

    # Estimate expected projected area using local Jacobian/scale of H
    det_scale = max(1e-4, abs(float(np.linalg.det(H_cad_to_target[:2, :2]))))
    expected_full_px = max(1.0, float(total_cad_px) * det_scale)
    in_bounds_fraction = float(np.clip(in_bounds_px / expected_full_px, 0.0, 1.0))

    if in_bounds_px == 0:
        return WarpedComponentGeometry(
            expected_mask=warped_mask,
            expected_bbox=(0, 0, 0, 0),
            expected_centroid=(exp_cx, exp_cy),
            expected_area=0,
            in_bounds_fraction=0.0,
            is_empty_projection=True,
        )

    ys, xs = np.nonzero(warped_mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    return WarpedComponentGeometry(
        expected_mask=warped_mask,
        expected_bbox=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
        expected_centroid=(float(xs.mean()), float(ys.mean())),
        expected_area=in_bounds_px,
        in_bounds_fraction=in_bounds_fraction,
        is_empty_projection=False,
    )


def compute_local_displacement(
    expected_centroid: Tuple[float, float],
    detected_centroid: Optional[Tuple[float, float]],
    expected_bbox: Tuple[int, int, int, int],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute (euclidean_px, normalized_by_size) displacement between expected and detected."""
    if detected_centroid is None:
        return None, None
    dx = float(detected_centroid[0]) - float(expected_centroid[0])
    dy = float(detected_centroid[1]) - float(expected_centroid[1])
    dist = float(np.hypot(dx, dy))
    char_size = max(1.0, float(np.sqrt(max(1, expected_bbox[2] * expected_bbox[3]))))
    return dist, dist / char_size
