"""2D spatial geometry, fragment extraction, and coordinate warping for INTELLIVISION 3D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from engine.cad_parser import ComponentRecord


@dataclass
class ComponentFragment:
    """Single connected region extracted from a CAD component's stencil mask."""

    fragment_id: str
    fragment_index: int
    cad_mask: np.ndarray              # Binary uint8 (0 or 255) in CAD mask space
    cad_bbox: Tuple[int, int, int, int]
    cad_centroid: Tuple[float, float]
    cad_area: int
    area_weight: float                # Fraction of total significant component area


@dataclass
class WarpedComponentGeometry:
    """CAD component or fragment geometry projected into real-image coordinates."""

    expected_mask: np.ndarray              # Binary uint8 (0 or 255) in target space
    expected_bbox: Tuple[int, int, int, int]  # (x, y, w, h) clamped to image bounds
    expected_centroid: Tuple[float, float]    # (cx, cy) in target coordinates
    expected_area: int
    in_bounds_fraction: float
    is_empty_projection: bool


def extract_component_fragments(
    component: ComponentRecord,
    cad_mask_array: np.ndarray,
    min_fragment_area_px: int = 40,
    min_relative_area: float = 0.05,
) -> List[ComponentFragment]:
    """Extract significant connected fragments from a component's CAD mask.

    Filters out tiny anti-aliasing / rasterization boundary specks so that only
    structurally meaningful regions (>= min_fragment_area_px and >= min_relative_area
    of total component area) are evaluated as separate fragments.
    """
    binary = np.where(cad_mask_array == component.stencil_value, np.uint8(255), np.uint8(0))
    total_raw = int(np.count_nonzero(binary))
    if total_raw == 0:
        return []

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    raw_regions: List[Tuple[int, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        raw_regions.append((lbl, area))

    min_area = max(min_fragment_area_px, int(round(total_raw * min_relative_area)))
    significant = [(lbl, area) for lbl, area in raw_regions if area >= min_area]
    if not significant and raw_regions:
        significant = [max(raw_regions, key=lambda x: x[1])]

    significant.sort(key=lambda x: x[1], reverse=True)
    total_area = float(max(1, sum(a for _, a in significant)))

    fragments: List[ComponentFragment] = []
    for idx, (lbl, area) in enumerate(significant, start=1):
        frag_mask = np.where(labels == lbl, np.uint8(255), np.uint8(0))
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        fragments.append(
            ComponentFragment(
                fragment_id=f"{component.component_id}_f{idx}",
                fragment_index=idx,
                cad_mask=frag_mask,
                cad_bbox=(x, y, w, h),
                cad_centroid=(cx, cy),
                cad_area=area,
                area_weight=float(area) / total_area,
            )
        )

    return fragments


def warp_binary_mask_to_target(
    binary_cad_mask: np.ndarray,
    cad_centroid: Tuple[float, float],
    H_cad_to_target: np.ndarray,
    target_shape: Tuple[int, int],
) -> WarpedComponentGeometry:
    """Warp a binary CAD mask (component or fragment) into target-image coordinates."""
    h_t, w_t = target_shape
    total_cad_px = int(np.count_nonzero(binary_cad_mask))

    if total_cad_px == 0:
        return WarpedComponentGeometry(
            expected_mask=np.zeros((h_t, w_t), dtype=np.uint8),
            expected_bbox=(0, 0, 0, 0),
            expected_centroid=(0.0, 0.0),
            expected_area=0,
            in_bounds_fraction=0.0,
            is_empty_projection=True,
        )

    pt_arr = np.array([[[cad_centroid[0], cad_centroid[1]]]], dtype=np.float32)
    warped_c = cv2.perspectiveTransform(pt_arr, H_cad_to_target.astype(np.float64))[0, 0]
    exp_cx, exp_cy = float(warped_c[0]), float(warped_c[1])

    warped_mask = cv2.warpPerspective(
        binary_cad_mask,
        H_cad_to_target.astype(np.float64),
        (w_t, h_t),
        flags=cv2.INTER_LINEAR,
    )
    # Use a low threshold (32) so thin 1-2px rings/slivers survive downsampling
    warped_mask = np.where(warped_mask >= 32, np.uint8(255), np.uint8(0))
    in_bounds_px = int(np.count_nonzero(warped_mask))

    # Compute analytic in-bounds fraction from the warped CAD bounding box
    ys_c, xs_c = np.nonzero(binary_cad_mask)
    cx0, cx1 = float(xs_c.min()), float(xs_c.max()) + 1.0
    cy0, cy1 = float(ys_c.min()), float(ys_c.max()) + 1.0
    corners = np.array([[[cx0, cy0]], [[cx1, cy0]], [[cx1, cy1]], [[cx0, cy1]]], dtype=np.float32)
    wc = cv2.perspectiveTransform(corners, H_cad_to_target.astype(np.float64)).reshape(-1, 2)
    wx0, wy0 = float(wc[:, 0].min()), float(wc[:, 1].min())
    wx1, wy1 = float(wc[:, 0].max()), float(wc[:, 1].max())
    box_area = max(1e-4, (wx1 - wx0) * (wy1 - wy0))
    ix0, iy0 = max(0.0, wx0), max(0.0, wy0)
    ix1, iy1 = min(float(w_t), wx1), min(float(h_t), wy1)
    inter_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    in_bounds_fraction = float(np.clip(inter_area / box_area, 0.0, 1.0))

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


def warp_component_to_target(
    component: ComponentRecord,
    cad_mask_array: np.ndarray,
    H_cad_to_target: np.ndarray,
    target_shape: Tuple[int, int],
) -> WarpedComponentGeometry:
    """Warp a full CAD component mask into target-image coordinates via H."""
    binary_cad = np.where(cad_mask_array == component.stencil_value, np.uint8(255), np.uint8(0))
    return warp_binary_mask_to_target(
        binary_cad, component.centroid, H_cad_to_target, target_shape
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
