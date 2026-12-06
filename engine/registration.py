"""CAD-to-Real adaptive image registration engine for INTELLIVISION 3D."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from engine.config import PROJECT_NAME, RegistrationConfig, RegistrationStatus
from engine.image_preprocessor import PreprocessedImage, preprocess_image
from engine.registration_metrics import (
    EdgeSupportMetrics,
    HomographyValidation,
    compute_alignment_confidence,
    compute_bidirectional_edge_support,
    compute_reprojection_errors,
    compute_spatial_coverage,
    validate_homography,
)


@dataclass
class RegistrationResult:
    """Structured output of CAD-to-Real image registration."""

    homography: Optional[np.ndarray]  # Original CAD -> Original Real (3x3 float64)
    status: RegistrationStatus
    algorithm_used: str
    cad_keypoints: int
    real_keypoints: int
    good_matches: int
    inlier_count: int
    inlier_ratio: float
    median_reproj_error: Optional[float]
    edge_overlap: float
    cad_to_real_support: float
    real_to_cad_support: float
    symmetric_edge_overlap: float
    projection_in_bounds_ratio: float
    boundary_clipping_ratio: float
    spatial_coverage: float
    ecc_converged: bool
    ecc_correlation: Optional[float]
    alignment_confidence: float
    diagnostic_explanation: str
    artifacts: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize RegistrationResult to JSON-compatible dictionary."""
        d = asdict(self)
        d["status"] = self.status.value
        d["homography"] = self.homography.tolist() if self.homography is not None else None
        if self.median_reproj_error is not None:
            d["median_reproj_error"] = round(self.median_reproj_error, 4)
        for k in (
            "inlier_ratio",
            "edge_overlap",
            "cad_to_real_support",
            "real_to_cad_support",
            "symmetric_edge_overlap",
            "projection_in_bounds_ratio",
            "boundary_clipping_ratio",
            "spatial_coverage",
            "alignment_confidence",
        ):
            d[k] = round(float(d[k]), 4)
        if self.ecc_correlation is not None:
            d["ecc_correlation"] = round(self.ecc_correlation, 4)
        return d


def _scale_homography_to_original(
    H_work: np.ndarray,
    cad_prep: PreprocessedImage,
    real_prep: PreprocessedImage,
) -> np.ndarray:
    """Lift a working-resolution homography back to original CAD -> original Real coordinates."""
    S_cad = np.diag([cad_prep.scale_x, cad_prep.scale_y, 1.0])
    S_real_inv = np.diag([1.0 / real_prep.scale_x, 1.0 / real_prep.scale_y, 1.0])
    H_orig = S_real_inv @ H_work @ S_cad
    if abs(float(H_orig[2, 2])) > 1e-8:
        H_orig = H_orig / float(H_orig[2, 2])
    return H_orig.astype(np.float64)


def _extract_sift_features(
    gray: np.ndarray,
    mask: Optional[np.ndarray],
    config: RegistrationConfig,
) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
    """Extract SIFT keypoints and optional RootSIFT descriptors."""
    sift = cv2.SIFT_create(
        nfeatures=config.sift_nfeatures,
        contrastThreshold=config.sift_contrast_threshold,
        edgeThreshold=config.sift_edge_threshold,
    )
    kps, desc = sift.detectAndCompute(gray, mask)
    if desc is None or len(kps) == 0:
        return [], None

    if config.use_rootsift:
        eps = 1e-7
        desc = desc.astype(np.float32)
        l1 = np.sum(np.abs(desc), axis=1, keepdims=True) + eps
        desc = np.sqrt(desc / l1)
        l2 = np.linalg.norm(desc, axis=1, keepdims=True) + eps
        desc = desc / l2

    return list(kps), desc


def _match_and_filter(
    kps_cad: List[cv2.KeyPoint],
    desc_cad: Optional[np.ndarray],
    kps_real: List[cv2.KeyPoint],
    desc_real: Optional[np.ndarray],
    lowe_ratio: float,
) -> List[cv2.DMatch]:
    """Perform kNN matching, Lowe's ratio test, and duplicate target filtering."""
    if desc_cad is None or desc_real is None or len(desc_cad) < 2 or len(desc_real) < 2:
        return []

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(desc_cad, desc_real, k=2)

    ratio_passed: List[cv2.DMatch] = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < lowe_ratio * n.distance:
            ratio_passed.append(m)

    best_by_train: Dict[int, cv2.DMatch] = {}
    for m in ratio_passed:
        prev = best_by_train.get(m.trainIdx)
        if prev is None or m.distance < prev.distance:
            best_by_train[m.trainIdx] = m

    return sorted(best_by_train.values(), key=lambda x: x.distance)


def _foreground_bbox(fg_mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x, y, w, h) bounding box of non-zero foreground mask."""
    ys, xs = np.nonzero(fg_mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def _refine_with_ecc(
    cad_prep: PreprocessedImage,
    real_prep: PreprocessedImage,
    H_init: np.ndarray,
    config: RegistrationConfig,
) -> Tuple[np.ndarray, bool, Optional[float], EdgeSupportMetrics]:
    """2-stage ECC (Affine -> Homography) refinement; preserves H_init if ECC degrades."""
    baseline_metrics = compute_bidirectional_edge_support(
        cad_prep.edges,
        real_prep.edges,
        H_init,
        fg_mask=cad_prep.fg_mask,
        dilation_px=config.edge_overlap_dilation_px,
    )
    if not config.enable_ecc_refinement:
        return H_init, False, None, baseline_metrics

    tmpl = cad_prep.sobel.astype(np.float32) / 255.0
    inp = real_prep.sobel.astype(np.float32) / 255.0
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        config.ecc_iterations,
        config.ecc_eps,
    )
    roi_bbox = _foreground_bbox(cad_prep.fg_mask)

    best_H = H_init
    best_metrics = baseline_metrics
    best_cc: Optional[float] = None
    ecc_converged = False

    # Stage A: Affine ECC stabilization
    affine_init = H_init[:2, :].astype(np.float32).copy()
    try:
        cc_aff, refined_aff = cv2.findTransformECC(
            tmpl,
            inp,
            affine_init,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=cad_prep.fg_mask,
            gaussFiltSize=5,
        )
        cand_H = np.vstack([refined_aff.astype(np.float64), [0.0, 0.0, 1.0]])
        val_aff = validate_homography(
            cand_H, cad_prep.work_shape, real_prep.work_shape, config, src_roi_bbox=roi_bbox
        )
        if val_aff.is_valid:
            m_aff = compute_bidirectional_edge_support(
                cad_prep.edges,
                real_prep.edges,
                cand_H,
                fg_mask=cad_prep.fg_mask,
                dilation_px=config.edge_overlap_dilation_px,
            )
            if m_aff.symmetric_edge_overlap >= best_metrics.symmetric_edge_overlap - 0.015:
                best_H = cand_H
                best_metrics = m_aff
                best_cc = float(cc_aff)
                ecc_converged = True
    except cv2.error:
        pass

    # Stage B: Full Homography ECC refinement
    warp_matrix = best_H.astype(np.float32).copy()
    try:
        cc_hom, refined_hom = cv2.findTransformECC(
            tmpl,
            inp,
            warp_matrix,
            cv2.MOTION_HOMOGRAPHY,
            criteria,
            inputMask=cad_prep.fg_mask,
            gaussFiltSize=5,
        )
        refined64 = refined_hom.astype(np.float64)
        val_hom = validate_homography(
            refined64,
            cad_prep.work_shape,
            real_prep.work_shape,
            config,
            src_roi_bbox=roi_bbox,
        )
        if val_hom.is_valid:
            m_hom = compute_bidirectional_edge_support(
                cad_prep.edges,
                real_prep.edges,
                refined64,
                fg_mask=cad_prep.fg_mask,
                dilation_px=config.edge_overlap_dilation_px,
            )
            if m_hom.symmetric_edge_overlap >= best_metrics.symmetric_edge_overlap - 0.005:
                return refined64, True, float(cc_hom), m_hom
    except cv2.error:
        pass

    return best_H, ecc_converged, best_cc, best_metrics


def _silhouette_fallback_registration(
    cad_prep: PreprocessedImage,
    real_prep: PreprocessedImage,
    config: RegistrationConfig,
) -> Tuple[Optional[np.ndarray], bool, Optional[float], EdgeSupportMetrics]:
    """Multi-scale silhouette fallback evaluated by bidirectional edge support & ECC.

    Avoids selecting a partial/shrunk scale peak based solely on TM_CCOEFF_NORMED.
    Instead, evaluates top scale candidates with bidirectional edge support,
    boundary completeness, and Affine ECC correlation before full refinement.
    """
    empty_metrics = EdgeSupportMetrics(0.0, 0.0, 0.0, 0.0, 1.0)
    if not config.enable_silhouette_fallback:
        return None, False, None, empty_metrics

    roi_bbox = _foreground_bbox(cad_prep.fg_mask)
    if roi_bbox is None:
        return None, False, None, empty_metrics

    rx, ry, rw, rh = roi_bbox
    if rw < 24 or rh < 24:
        return None, False, None, empty_metrics

    cad_tmpl_sobel = cad_prep.sobel[ry : ry + rh, rx : rx + rw]
    real_sobel = real_prep.sobel
    rh_img, rw_img = real_sobel.shape[:2]

    candidates: List[Tuple[float, np.ndarray]] = []
    for scale in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20):
        tw = int(round(rw * scale))
        th = int(round(rh * scale))
        if tw < 20 or th < 20 or tw >= rw_img or th >= rh_img:
            continue
        resized_tmpl = cv2.resize(cad_tmpl_sobel, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(real_sobel, resized_tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.12:
            continue

        tx = float(max_loc[0]) - float(rx) * scale
        ty = float(max_loc[1]) - float(ry) * scale
        H_cand = np.array(
            [[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        val = validate_homography(
            H_cand,
            cad_prep.work_shape,
            real_prep.work_shape,
            config,
            src_roi_bbox=roi_bbox,
        )
        if not val.is_valid:
            continue

        m = compute_bidirectional_edge_support(
            cad_prep.edges,
            real_prep.edges,
            H_cand,
            fg_mask=cad_prep.fg_mask,
            dilation_px=config.edge_overlap_dilation_px,
        )
        if m.boundary_clipping_ratio > config.max_boundary_clipping_ratio:
            continue

        # Pre-rank using NCC * symmetric edge support * in-bounds completeness
        pre_score = float(max_val) * max(0.05, m.symmetric_edge_overlap) * m.projection_in_bounds_ratio
        candidates.append((pre_score, H_cand))

    if not candidates:
        return None, False, None, empty_metrics

    # Sort descending and keep up to top 4 scale-diverse candidates for ECC verification
    candidates.sort(key=lambda item: item[0], reverse=True)
    top_candidates = [H_c for _, H_c in candidates[:4]]

    tmpl = cad_prep.sobel.astype(np.float32) / 255.0
    inp = real_prep.sobel.astype(np.float32) / 255.0
    fast_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 45, 1e-4)

    best_rank = -1.0
    best_H_init: Optional[np.ndarray] = None

    for H_cand in top_candidates:
        try:
            cc_aff, refined_aff = cv2.findTransformECC(
                tmpl,
                inp,
                H_cand[:2, :].astype(np.float32).copy(),
                cv2.MOTION_AFFINE,
                fast_criteria,
                inputMask=cad_prep.fg_mask,
                gaussFiltSize=5,
            )
            H_aff = np.vstack([refined_aff.astype(np.float64), [0.0, 0.0, 1.0]])
            val_aff = validate_homography(
                H_aff, cad_prep.work_shape, real_prep.work_shape, config, src_roi_bbox=roi_bbox
            )
            if not val_aff.is_valid:
                continue
            m_aff = compute_bidirectional_edge_support(
                cad_prep.edges,
                real_prep.edges,
                H_aff,
                fg_mask=cad_prep.fg_mask,
                dilation_px=config.edge_overlap_dilation_px,
            )
            rank_score = (
                max(0.0, float(cc_aff))
                * m_aff.symmetric_edge_overlap
                * m_aff.projection_in_bounds_ratio
            )
            if rank_score > best_rank:
                best_rank = rank_score
                best_H_init = H_aff
        except cv2.error:
            continue

    if best_H_init is None:
        best_H_init = top_candidates[0]

    refined_H, ecc_ok, ecc_cc, edge_metrics = _refine_with_ecc(
        cad_prep, real_prep, best_H_init, config
    )
    if (
        edge_metrics.symmetric_edge_overlap < config.min_symmetric_edge_overlap_low_conf
        and edge_metrics.cad_to_real_support < config.min_edge_overlap_low_conf
    ):
        return None, ecc_ok, ecc_cc, edge_metrics

    return refined_H, ecc_ok, ecc_cc, edge_metrics


def _save_visual_artifacts(
    cad_prep: PreprocessedImage,
    real_prep: PreprocessedImage,
    H_work: Optional[np.ndarray],
    kps_cad: List[cv2.KeyPoint],
    kps_real: List[cv2.KeyPoint],
    good_matches: List[cv2.DMatch],
    inlier_mask: Optional[np.ndarray],
    result: RegistrationResult,
    output_dir: Path,
) -> Dict[str, str]:
    """Save feature match, registered CAD, side-by-side, alpha overlay, and diagnostic images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}

    matches_path = output_dir / "feature_matches.png"
    if len(good_matches) > 0 and len(kps_cad) > 0 and len(kps_real) > 0:
        inlier_flags = (
            inlier_mask.ravel().tolist() if inlier_mask is not None else [0] * len(good_matches)
        )
        match_vis = cv2.drawMatches(
            cad_prep.work_bgr,
            kps_cad,
            real_prep.work_bgr,
            kps_real,
            good_matches,
            None,
            matchColor=(72, 199, 116),
            singlePointColor=(120, 120, 140),
            matchesMask=inlier_flags,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
    else:
        match_vis = np.hstack([cad_prep.work_bgr, real_prep.work_bgr])
    cv2.imwrite(str(matches_path), match_vis)
    artifacts["feature_matches"] = str(matches_path)

    h_r, w_r = real_prep.work_shape
    if H_work is not None:
        warped_cad = cv2.warpPerspective(cad_prep.work_bgr, H_work, (w_r, h_r))
        warped_fg = cv2.warpPerspective(
            cad_prep.fg_mask, H_work, (w_r, h_r), flags=cv2.INTER_NEAREST
        )
        warped_edges = cv2.warpPerspective(
            cv2.bitwise_and(cad_prep.edges, cad_prep.edges, mask=cad_prep.fg_mask),
            H_work,
            (w_r, h_r),
            flags=cv2.INTER_NEAREST,
        )
    else:
        warped_cad = np.zeros_like(real_prep.work_bgr)
        warped_fg = np.zeros((h_r, w_r), dtype=np.uint8)
        warped_edges = np.zeros((h_r, w_r), dtype=np.uint8)

    reg_path = output_dir / "registered_cad.png"
    cv2.imwrite(str(reg_path), warped_cad)
    artifacts["registered_cad"] = str(reg_path)

    cad_resized = cv2.resize(cad_prep.work_bgr, (w_r, h_r), interpolation=cv2.INTER_AREA)
    sbs = np.hstack([cad_resized, real_prep.work_bgr, warped_cad])
    for idx, title in enumerate(["CAD Reference", "Real Assembly", "Registered CAD"]):
        cv2.putText(
            sbs,
            title,
            (idx * w_r + 16, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    sbs_path = output_dir / "side_by_side.png"
    cv2.imwrite(str(sbs_path), sbs)
    artifacts["side_by_side"] = str(sbs_path)

    alpha_img = real_prep.work_bgr.copy()
    fg_bool = warped_fg > 0
    if np.any(fg_bool):
        blended = cv2.addWeighted(real_prep.work_bgr, 0.55, warped_cad, 0.45, 0)
        alpha_img[fg_bool] = blended[fg_bool]
        alpha_img[warped_edges > 0] = (0, 235, 180)
    alpha_path = output_dir / "alpha_overlay.png"
    cv2.imwrite(str(alpha_path), alpha_img)
    artifacts["alpha_overlay"] = str(alpha_path)

    diag = real_prep.work_bgr.copy()
    k = max(3, 4 * 2 + 1)
    dil_real = cv2.dilate((real_prep.edges > 0).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    cad_e = warped_edges > 0
    diag[cad_e & dil_real] = (72, 220, 120)
    diag[cad_e & (~dil_real)] = (220, 60, 220)

    banner_h = 110
    canvas = np.full((h_r + banner_h, w_r, 3), (22, 25, 30), dtype=np.uint8)
    canvas[banner_h:, :] = diag

    status_col = {
        RegistrationStatus.SUCCESS: (72, 199, 116),
        RegistrationStatus.LOW_CONFIDENCE: (45, 179, 245),
        RegistrationStatus.FAILED: (72, 72, 235),
    }[result.status]

    cv2.putText(
        canvas,
        f"{PROJECT_NAME} | Registration: {result.status.value} ({result.algorithm_used})",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        status_col,
        2,
        cv2.LINE_AA,
    )
    ecc_str = f"{result.ecc_correlation:.3f}" if result.ecc_correlation is not None else "N/A"
    cv2.putText(
        canvas,
        f"CAD->Real: {result.cad_to_real_support:.2f} | Real->CAD: {result.real_to_cad_support:.2f} | "
        f"SymOv: {result.symmetric_edge_overlap:.2f} | Clip: {result.boundary_clipping_ratio:.2f} | "
        f"ECC: {ecc_str} | Conf: {result.alignment_confidence:.2f}",
        (16, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (225, 230, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Green edges: CAD supported by Real | Magenta edges: CAD unsupported",
        (16, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (170, 180, 195),
        1,
        cv2.LINE_AA,
    )
    diag_path = output_dir / "registration_diagnostic.png"
    cv2.imwrite(str(diag_path), canvas)
    artifacts["registration_diagnostic"] = str(diag_path)

    return artifacts


def register_cad_to_real(
    cad_image: np.ndarray,
    real_image: np.ndarray,
    cad_mask: Optional[np.ndarray] = None,
    config: Optional[RegistrationConfig] = None,
    output_dir: Optional[Path] = None,
) -> RegistrationResult:
    """Register a CAD reference image to a physical assembly photograph."""
    cfg = config or RegistrationConfig()
    cad_prep = preprocess_image(cad_image, config=cfg, mask=cad_mask)
    real_prep = preprocess_image(real_image, config=cfg, mask=None)

    kps_cad, desc_cad = _extract_sift_features(cad_prep.clahe, cad_prep.fg_mask, cfg)
    kps_real, desc_real = _extract_sift_features(real_prep.clahe, None, cfg)
    good_matches = _match_and_filter(kps_cad, desc_cad, kps_real, desc_real, cfg.lowe_ratio)

    roi_bbox = _foreground_bbox(cad_prep.fg_mask)
    H_work: Optional[np.ndarray] = None
    inlier_mask: Optional[np.ndarray] = None
    inlier_count = 0
    inlier_ratio = 0.0
    median_reproj: Optional[float] = None
    spatial_cov = 0.0
    edge_metrics = EdgeSupportMetrics(0.0, 0.0, 0.0, 0.0, 1.0)
    ecc_ok = False
    ecc_cc: Optional[float] = None
    algorithm_used = "NONE"
    used_fallback = False
    reasons: List[str] = []

    if len(good_matches) >= cfg.min_good_matches:
        src_pts = np.float32([kps_cad[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kps_real[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        method_name = "USAC_MAGSAC" if method != cv2.RANSAC else "RANSAC"
        H_cand, mask_cand = cv2.findHomography(
            src_pts, dst_pts, method=method, ransacReprojThreshold=cfg.magsac_reproj_thresh
        )

        if H_cand is not None and mask_cand is not None:
            inlier_count = int(np.count_nonzero(mask_cand))
            inlier_ratio = float(inlier_count) / float(len(good_matches))
            median_reproj, _ = compute_reprojection_errors(H_cand, src_pts, dst_pts, mask_cand)

            inlier_pts_cad = src_pts.reshape(-1, 2)[mask_cand.ravel().astype(bool)]
            spatial_cov = compute_spatial_coverage(inlier_pts_cad, cad_prep.work_shape)

            val: HomographyValidation = validate_homography(
                H_cand,
                cad_prep.work_shape,
                real_prep.work_shape,
                cfg,
                src_roi_bbox=roi_bbox,
            )

            if (
                val.is_valid
                and inlier_count >= cfg.min_inliers
                and inlier_ratio >= cfg.min_inlier_ratio
                and median_reproj <= cfg.max_median_reproj_error
            ):
                H_work, ecc_ok, ecc_cc, edge_metrics = _refine_with_ecc(
                    cad_prep, real_prep, H_cand, cfg
                )
                inlier_mask = mask_cand
                feat_tag = "SIFT+RootSIFT" if cfg.use_rootsift else "SIFT"
                algorithm_used = f"{feat_tag}+{method_name}" + ("+ECC" if ecc_ok else "")
            else:
                reasons.extend(val.reasons)
                if inlier_count < cfg.min_inliers:
                    reasons.append(f"LOW_INLIERS({inlier_count}<{cfg.min_inliers})")
                if inlier_ratio < cfg.min_inlier_ratio:
                    reasons.append(f"LOW_INLIER_RATIO({inlier_ratio:.2f})")
                if median_reproj > cfg.max_median_reproj_error:
                    reasons.append(f"HIGH_REPROJ_ERROR({median_reproj:.2f})")
        else:
            reasons.append("HOMOGRAPHY_ESTIMATION_FAILED")
    else:
        reasons.append(f"INSUFFICIENT_MATCHES({len(good_matches)}<{cfg.min_good_matches})")

    if H_work is None:
        fb_H, fb_ecc_ok, fb_ecc_cc, fb_metrics = _silhouette_fallback_registration(
            cad_prep, real_prep, cfg
        )
        if fb_H is not None:
            H_work = fb_H
            ecc_ok = fb_ecc_ok
            ecc_cc = fb_ecc_cc
            edge_metrics = fb_metrics
            algorithm_used = "SILHOUETTE_NCC+ECC"
            median_reproj = None
            used_fallback = True
            reasons.append("USED_SILHOUETTE_FALLBACK")
        else:
            reasons.append("SILHOUETTE_FALLBACK_INSUFFICIENT")

    if H_work is None:
        status = RegistrationStatus.FAILED
        H_orig = None
        confidence = 0.0
        explanation = "Registration FAILED: " + "; ".join(reasons)
    else:
        H_orig = _scale_homography_to_original(H_work, cad_prep, real_prep)
        confidence = compute_alignment_confidence(
            inlier_ratio=inlier_ratio,
            edge_metrics=edge_metrics,
            spatial_coverage=spatial_cov,
            median_reproj_error=median_reproj,
            ecc_correlation=ecc_cc,
            max_reproj_thresh=cfg.magsac_reproj_thresh,
            saturation_ref=cfg.edge_overlap_saturation_ref,
        )

        if used_fallback:
            ecc_val = ecc_cc if ecc_cc is not None else 0.0
            if (
                edge_metrics.cad_to_real_support >= cfg.min_edge_overlap_success
                and edge_metrics.symmetric_edge_overlap >= cfg.min_symmetric_edge_overlap_success
                and edge_metrics.boundary_clipping_ratio <= cfg.max_boundary_clipping_ratio
                and ecc_ok
                and ecc_val >= cfg.min_fallback_ecc_success
                and confidence >= cfg.fallback_success_confidence_threshold
            ):
                status = RegistrationStatus.SUCCESS
                explanation = (
                    f"Registration SUCCESS via {algorithm_used}: "
                    f"sym_ov={edge_metrics.symmetric_edge_overlap:.2f}, ecc={ecc_val:.2f}, "
                    f"conf={confidence:.2f}."
                )
            elif (
                edge_metrics.symmetric_edge_overlap >= cfg.min_symmetric_edge_overlap_low_conf
                and ecc_val >= cfg.min_fallback_ecc_low_conf
                and confidence >= cfg.fallback_low_conf_threshold
            ):
                status = RegistrationStatus.LOW_CONFIDENCE
                explanation = (
                    f"Registration LOW_CONFIDENCE via {algorithm_used}: "
                    f"sym_ov={edge_metrics.symmetric_edge_overlap:.2f}, ecc={ecc_val:.2f}, "
                    f"clip={edge_metrics.boundary_clipping_ratio:.2f}, conf={confidence:.2f}."
                )
            else:
                status = RegistrationStatus.FAILED
                H_orig = None
                H_work = None
                explanation = (
                    f"Registration FAILED fallback gate ({algorithm_used}): "
                    f"sym_ov={edge_metrics.symmetric_edge_overlap:.2f}, ecc={ecc_val:.2f}, "
                    f"conf={confidence:.2f}."
                )
        else:
            if (
                edge_metrics.cad_to_real_support >= cfg.min_edge_overlap_success
                and edge_metrics.symmetric_edge_overlap >= cfg.min_symmetric_edge_overlap_success
                and edge_metrics.boundary_clipping_ratio <= cfg.max_boundary_clipping_ratio
                and spatial_cov >= cfg.min_spatial_coverage
                and confidence >= cfg.success_confidence_threshold
            ):
                status = RegistrationStatus.SUCCESS
                explanation = (
                    f"Registration SUCCESS via {algorithm_used}: "
                    f"sym_ov={edge_metrics.symmetric_edge_overlap:.2f}, conf={confidence:.2f}."
                )
            elif (
                edge_metrics.cad_to_real_support >= cfg.min_edge_overlap_low_conf
                and confidence >= cfg.low_conf_confidence_threshold
            ):
                status = RegistrationStatus.LOW_CONFIDENCE
                explanation = (
                    f"Registration LOW_CONFIDENCE via {algorithm_used}: "
                    f"sym_ov={edge_metrics.symmetric_edge_overlap:.2f}, cov={spatial_cov:.2f}, "
                    f"conf={confidence:.2f}."
                )
            else:
                status = RegistrationStatus.FAILED
                H_orig = None
                H_work = None
                explanation = (
                    f"Registration FAILED quality gate ({algorithm_used}): "
                    f"sym_ov={edge_metrics.symmetric_edge_overlap:.2f}, conf={confidence:.2f}."
                )

    result = RegistrationResult(
        homography=H_orig,
        status=status,
        algorithm_used=algorithm_used,
        cad_keypoints=len(kps_cad),
        real_keypoints=len(kps_real),
        good_matches=len(good_matches),
        inlier_count=inlier_count,
        inlier_ratio=inlier_ratio,
        median_reproj_error=median_reproj,
        edge_overlap=edge_metrics.cad_to_real_support,
        cad_to_real_support=edge_metrics.cad_to_real_support,
        real_to_cad_support=edge_metrics.real_to_cad_support,
        symmetric_edge_overlap=edge_metrics.symmetric_edge_overlap,
        projection_in_bounds_ratio=edge_metrics.projection_in_bounds_ratio,
        boundary_clipping_ratio=edge_metrics.boundary_clipping_ratio,
        spatial_coverage=spatial_cov,
        ecc_converged=ecc_ok,
        ecc_correlation=ecc_cc,
        alignment_confidence=confidence,
        diagnostic_explanation=explanation,
    )

    if output_dir is not None:
        result.artifacts = _save_visual_artifacts(
            cad_prep=cad_prep,
            real_prep=real_prep,
            H_work=H_work,
            kps_cad=kps_cad,
            kps_real=kps_real,
            good_matches=good_matches,
            inlier_mask=inlier_mask,
            result=result,
            output_dir=output_dir,
        )

    return result
