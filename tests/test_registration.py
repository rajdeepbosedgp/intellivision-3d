"""Automated unit tests for image preprocessing, homography validation, and registration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from engine.config import RegistrationConfig, RegistrationStatus
from engine.image_preprocessor import (
    ImagePreprocessError,
    load_image,
    preprocess_image,
)
from engine.registration import register_cad_to_real
from engine.registration_metrics import (
    EdgeSupportMetrics,
    compute_alignment_confidence,
    compute_bidirectional_edge_support,
    compute_projection_completeness,
    validate_homography,
)


def _make_textured_assembly(h: int = 360, w: int = 480, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic synthetic textured assembly image and foreground mask."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 25, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Assembly body with rich deterministic features
    cv2.rectangle(img, (80, 60), (400, 300), (150, 165, 180), -1)
    cv2.rectangle(mask, (80, 60), (400, 300), 1, -1)

    for i in range(18):
        cx = int(rng.integers(100, 380))
        cy = int(rng.integers(80, 280))
        r = int(rng.integers(8, 22))
        col = tuple(int(c) for c in rng.integers(40, 240, size=3))
        cv2.circle(img, (cx, cy), r, col, -1)
        cv2.circle(img, (cx, cy), max(2, r // 2), (20, 20, 20), 2)
        cv2.putText(img, f"P{i}", (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (250, 250, 250), 1)

    # Add fine grid lines for crisp corner/edge keypoints
    for x in range(100, 390, 35):
        cv2.line(img, (x, 70), (x, 290), (60, 75, 90), 1)
    for y in range(80, 290, 35):
        cv2.line(img, (90, y), (390, y), (60, 75, 90), 1)

    return img, mask


def test_identical_images_register_success() -> None:
    """Identical CAD and real images must register with near-identity homography."""
    cad, mask = _make_textured_assembly()
    res = register_cad_to_real(cad, cad.copy(), cad_mask=mask)

    assert res.status == RegistrationStatus.SUCCESS
    assert res.homography is not None
    assert np.allclose(res.homography, np.eye(3), atol=2.0)
    assert res.edge_overlap >= 0.70
    assert res.alignment_confidence >= 0.65


def test_known_synthetic_translation() -> None:
    """Known translation (dx=28, dy=-18) is recovered accurately."""
    cad, mask = _make_textured_assembly()
    M_true = np.float32([[1, 0, 28], [0, 1, -18]])
    real = cv2.warpAffine(cad, M_true, (cad.shape[1], cad.shape[0]))

    res = register_cad_to_real(cad, real, cad_mask=mask)
    assert res.status == RegistrationStatus.SUCCESS
    assert res.homography is not None
    assert abs(res.homography[0, 2] - 28.0) < 3.0
    assert abs(res.homography[1, 2] - (-18.0)) < 3.0


def test_known_synthetic_rotation() -> None:
    """Known 12-degree rotation around center is recovered accurately."""
    cad, mask = _make_textured_assembly()
    h, w = cad.shape[:2]
    center = (w / 2.0, h / 2.0)
    M_rot = cv2.getRotationMatrix2D(center, 12.0, 1.0)
    real = cv2.warpAffine(cad, M_rot, (w, h))

    res = register_cad_to_real(cad, real, cad_mask=mask)
    assert res.status == RegistrationStatus.SUCCESS
    assert res.homography is not None

    pt = np.array([[[w * 0.5, h * 0.5]]], dtype=np.float32)
    warped_center = cv2.perspectiveTransform(pt, res.homography)[0, 0]
    assert np.linalg.norm(warped_center - np.array([w * 0.5, h * 0.5])) < 4.0


def test_different_image_dimensions() -> None:
    """Registration handles different CAD and Real resolutions and scales homography back."""
    cad, mask = _make_textured_assembly(360, 480)
    real_full = cv2.resize(cad, (960, 720), interpolation=cv2.INTER_LINEAR)

    res = register_cad_to_real(cad, real_full, cad_mask=mask)
    assert res.status == RegistrationStatus.SUCCESS
    assert res.homography is not None
    # Scale factor from 480x360 -> 960x720 is 2.0x
    assert abs(res.homography[0, 0] - 2.0) < 0.15
    assert abs(res.homography[1, 1] - 2.0) < 0.15


def test_valid_and_invalid_homography_checks() -> None:
    """validate_homography accepts valid matrices and rejects singular/reflected/extreme ones."""
    cfg = RegistrationConfig()
    shape = (400, 500)

    assert validate_homography(np.eye(3), shape, shape, cfg).is_valid
    assert not validate_homography(None, shape, shape, cfg).is_valid

    non_finite = np.eye(3)
    non_finite[0, 2] = np.nan
    assert not validate_homography(non_finite, shape, shape, cfg).is_valid

    reflection = np.diag([-1.0, 1.0, 1.0])
    assert not validate_homography(reflection, shape, shape, cfg).is_valid

    singular = np.zeros((3, 3))
    singular[2, 2] = 1.0
    assert not validate_homography(singular, shape, shape, cfg).is_valid

    extreme_scale = np.diag([10.0, 10.0, 1.0])
    assert not validate_homography(extreme_scale, shape, shape, cfg).is_valid


def test_blank_image_fails_gracefully() -> None:
    """Blank real image must return FAILED status and homography=None."""
    cad, mask = _make_textured_assembly()
    blank = np.zeros_like(cad)

    res = register_cad_to_real(cad, blank, cad_mask=mask)
    assert res.status == RegistrationStatus.FAILED
    assert res.homography is None
    assert res.alignment_confidence == 0.0


def test_insufficient_feature_matches_fails_when_fallback_disabled() -> None:
    """Unrelated noise image with insufficient matches returns FAILED when fallback is off."""
    cad, mask = _make_textured_assembly()
    rng = np.random.default_rng(999)
    noise = rng.integers(0, 255, size=cad.shape, dtype=np.uint8)
    cfg = RegistrationConfig(enable_silhouette_fallback=False)

    res = register_cad_to_real(cad, noise, cad_mask=mask, config=cfg)
    assert res.status == RegistrationStatus.FAILED
    assert res.homography is None


def test_ecc_failure_preserves_valid_homography() -> None:
    """If cv2.findTransformECC raises cv2.error, valid MAGSAC homography is preserved."""
    cad, mask = _make_textured_assembly()
    M_true = np.float32([[1, 0, 15], [0, 1, 10]])
    real = cv2.warpAffine(cad, M_true, (cad.shape[1], cad.shape[0]))

    with patch("cv2.findTransformECC", side_effect=cv2.error("Simulated ECC divergence")):
        res = register_cad_to_real(cad, real, cad_mask=mask)

    assert res.status == RegistrationStatus.SUCCESS
    assert not res.ecc_converged
    assert res.ecc_correlation is None
    assert res.homography is not None
    assert abs(res.homography[0, 2] - 15.0) < 3.0


def test_invalid_input_paths_and_status_propagation(tmp_path: Path) -> None:
    """Missing or unreadable image paths raise ImagePreprocessError."""
    with pytest.raises(ImagePreprocessError):
        load_image(tmp_path / "does_not_exist.png")

    bad_file = tmp_path / "corrupt.png"
    bad_file.write_bytes(b"not an image")
    with pytest.raises(ImagePreprocessError):
        load_image(bad_file)


def test_grayscale_and_bgra_inputs_supported() -> None:
    """Preprocessor and registration accept grayscale and 4-channel BGRA inputs."""
    cad_bgr, mask = _make_textured_assembly()
    cad_bgra = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2BGRA)
    real_gray = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY)

    prep_bgra = preprocess_image(cad_bgra)
    prep_gray = preprocess_image(real_gray)
    assert prep_bgra.work_bgr.shape[2] == 3
    assert prep_gray.gray.ndim == 2

    res = register_cad_to_real(cad_bgra, real_gray, cad_mask=mask)
    assert res.status == RegistrationStatus.SUCCESS


def test_partial_corner_match_does_not_beat_full_assembly() -> None:
    """Silhouette fallback must prefer genuine ~1.0x full assembly over a shrunk 0.75x partial match."""
    h, w = 360, 480
    cad = np.full((h, w, 3), 240, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # Outer box + inner symmetric plate (resembling TestCase2 geometry)
    cv2.rectangle(cad, (80, 50), (400, 310), (120, 125, 130), -1)
    cv2.rectangle(cad, (80, 50), (400, 310), (40, 40, 40), 3)
    cv2.rectangle(cad, (160, 110), (320, 250), (140, 145, 150), -1)
    cv2.rectangle(cad, (160, 110), (320, 250), (30, 30, 30), 2)
    for bx, by in [(180, 130), (300, 130), (180, 230), (300, 230)]:
        cv2.circle(cad, (bx, by), 10, (60, 60, 60), -1)
    cv2.rectangle(mask, (80, 50), (400, 310), 1, -1)

    # Real image has different background & slight translation, forcing silhouette fallback
    real = np.full((h, w, 3), 195, dtype=np.uint8)
    cv2.rectangle(real, (92, 58), (412, 318), (115, 120, 125), -1)
    cv2.rectangle(real, (92, 58), (412, 318), (35, 35, 35), 3)
    cv2.rectangle(real, (172, 118), (332, 258), (135, 140, 145), -1)
    cv2.rectangle(real, (172, 118), (332, 258), (25, 25, 25), 2)
    for bx, by in [(192, 138), (312, 138), (192, 238), (312, 238)]:
        cv2.circle(real, (bx, by), 10, (55, 55, 55), -1)

    res = register_cad_to_real(cad, real, cad_mask=mask)
    assert res.homography is not None
    _, s, _ = np.linalg.svd(res.homography[:2, :2])
    assert 0.90 <= s[0] <= 1.10
    assert 0.90 <= s[1] <= 1.10
    assert res.status == RegistrationStatus.SUCCESS


def test_weak_ecc_correlation_prevents_fallback_success() -> None:
    """Weak ECC correlation (e.g. 0.27) on fallback must not be classified as SUCCESS."""
    cad, mask = _make_textured_assembly()
    # Force fallback by disabling SIFT matches via patched _match_and_filter and mocking weak ECC
    with patch("engine.registration._match_and_filter", return_value=[]):
        with patch(
            "engine.registration._silhouette_fallback_registration",
            return_value=(
                np.eye(3, dtype=np.float64),
                True,
                0.27,
                EdgeSupportMetrics(0.45, 0.45, 0.45, 1.0, 0.0),
            ),
        ):
            res = register_cad_to_real(cad, cad.copy(), cad_mask=mask)

    assert res.status != RegistrationStatus.SUCCESS
    assert res.status in (RegistrationStatus.LOW_CONFIDENCE, RegistrationStatus.FAILED)


def test_asymmetric_edge_support_and_boundary_clipping() -> None:
    """Bidirectional edge metrics detect asymmetric clutter and boundary clipping."""
    cad_edges = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(cad_edges, (40, 40), (160, 160), 255, 2)
    fg_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(fg_mask, (40, 40), (160, 160), 255, -1)

    # Real edges have the box PLUS heavy interior clutter -> asymmetric real->cad drops
    real_clutter = cad_edges.copy()
    for y in range(55, 150, 8):
        cv2.line(real_clutter, (50, y), (150, y), 255, 1)

    m_asym = compute_bidirectional_edge_support(cad_edges, real_clutter, np.eye(3), fg_mask=fg_mask)
    assert m_asym.cad_to_real_support > 0.90
    assert m_asym.real_to_cad_support < 0.60
    assert m_asym.symmetric_edge_overlap < m_asym.cad_to_real_support

    # Shifted homography clipping >30% of CAD foreground off the right edge
    H_clip = np.array([[1.0, 0.0, 90.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    in_bounds, clipping = compute_projection_completeness(H_clip, (200, 200), (200, 200), fg_mask=fg_mask)
    assert clipping > 0.30
    assert in_bounds < 0.70

    # Clipping must penalize alignment confidence
    m_clipped = EdgeSupportMetrics(0.80, 0.80, 0.80, in_bounds, clipping)
    m_full = EdgeSupportMetrics(0.80, 0.80, 0.80, 1.0, 0.0)
    conf_clipped = compute_alignment_confidence(0.0, m_clipped, 0.0, None, 0.70)
    conf_full = compute_alignment_confidence(0.0, m_full, 0.0, None, 0.70)
    assert conf_clipped < conf_full


def test_boundary_clipping_blocks_success_status() -> None:
    """Registrations with >15% boundary clipping must not return SUCCESS."""
    cad, mask = _make_textured_assembly(360, 480)
    # Shift real image so 40% of CAD assembly is clipped off-frame
    M = np.float32([[1, 0, 210], [0, 1, 0]])
    real = cv2.warpAffine(cad, M, (480, 360))
    cfg = RegistrationConfig(max_boundary_clipping_ratio=0.15)

    res = register_cad_to_real(cad, real, cad_mask=mask, config=cfg)
    assert res.status != RegistrationStatus.SUCCESS
