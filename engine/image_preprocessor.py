"""Reusable image loading and preprocessing utilities for INTELLIVISION 3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from engine.config import RegistrationConfig


class ImagePreprocessError(Exception):
    """Raised when an input image cannot be loaded or preprocessed."""


@dataclass
class PreprocessedImage:
    """Container for original and derived working-resolution representations."""

    original: np.ndarray          # Original image (unchanged resolution/channels)
    work_bgr: np.ndarray          # Working-resolution 3-channel BGR uint8
    gray: np.ndarray              # Working-resolution grayscale uint8
    clahe: np.ndarray             # CLAHE-enhanced grayscale uint8
    denoised: np.ndarray          # Gaussian-denoised grayscale uint8
    sobel: np.ndarray             # Sobel gradient magnitude uint8 (0..255)
    edges: np.ndarray             # Canny binary edge map uint8 (0 or 255)
    normalized: np.ndarray        # Float32 normalized [0.0, 1.0] of denoised gray
    fg_mask: np.ndarray           # Working-resolution foreground mask uint8 (0 or 255)
    orig_shape: Tuple[int, int]   # (height, width) of original
    work_shape: Tuple[int, int]   # (height, width) of working resolution
    scale_x: float                # work_w / orig_w
    scale_y: float                # work_h / orig_h


def load_image(path: Path | str, preserve_alpha: bool = False) -> np.ndarray:
    """Load an image from disk supporting grayscale, BGR, and BGRA."""
    p = Path(path)
    if not p.exists():
        raise ImagePreprocessError(f"Image file not found: {p}")

    flag = cv2.IMREAD_UNCHANGED if preserve_alpha else cv2.IMREAD_ANYCOLOR
    img = cv2.imread(str(p), flag)
    if img is None:
        raise ImagePreprocessError(f"Failed to decode image: {p}")
    if img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
        raise ImagePreprocessError(f"Image is empty: {p}")
    return img


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert grayscale, BGR, or BGRA image to 3-channel BGR uint8 without mutating input."""
    if image is None or image.size == 0:
        raise ImagePreprocessError("Cannot convert empty image to BGR.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ImagePreprocessError(f"Unsupported image shape for BGR conversion: {image.shape}")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert grayscale, BGR, or BGRA image to 2D uint8 grayscale."""
    if image is None or image.size == 0:
        raise ImagePreprocessError("Cannot convert empty image to grayscale.")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ImagePreprocessError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization to a 2D uint8 image."""
    if gray.ndim != 2:
        raise ImagePreprocessError(f"apply_clahe requires 2D grayscale, got {gray.shape}")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def denoise_gaussian(image: np.ndarray, kernel_size: int = 5, sigma: float = 0.0) -> np.ndarray:
    """Apply Gaussian smoothing; ensures odd positive kernel size."""
    k = max(3, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
    return cv2.GaussianBlur(image, (k, k), sigmaX=sigma)


def compute_sobel_magnitude(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Compute Sobel gradient magnitude normalized to uint8 [0, 255]."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    max_val = float(mag.max())
    if max_val <= 1e-6:
        return np.zeros_like(gray, dtype=np.uint8)
    return np.clip((mag / max_val) * 255.0, 0, 255).astype(np.uint8)


def compute_canny_edges(
    gray: np.ndarray,
    low: Optional[int] = None,
    high: Optional[int] = None,
) -> np.ndarray:
    """Compute Canny edges using explicit thresholds or median-adaptive defaults."""
    if low is not None and high is not None:
        return cv2.Canny(gray, low, high)
    median = float(np.median(gray))
    auto_low = int(max(15, 0.66 * median))
    auto_high = int(min(250, max(auto_low + 25, 1.33 * median)))
    return cv2.Canny(gray, auto_low, auto_high)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Min-max normalize an image to float32 in [0.0, 1.0]."""
    arr = image.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


def extract_cad_foreground(
    cad_image: np.ndarray,
    mask: Optional[np.ndarray],
    dilation_px: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract CAD foreground region using segmentation mask if provided.

    Returns (masked_cad_bgr, binary_fg_mask_uint8).
    """
    bgr = to_bgr(cad_image)
    h, w = bgr.shape[:2]

    if mask is None:
        fg_mask = np.full((h, w), 255, dtype=np.uint8)
        return bgr.copy(), fg_mask

    single_mask = mask
    if mask.ndim == 3:
        non_zero = [c for c in range(mask.shape[2]) if np.any(mask[:, :, c] != 0)]
        single_mask = mask[:, :, non_zero[0]] if len(non_zero) == 1 else mask[:, :, 0]

    if single_mask.shape[:2] != (h, w):
        single_mask = cv2.resize(single_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    fg_mask = np.where(single_mask > 0, np.uint8(255), np.uint8(0))
    if np.count_nonzero(fg_mask) == 0:
        fg_mask = np.full((h, w), 255, dtype=np.uint8)
        return bgr.copy(), fg_mask

    if dilation_px > 0:
        k = dilation_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        fg_mask = cv2.dilate(fg_mask, kernel)

    masked = cv2.bitwise_and(bgr, bgr, mask=fg_mask)
    return masked, fg_mask


def preprocess_image(
    image: np.ndarray,
    config: Optional[RegistrationConfig] = None,
    mask: Optional[np.ndarray] = None,
) -> PreprocessedImage:
    """Build all standardized working-resolution representations for registration."""
    cfg = config or RegistrationConfig()
    bgr_orig = to_bgr(image)
    orig_h, orig_w = bgr_orig.shape[:2]

    max_dim = max(orig_h, orig_w)
    scale = min(1.0, float(cfg.max_working_dim) / float(max_dim)) if max_dim > 0 else 1.0
    work_w = max(1, int(round(orig_w * scale)))
    work_h = max(1, int(round(orig_h * scale)))

    work_bgr = (
        cv2.resize(bgr_orig, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr_orig.copy()
    )

    # Foreground mask at working resolution
    if mask is not None:
        _, fg_orig = extract_cad_foreground(bgr_orig, mask, dilation_px=cfg.cad_mask_dilation_px)
        fg_mask = (
            cv2.resize(fg_orig, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
            if scale < 1.0
            else fg_orig
        )
    else:
        fg_mask = np.full((work_h, work_w), 255, dtype=np.uint8)

    gray = to_grayscale(work_bgr)
    clahe = apply_clahe(gray, clip_limit=cfg.clahe_clip_limit, tile_grid_size=cfg.clahe_tile_grid)
    denoised = denoise_gaussian(clahe, kernel_size=cfg.gaussian_kernel_size)
    # Compute structural Sobel & Canny on pre-CLAHE smoothed grayscale to avoid
    # amplifying micro-texture noise on flat metallic/CAD surfaces.
    clean_gray = denoise_gaussian(gray, kernel_size=cfg.gaussian_kernel_size)
    sobel = compute_sobel_magnitude(clean_gray)
    edges = compute_canny_edges(clean_gray, low=45, high=120)
    normalized = normalize_image(denoised)

    return PreprocessedImage(
        original=image,
        work_bgr=work_bgr,
        gray=gray,
        clahe=clahe,
        denoised=denoised,
        sobel=sobel,
        edges=edges,
        normalized=normalized,
        fg_mask=fg_mask,
        orig_shape=(orig_h, orig_w),
        work_shape=(work_h, work_w),
        scale_x=float(work_w) / float(orig_w),
        scale_y=float(work_h) / float(orig_h),
    )
