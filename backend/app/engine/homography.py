"""4-point perspective warp, shadow/luminance transfer, and anti-aliased floor blending."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def _normalize_bgr(img: np.ndarray, name: str) -> np.ndarray:
    """Validate and normalize an input image to 3-channel uint8 BGR."""
    if not isinstance(img, np.ndarray) or img.size == 0:
        raise ValueError(f"{name} must be a non-empty numpy array.")

    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 3:
        bgr = img
    elif img.ndim == 3 and img.shape[2] == 4:
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        raise ValueError(f"Unsupported {name} shape: {img.shape}.")

    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    return bgr


def _parse_corners(corners: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Parse 4 [x, y] corner points (TL, TR, BR, BL) and validate non-degeneracy."""
    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        raise ValueError(
            "corners must contain exactly 4 finite [x, y] points "
            "[top-left, top-right, bottom-right, bottom-left]."
        )

    area = abs(cv2.contourArea(pts))
    if area < 10.0:
        raise ValueError("corners define a degenerate or near-zero-area polygon.")
    return pts


def _create_antialiased_mask(
    height: int,
    width: int,
    corners: np.ndarray,
    feather_kernel: int = 5,
) -> np.ndarray:
    """Build a feathered, anti-aliased float32 polygon mask in [0.0, 1.0]."""
    mask = np.zeros((height, width), dtype=np.uint8)
    poly = np.round(corners).astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [poly], 255, lineType=cv2.LINE_AA)

    k = max(1, int(feather_kernel))
    if k % 2 == 0:
        k += 1
    if k > 1:
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    return (mask.astype(np.float32) / 255.0)[..., np.newaxis]


def _transfer_floor_luminance(
    room_bgr: np.ndarray,
    warped_bgr: np.ndarray,
    mask_alpha: np.ndarray,
    shadow_strength: float = 0.6,
) -> np.ndarray:
    """Transfer subtle illumination/shadow variations from the original floor to warped tiles."""
    if shadow_strength <= 0.0:
        return warped_bgr

    floor_region = mask_alpha[:, :, 0] > 0.5
    if not np.any(floor_region):
        return warped_bgr

    room_lab = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    warped_lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    room_l = room_lab[:, :, 0]

    # Smooth the original floor luminance so broad lighting/shadows transfer
    # without leaking high-frequency old floor textures (grain, old grout).
    min_dim = min(room_bgr.shape[:2])
    blur_k = max(15, (min_dim // 40) | 1)
    illum_l = cv2.GaussianBlur(room_l, (blur_k, blur_k), 0)

    baseline_l = float(np.percentile(illum_l[floor_region], 75))
    baseline_l = max(baseline_l, 1.0)

    rel_illum = np.clip(illum_l / baseline_l, 0.55, 1.15)
    factor = 1.0 + float(shadow_strength) * (rel_illum - 1.0)

    warped_lab[:, :, 0] = np.clip(warped_lab[:, :, 0] * factor, 0.0, 255.0)
    adjusted_bgr = cv2.cvtColor(warped_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return adjusted_bgr


def apply_floor_perspective(
    room_img: np.ndarray,
    tiled_canvas: np.ndarray,
    corners: Sequence[Sequence[float]] | np.ndarray,
    *,
    shadow_strength: float = 0.6,
    feather_kernel: int = 5,
) -> np.ndarray:
    """Warp a flat tiled canvas onto 4 room floor corners and blend realistically.

    Args:
        room_img: Target room photograph as OpenCV BGR ndarray.
        tiled_canvas: Flat seamless tiled surface as OpenCV BGR ndarray.
        corners: 4 [x, y] points ordered [top-left, top-right, bottom-right, bottom-left].
        shadow_strength: Strength in [0, 1] for preserving original floor shadows.
        feather_kernel: Odd kernel size for anti-aliased edge feathering.

    Returns:
        Composited OpenCV BGR uint8 image with the same dimensions as room_img.
    """
    room_bgr = _normalize_bgr(room_img, "room_img")
    tile_bgr = _normalize_bgr(tiled_canvas, "tiled_canvas")
    dst_pts = _parse_corners(corners)

    room_h, room_w = room_bgr.shape[:2]
    tc_h, tc_w = tile_bgr.shape[:2]

    src_pts = np.array(
        [
            [0.0, 0.0],
            [float(tc_w - 1), 0.0],
            [float(tc_w - 1), float(tc_h - 1)],
            [0.0, float(tc_h - 1)],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        tile_bgr,
        matrix,
        (room_w, room_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    mask_alpha = _create_antialiased_mask(
        height=room_h,
        width=room_w,
        corners=dst_pts,
        feather_kernel=feather_kernel,
    )

    relit_warped = _transfer_floor_luminance(
        room_bgr=room_bgr,
        warped_bgr=warped,
        mask_alpha=mask_alpha,
        shadow_strength=shadow_strength,
    )

    blended = (
        relit_warped.astype(np.float32) * mask_alpha
        + room_bgr.astype(np.float32) * (1.0 - mask_alpha)
    )
    return np.ascontiguousarray(np.clip(np.round(blended), 0, 255).astype(np.uint8))
