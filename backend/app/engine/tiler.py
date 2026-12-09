"""Seamless tile layout, rotation, scaling, and crisp grout rendering engine."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

LayoutType = Literal["straight", "brick", "diagonal"]
RotationAngle = Literal[0, 90, 180, 270]

_ROTATION_FLAGS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def parse_hex_color_bgr(hex_color: str) -> tuple[int, int, int]:
    """Parse a hex color string (#RRGGBB or #RGB) into an OpenCV (B, G, R) tuple."""
    if not isinstance(hex_color, str):
        raise ValueError("grout_color must be a hex string.")

    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color '{hex_color}'. Expected #RRGGBB or #RGB.")

    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color '{hex_color}'.") from exc

    return (b, g, r)


def _normalize_tile_image(tile_img: np.ndarray) -> np.ndarray:
    """Ensure tile_img is a non-empty 3-channel uint8 BGR ndarray."""
    if not isinstance(tile_img, np.ndarray) or tile_img.size == 0:
        raise ValueError("tile_img must be a non-empty numpy array.")

    if tile_img.ndim == 2:
        bgr = cv2.cvtColor(tile_img, cv2.COLOR_GRAY2BGR)
    elif tile_img.ndim == 3 and tile_img.shape[2] == 3:
        bgr = tile_img
    elif tile_img.ndim == 3 and tile_img.shape[2] == 4:
        bgr = cv2.cvtColor(tile_img, cv2.COLOR_BGRA2BGR)
    else:
        raise ValueError(f"Unsupported tile_img shape: {tile_img.shape}.")

    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    return bgr


def _rotate_tile(tile_img: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate tile by 0, 90, 180, or 270 degrees clockwise without resampling."""
    if rotation not in (0, 90, 180, 270):
        raise ValueError(f"Unsupported rotation {rotation}. Allowed: 0, 90, 180, 270.")
    if rotation == 0:
        return tile_img
    return cv2.rotate(tile_img, _ROTATION_FLAGS[rotation])


def _scale_tile(tile_img: np.ndarray, tile_scale: float) -> np.ndarray:
    """Scale tile preserving aspect ratio and SKU texture fidelity."""
    if tile_scale <= 0:
        raise ValueError("tile_scale must be greater than 0.")
    if math.isclose(tile_scale, 1.0, rel_tol=1e-6):
        return tile_img

    h, w = tile_img.shape[:2]
    new_w = max(1, int(round(w * tile_scale)))
    new_h = max(1, int(round(h * tile_scale)))
    interp = cv2.INTER_AREA if tile_scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(tile_img, (new_w, new_h), interpolation=interp)


def _tile_periodic_pattern(
    tile_bgr: np.ndarray,
    target_width: int,
    target_height: int,
    grout_bgr: tuple[int, int, int],
    grout_thickness: int,
    brick_offset: bool,
) -> np.ndarray:
    """Build a seamless tiled surface of size (target_height, target_width, 3)."""
    tile_h, tile_w = tile_bgr.shape[:2]
    cell_w = tile_w + grout_thickness
    cell_h = tile_h + grout_thickness

    row_cell = np.empty((cell_h, cell_w, 3), dtype=np.uint8)
    row_cell[:, :] = grout_bgr
    row_cell[:tile_h, :tile_w] = tile_bgr

    if brick_offset:
        shifted_row = np.roll(row_cell, shift=cell_w // 2, axis=1)
        unit = np.vstack((row_cell, shifted_row))
    else:
        unit = row_cell

    unit_h, unit_w = unit.shape[:2]
    reps_y = math.ceil(target_height / unit_h)
    reps_x = math.ceil(target_width / unit_w)

    tiled = np.tile(unit, (reps_y, reps_x, 1))
    return np.ascontiguousarray(tiled[:target_height, :target_width])


def generate_tiled_surface(
    tile_img: np.ndarray,
    canvas_size: tuple[int, int],
    layout: str = "straight",
    rotation: int = 0,
    grout_color: str = "#CCCCCC",
    grout_thickness: int = 4,
    tile_scale: float = 1.0,
) -> np.ndarray:
    """Generate a seamless high-resolution tiled BGR canvas.

    Args:
        tile_img: Source tile image as OpenCV BGR ndarray.
        canvas_size: Output (width, height) in pixels.
        layout: 'straight' (or 'grid'), 'brick' (50% horizontal offset), or
            'diagonal' (45-degree rotated grid).
        rotation: Tile rotation in degrees (0, 90, 180, 270).
        grout_color: Hex color string for grout lines (e.g., '#CCCCCC').
        grout_thickness: Grout border width in pixels (>= 0).
        tile_scale: Positive scale multiplier applied to the tile dimensions.

    Returns:
        Seamless tiled BGR numpy array of shape (height, width, 3).
    """
    if (
        not isinstance(canvas_size, (tuple, list))
        or len(canvas_size) != 2
        or canvas_size[0] <= 0
        or canvas_size[1] <= 0
    ):
        raise ValueError("canvas_size must be a (width, height) tuple of positive ints.")

    target_w, target_h = int(canvas_size[0]), int(canvas_size[1])

    if grout_thickness < 0:
        raise ValueError("grout_thickness must be >= 0.")

    normalized_layout = layout.strip().lower()
    if normalized_layout == "grid":
        normalized_layout = "straight"
    if normalized_layout not in ("straight", "brick", "diagonal"):
        raise ValueError(
            f"Unsupported layout '{layout}'. Allowed: straight, brick, diagonal."
        )

    grout_bgr = parse_hex_color_bgr(grout_color)
    tile_bgr = _normalize_tile_image(tile_img)
    tile_bgr = _rotate_tile(tile_bgr, rotation)
    tile_bgr = _scale_tile(tile_bgr, float(tile_scale))

    if normalized_layout in ("straight", "brick"):
        return _tile_periodic_pattern(
            tile_bgr=tile_bgr,
            target_width=target_w,
            target_height=target_h,
            grout_bgr=grout_bgr,
            grout_thickness=grout_thickness,
            brick_offset=(normalized_layout == "brick"),
        )

    # Diagonal: generate an oversized straight grid so a 45-degree rotation
    # completely covers (target_w, target_h) without border gaps.
    tile_h, tile_w = tile_bgr.shape[:2]
    margin = 2 * (max(tile_w, tile_h) + grout_thickness)
    diag_side = int(math.ceil((target_w + target_h) / math.sqrt(2.0))) + margin

    oversized = _tile_periodic_pattern(
        tile_bgr=tile_bgr,
        target_width=diag_side,
        target_height=diag_side,
        grout_bgr=grout_bgr,
        grout_thickness=grout_thickness,
        brick_offset=False,
    )

    center = (diag_side / 2.0, diag_side / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, 45.0, 1.0)
    rot_matrix[0, 2] += (target_w - diag_side) / 2.0
    rot_matrix[1, 2] += (target_h - diag_side) / 2.0

    rotated = cv2.warpAffine(
        oversized,
        rot_matrix,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return np.ascontiguousarray(rotated)
