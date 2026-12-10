"""4-point perspective warp, foreground cutouts, contact shadows, finishes, and GrabCut."""

from __future__ import annotations

import io
from typing import Literal, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

FinishType = Literal["matte", "satin", "glossy"]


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


def decode_foreground_mask(
    mask_bytes: bytes,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """Decode a PNG/image foreground mask into a float32 array in [0.0, 1.0].

    Supports both:
    - Opaque black-and-white mask PNGs (white = furniture foreground)
    - Transparent RGBA brush-stroke PNGs (non-transparent pixels = furniture)
    """
    if not mask_bytes:
        raise ValueError("foreground_mask payload is empty.")

    try:
        with Image.open(io.BytesIO(mask_bytes)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)

            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                alpha_arr = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
                # Transparent-canvas stroke masks have alpha < 250 outside strokes;
                # opaque B&W masks saved as RGBA have alpha ~255 everywhere.
                if int(alpha_arr.min()) < 250:
                    raw_mask = alpha_arr.astype(np.float32) / 255.0
                else:
                    gray_arr = np.asarray(rgba.convert("L"), dtype=np.uint8)
                    raw_mask = gray_arr.astype(np.float32) / 255.0
            else:
                gray_arr = np.asarray(img.convert("L"), dtype=np.uint8)
                raw_mask = gray_arr.astype(np.float32) / 255.0
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Invalid or corrupted foreground_mask image.") from exc

    if raw_mask.shape != (target_height, target_width):
        raw_mask = cv2.resize(
            raw_mask,
            (target_width, target_height),
            interpolation=cv2.INTER_LINEAR,
        )

    return np.clip(raw_mask, 0.0, 1.0).astype(np.float32)


def _normalize_foreground_mask(
    foreground_mask: np.ndarray,
    height: int,
    width: int,
    feather_sigma: float = 1.5,
) -> np.ndarray:
    """Normalize a 2D/3D foreground mask to shape (H, W, 1) with 1.5px edge feathering."""
    if not isinstance(foreground_mask, np.ndarray) or foreground_mask.size == 0:
        raise ValueError("foreground_mask must be a non-empty numpy array.")

    if foreground_mask.ndim == 3:
        if foreground_mask.shape[2] == 4:
            alpha = foreground_mask[:, :, 3]
            if float(alpha.min()) < 250.0:
                mask = alpha.astype(np.float32)
            else:
                mask = cv2.cvtColor(foreground_mask[:, :, :3], cv2.COLOR_BGR2GRAY).astype(
                    np.float32
                )
        elif foreground_mask.shape[2] == 3:
            mask = cv2.cvtColor(foreground_mask, cv2.COLOR_BGR2GRAY).astype(np.float32)
        elif foreground_mask.shape[2] == 1:
            mask = foreground_mask[:, :, 0].astype(np.float32)
        else:
            raise ValueError(f"Unsupported foreground_mask shape: {foreground_mask.shape}.")
    elif foreground_mask.ndim == 2:
        mask = foreground_mask.astype(np.float32)
    else:
        raise ValueError(f"Unsupported foreground_mask shape: {foreground_mask.shape}.")

    if mask.max() > 1.0:
        mask = mask / 255.0
    mask = np.clip(mask, 0.0, 1.0)

    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)

    if feather_sigma > 0.0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
        mask = np.clip(mask, 0.0, 1.0)

    return mask[..., np.newaxis]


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


def _apply_finish_and_luminance(
    room_bgr: np.ndarray,
    warped_bgr: np.ndarray,
    mask_alpha: np.ndarray,
    shadow_intensity: float = 0.6,
    finish: FinishType = "matte",
) -> np.ndarray:
    """Preserve room floor shadows in LAB space and apply tile surface finish."""
    normalized_finish = finish.strip().lower()
    if normalized_finish not in ("matte", "satin", "glossy"):
        raise ValueError(f"Unsupported finish '{finish}'. Allowed: matte, satin, glossy.")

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
    if shadow_intensity > 0.0:
        factor = 1.0 + float(shadow_intensity) * (rel_illum - 1.0)
        warped_lab[:, :, 0] = warped_lab[:, :, 0] * factor

    # Apply surface finish specular reflection & micro-contrast
    if normalized_finish != "matte":
        tile_l = warped_lab[:, :, 0]
        if normalized_finish == "satin":
            spec_gain = 14.0
            contrast_gain = 1.04
        else:  # glossy
            spec_gain = 30.0
            contrast_gain = 1.09

        # Highlight sheen driven by bright illumination zones in the room
        highlight_map = np.clip((rel_illum - 0.82) / 0.33, 0.0, 1.0)
        specular_lift = spec_gain * (highlight_map ** 1.4)
        mean_l = float(np.mean(tile_l[floor_region]))
        tile_l = mean_l + (tile_l - mean_l) * contrast_gain + specular_lift
        warped_lab[:, :, 0] = tile_l

    warped_lab[:, :, 0] = np.clip(warped_lab[:, :, 0], 0.0, 255.0)
    return cv2.cvtColor(warped_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _apply_contact_shadows(
    floor_bgr: np.ndarray,
    fg_alpha: np.ndarray,
    shadow_intensity: float,
) -> np.ndarray:
    """Darken tiled floor pixels directly beneath foreground furniture edges."""
    if shadow_intensity <= 0.0:
        return floor_bgr

    fg_binary = (fg_alpha[:, :, 0] > 0.35).astype(np.float32)
    if not np.any(fg_binary):
        return floor_bgr

    min_dim = min(floor_bgr.shape[:2])
    shift_px = max(3, min(8, min_dim // 160))
    dilate_k = max(5, (min_dim // 120) | 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    dilated = cv2.dilate(fg_binary, kernel)

    shift_matrix = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(shift_px)]])
    shifted_down = cv2.warpAffine(
        fg_binary,
        shift_matrix,
        (floor_bgr.shape[1], floor_bgr.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    contact_seed = np.clip(0.65 * shifted_down + 0.35 * dilated, 0.0, 1.0)
    blur_sigma = max(4.0, min_dim / 140.0)
    contact_ao = cv2.GaussianBlur(contact_seed, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    # Keep shadow strictly outside the solid furniture body and smoothly fade outward
    contact_halo = np.clip(contact_ao * (1.0 - fg_binary * 0.85), 0.0, 1.0)
    darken_strength = 0.42 * float(np.clip(shadow_intensity, 0.0, 1.0))
    shade_factor = (1.0 - darken_strength * contact_halo)[..., np.newaxis]

    shaded = floor_bgr.astype(np.float32) * shade_factor
    return np.clip(np.round(shaded), 0, 255).astype(np.uint8)


def auto_segment_furniture_grabcut(
    room_img: np.ndarray,
    bbox: Sequence[float],
    iterations: int = 5,
) -> np.ndarray:
    """Run cv2.grabCut inside [x1, y1, x2, y2] to return a clean B&W mask (0/255)."""
    room_bgr = _normalize_bgr(room_img, "room_img")
    room_h, room_w = room_bgr.shape[:2]

    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly 4 coordinates: [x1, y1, x2, y2].")

    x1, y1, x2, y2 = (float(v) for v in bbox)
    x_min = int(np.floor(min(x1, x2)))
    y_min = int(np.floor(min(y1, y2)))
    x_max = int(np.ceil(max(x1, x2)))
    y_max = int(np.ceil(max(y1, y2)))

    # Clamp and keep at least 1px outside margin so GrabCut always has background samples
    rect_x1 = max(1, min(x_min, room_w - 2))
    rect_y1 = max(1, min(y_min, room_h - 2))
    rect_x2 = min(room_w - 1, max(x_max, rect_x1 + 1))
    rect_y2 = min(room_h - 1, max(y_max, rect_y1 + 1))

    rect_w = rect_x2 - rect_x1
    rect_h = rect_y2 - rect_y1
    if rect_w < 10 or rect_h < 10:
        raise ValueError(
            "Bounding box must be at least 10x10 pixels inside the room image."
        )

    gc_mask = np.zeros((room_h, room_w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(
        room_bgr,
        gc_mask,
        (rect_x1, rect_y1, rect_w, rect_h),
        bgd_model,
        fgd_model,
        max(1, int(iterations)),
        cv2.GC_INIT_WITH_RECT,
    )

    binary_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    # Light morphological clean-up to remove tiny 1px noise while keeping chair/sofa legs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    return np.ascontiguousarray(binary_mask)


def apply_floor_perspective(
    room_img: np.ndarray,
    tiled_canvas: np.ndarray,
    corners: Sequence[Sequence[float]] | np.ndarray,
    *,
    foreground_mask: np.ndarray | None = None,
    shadow_intensity: float = 0.6,
    finish: FinishType = "matte",
    feather_kernel: int = 5,
    fg_feather_sigma: float = 1.5,
) -> np.ndarray:
    """Warp a flat tiled canvas onto 4 wall-to-wall floor corners and composite cleanly.

    Args:
        room_img: Target room photograph as OpenCV BGR ndarray.
        tiled_canvas: Flat seamless tiled surface as OpenCV BGR ndarray.
        corners: 4 [x, y] points ordered [top-left, top-right, bottom-right, bottom-left].
        foreground_mask: Optional mask marking furniture sitting ON TOP of the floor.
        shadow_intensity: Strength in [0, 1] for floor shadows & contact occlusion.
        finish: Tile surface finish ('matte', 'satin', or 'glossy').
        feather_kernel: Odd kernel size for anti-aliased floor boundary feathering.
        fg_feather_sigma: Edge feather sigma (default 1.5px) for foreground cutout.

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

    floor_alpha = _create_antialiased_mask(
        height=room_h,
        width=room_w,
        corners=dst_pts,
        feather_kernel=feather_kernel,
    )

    relit_warped = _apply_finish_and_luminance(
        room_bgr=room_bgr,
        warped_bgr=warped,
        mask_alpha=floor_alpha,
        shadow_intensity=shadow_intensity,
        finish=finish,
    )

    # Composite wall-to-wall tiled floor onto room background
    composited = (
        relit_warped.astype(np.float32) * floor_alpha
        + room_bgr.astype(np.float32) * (1.0 - floor_alpha)
    )
    composited_uint8 = np.clip(np.round(composited), 0, 255).astype(np.uint8)

    # Composite foreground furniture cutout + ambient contact shadow if provided
    if foreground_mask is not None:
        fg_alpha = _normalize_foreground_mask(
            foreground_mask,
            height=room_h,
            width=room_w,
            feather_sigma=fg_feather_sigma,
        )
        shaded_floor = _apply_contact_shadows(
            floor_bgr=composited_uint8,
            fg_alpha=fg_alpha,
            shadow_intensity=shadow_intensity,
        )
        final_float = (
            room_bgr.astype(np.float32) * fg_alpha
            + shaded_floor.astype(np.float32) * (1.0 - fg_alpha)
        )
        return np.ascontiguousarray(np.clip(np.round(final_float), 0, 255).astype(np.uint8))

    return np.ascontiguousarray(composited_uint8)
