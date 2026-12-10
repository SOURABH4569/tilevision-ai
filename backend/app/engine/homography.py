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
    shadow_intensity: float = 0.65,
    finish: FinishType = "matte",
) -> np.ndarray:
    """Transfer multi-scale room lighting, real floor shadows, and surface reflections."""
    normalized_finish = finish.strip().lower()
    if normalized_finish not in ("matte", "satin", "glossy"):
        raise ValueError(f"Unsupported finish '{finish}'. Allowed: matte, satin, glossy.")

    floor_region = mask_alpha[:, :, 0] > 0.35
    if not np.any(floor_region):
        return warped_bgr

    room_lab = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    warped_lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    room_l = room_lab[:, :, 0]
    min_dim = min(room_bgr.shape[:2])

    # Multi-scale illumination map:
    # 1) Broad lighting (window glow vs corner falloff)
    broad_k = max(25, (min_dim // 18) | 1)
    broad_illum = cv2.GaussianBlur(room_l, (broad_k, broad_k), 0)

    # 2) Medium-scale furniture/sofa cast shadows (smooths out old tile grout lines while keeping shadows)
    med_k = max(11, (min_dim // 55) | 1)
    med_illum = cv2.medianBlur(room_l.astype(np.uint8), med_k).astype(np.float32)
    med_illum = cv2.GaussianBlur(med_illum, (med_k, med_k), 0)

    combined_illum = 0.45 * broad_illum + 0.55 * med_illum
    baseline_l = float(np.percentile(combined_illum[floor_region], 72))
    baseline_l = max(baseline_l, 1.0)

    # Allow deep, realistic shadows (down to 0.25x brightness) and natural sunlit highlights (up to 1.28x)
    rel_illum = np.clip(combined_illum / baseline_l, 0.25, 1.28)
    strength = float(np.clip(shadow_intensity, 0.0, 1.0)) * 1.25

    if strength > 0.0:
        factor = np.clip(1.0 + strength * (rel_illum - 1.0), 0.22, 1.35)
        warped_lab[:, :, 0] = warped_lab[:, :, 0] * factor

        # Real shadows have slightly richer color depth rather than looking washed-out grey
        shadow_boost = 1.0 + 0.14 * np.clip(1.0 - rel_illum, 0.0, 0.75) * strength
        warped_lab[:, :, 1] = 128.0 + (warped_lab[:, :, 1] - 128.0) * shadow_boost
        warped_lab[:, :, 2] = 128.0 + (warped_lab[:, :, 2] - 128.0) * shadow_boost

    # Surface finish specular reflections (window/light bounce on satin & glossy tiles)
    if normalized_finish != "matte":
        tile_l = warped_lab[:, :, 0]
        if normalized_finish == "satin":
            spec_gain = 18.0
            contrast_gain = 1.05
        else:  # glossy
            spec_gain = 38.0
            contrast_gain = 1.12

        highlight_map = np.clip((rel_illum - 0.85) / 0.40, 0.0, 1.0)
        specular_lift = spec_gain * (highlight_map ** 1.5)
        mean_l = float(np.mean(tile_l[floor_region]))
        tile_l = mean_l + (tile_l - mean_l) * contrast_gain + specular_lift
        warped_lab[:, :, 0] = tile_l

    warped_lab[:, :, 0] = np.clip(warped_lab[:, :, 0], 0.0, 255.0)
    warped_lab[:, :, 1] = np.clip(warped_lab[:, :, 1], 0.0, 255.0)
    warped_lab[:, :, 2] = np.clip(warped_lab[:, :, 2], 0.0, 255.0)
    return cv2.cvtColor(warped_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _apply_contact_shadows(
    floor_bgr: np.ndarray,
    fg_alpha: np.ndarray,
    shadow_intensity: float,
) -> np.ndarray:
    """Render realistic two-stage under-furniture shadows:
    1) Tight dark ambient occlusion where sofa/table legs meet the floor
    2) Broad soft cast shadow underneath and around furniture bases
    """
    if shadow_intensity <= 0.0:
        return floor_bgr

    fg_soft = np.clip(fg_alpha[:, :, 0], 0.0, 1.0).astype(np.float32)
    if not np.any(fg_soft > 0.2):
        return floor_bgr

    h, w = floor_bgr.shape[:2]
    min_dim = min(h, w)
    strength = float(np.clip(shadow_intensity, 0.0, 1.0))

    # Stage 1: Tight contact occlusion right beneath furniture edges (4-10 px)
    tight_shift = max(4, min(10, min_dim // 110))
    tight_k = max(7, (min_dim // 95) | 1)
    tight_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tight_k, tight_k))
    tight_dil = cv2.dilate(fg_soft, tight_kernel)
    tight_mat = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(tight_shift)]])
    tight_shifted = cv2.warpAffine(fg_soft, tight_mat, (w, h), borderValue=0.0)
    tight_ao = cv2.GaussianBlur(
        np.clip(0.7 * tight_shifted + 0.3 * tight_dil, 0.0, 1.0),
        (0, 0),
        sigmaX=max(3.5, min_dim / 160.0),
        sigmaY=max(3.5, min_dim / 160.0),
    )

    # Stage 2: Broad soft ambient shadow under sofas, beds & tables (16-32 px)
    broad_shift = max(14, min(32, min_dim // 32))
    broad_k = max(19, (min_dim // 35) | 1)
    broad_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (broad_k, broad_k))
    broad_dil = cv2.dilate(fg_soft, broad_kernel)
    broad_mat = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(broad_shift)]])
    broad_shifted = cv2.warpAffine(fg_soft, broad_mat, (w, h), borderValue=0.0)
    broad_ao = cv2.GaussianBlur(
        np.clip(0.65 * broad_shifted + 0.35 * broad_dil, 0.0, 1.0),
        (0, 0),
        sigmaX=max(12.0, min_dim / 45.0),
        sigmaY=max(10.0, min_dim / 55.0),
    )

    outside_fg = np.clip(1.0 - fg_soft * 0.92, 0.0, 1.0)
    tight_halo = tight_ao * outside_fg
    broad_halo = broad_ao * outside_fg

    darken = np.clip(strength * (0.58 * tight_halo + 0.36 * broad_halo), 0.0, 0.78)
    shade_factor = (1.0 - darken)[..., np.newaxis]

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
    floor_mask: np.ndarray | None = None,
    foreground_mask: np.ndarray | None = None,
    shadow_intensity: float = 0.6,
    finish: FinishType = "matte",
    feather_kernel: int = 5,
    fg_feather_sigma: float = 1.5,
) -> np.ndarray:
    """Warp a flat tiled canvas onto 4 floor corners, clip to floor_mask, and composite."""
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

    # Intersect perspective quad with AI-detected floor_mask so walls/doors stay untouched
    if floor_mask is not None:
        ai_floor_alpha = _normalize_foreground_mask(
            floor_mask,
            height=room_h,
            width=room_w,
            feather_sigma=1.5,
        )
        floor_alpha = np.minimum(floor_alpha, ai_floor_alpha)

    relit_warped = _apply_finish_and_luminance(
        room_bgr=room_bgr,
        warped_bgr=warped,
        mask_alpha=floor_alpha,
        shadow_intensity=shadow_intensity,
        finish=finish,
    )

    composited = (
        relit_warped.astype(np.float32) * floor_alpha
        + room_bgr.astype(np.float32) * (1.0 - floor_alpha)
    )
    composited_uint8 = np.clip(np.round(composited), 0, 255).astype(np.uint8)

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