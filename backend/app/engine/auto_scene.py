"""Automatic room scene analysis: SegFormer ADE20K floor/furniture segmentation
and Depth Anything V2 + RANSAC perspective floor corner estimation.
"""

from __future__ import annotations

import base64
import logging
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

logger = logging.getLogger(__name__)

SEGFORMER_MODEL_ID = "nvidia/segformer-b2-finetuned-ade-512-512"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

# ADE20K semantic label matching keywords
_FLOOR_KEYWORDS = ("floor", "rug", "carpet")
_FURNITURE_KEYWORDS = (
    "sofa",
    "couch",
    "chair",
    "armchair",
    "seat",
    "stool",
    "table",
    "desk",
    "bed",
    "ottoman",
    "plant",
    "pot",
    "curtain",
    "cabinet",
    "bench",
    "chest of drawers",
    "bookcase",
    "wardrobe",
)


@dataclass
class _SceneModelBundle:
    device: torch.device
    seg_processor: SegformerImageProcessor
    seg_model: SegformerForSemanticSegmentation
    depth_processor: Any | None = None
    depth_model: Any | None = None
    floor_class_ids: tuple[int, ...] = ()
    furniture_class_ids: tuple[int, ...] = ()


_MODEL_LOCK = threading.Lock()
_CACHED_MODELS: _SceneModelBundle | None = None


def _resolve_ade20k_class_ids(
    id2label: dict[int | str, str],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Map ADE20K config id2label names to floor and foreground furniture class IDs."""
    floor_ids: list[int] = []
    furniture_ids: list[int] = []

    for raw_id, raw_label in id2label.items():
        cls_id = int(raw_id)
        label = str(raw_label).lower()
        if any(kw in label for kw in _FLOOR_KEYWORDS):
            floor_ids.append(cls_id)
        elif any(kw in label for kw in _FURNITURE_KEYWORDS):
            furniture_ids.append(cls_id)

    return tuple(sorted(floor_ids)), tuple(sorted(furniture_ids))


def load_scene_models(force_reload: bool = False) -> _SceneModelBundle:
    """Load and globally cache SegFormer ADE20K and Depth Anything V2 models."""
    global _CACHED_MODELS
    if _CACHED_MODELS is not None and not force_reload:
        return _CACHED_MODELS

    with _MODEL_LOCK:
        if _CACHED_MODELS is not None and not force_reload:
            return _CACHED_MODELS

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading SegFormer (%s) on %s...", SEGFORMER_MODEL_ID, device)

        seg_processor = SegformerImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
        seg_model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_MODEL_ID)
        seg_model.to(device)
        seg_model.eval()

        floor_ids, furniture_ids = _resolve_ade20k_class_ids(seg_model.config.id2label)

        depth_processor = None
        depth_model = None
        try:
            logger.info("Loading Depth Anything V2 (%s) on %s...", DEPTH_MODEL_ID, device)
            depth_processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
            depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID)
            depth_model.to(device)
            depth_model.eval()
        except Exception as exc:  # pragma: no cover - optional fallback path
            logger.warning(
                "Depth Anything V2 unavailable (%s); using floor contour + gradient RANSAC fallback.",
                exc,
            )

        _CACHED_MODELS = _SceneModelBundle(
            device=device,
            seg_processor=seg_processor,
            seg_model=seg_model,
            depth_processor=depth_processor,
            depth_model=depth_model,
            floor_class_ids=floor_ids,
            furniture_class_ids=furniture_ids,
        )
        return _CACHED_MODELS


def _guided_filter_gray(
    guide_gray: np.ndarray,
    src_mask: np.ndarray,
    radius: int = 6,
    eps: float = 1e-3,
) -> np.ndarray:
    """Apply fast edge-preserving Guided Filter (or cv2.ximgproc.guidedFilter if present)."""
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        guide_u8 = np.clip(guide_gray * 255.0, 0, 255).astype(np.uint8)
        filtered = cv2.ximgproc.guidedFilter(
            guide=guide_u8,
            src=src_mask.astype(np.float32),
            radius=radius,
            eps=eps * (255.0 ** 2),
        )
        return np.clip(filtered, 0.0, 1.0).astype(np.float32)

    k = max(3, radius * 2 + 1)
    guide_f = guide_gray.astype(np.float32)
    src_f = src_mask.astype(np.float32)

    mean_i = cv2.boxFilter(guide_f, cv2.CV_32F, (k, k))
    mean_p = cv2.boxFilter(src_f, cv2.CV_32F, (k, k))
    corr_ip = cv2.boxFilter(guide_f * src_f, cv2.CV_32F, (k, k))
    cov_ip = corr_ip - mean_i * mean_p

    mean_ii = cv2.boxFilter(guide_f * guide_f, cv2.CV_32F, (k, k))
    var_i = mean_ii - mean_i * mean_i

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, (k, k))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (k, k))
    return np.clip(mean_a * guide_f + mean_b, 0.0, 1.0).astype(np.float32)


def refine_mask_boundaries(
    raw_mask: np.ndarray,
    room_bgr: np.ndarray,
    *,
    close_kernel: int = 5,
    guide_radius: int = 6,
) -> np.ndarray:
    """Refine segmentation boundaries via morphological closing and edge-preserving guided filter."""
    binary = (raw_mask > 0).astype(np.uint8) * 255
    if not np.any(binary):
        return np.zeros(room_bgr.shape[:2], dtype=np.uint8)

    k = max(3, close_kernel | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    guide_gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    soft_mask = closed.astype(np.float32) / 255.0

    refined_soft = _guided_filter_gray(guide_gray, soft_mask, radius=guide_radius, eps=1e-3)
    refined_bin = np.where(refined_soft >= 0.48, 255, 0).astype(np.uint8)
    return np.ascontiguousarray(refined_bin)


def filter_floor_overlapping_furniture(
    floor_mask: np.ndarray,
    candidate_furniture_mask: np.ndarray,
) -> np.ndarray:
    """Keep only furniture components that rest on or overlap the floor footprint."""
    if not np.any(candidate_furniture_mask) or not np.any(floor_mask):
        return np.zeros_like(candidate_furniture_mask, dtype=np.uint8)

    h, w = floor_mask.shape[:2]
    dilate_px = max(21, (min(h, w) // 25) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
    floor_zone = cv2.dilate((floor_mask > 0).astype(np.uint8), kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (candidate_furniture_mask > 0).astype(np.uint8), connectivity=8
    )

    kept = np.zeros((h, w), dtype=np.uint8)
    min_area = max(36, int(h * w * 0.0002))
    for comp_id in range(1, num_labels):
        if stats[comp_id, cv2.CC_STAT_AREA] < min_area:
            continue
        comp_mask = labels == comp_id
        if np.any(floor_zone[comp_mask] > 0):
            kept[comp_mask] = 255

    return kept


def _fit_ransac_plane(
    xs: np.ndarray,
    ys: np.ndarray,
    depths: np.ndarray,
    iterations: int = 120,
) -> tuple[float, float, float] | None:
    """Fit depth(x, y) = a*x + b*y + c via deterministic RANSAC."""
    n = len(xs)
    if n < 20:
        return None

    rng = np.random.default_rng(42)
    pts_mat = np.column_stack((xs, ys, np.ones(n, dtype=np.float64)))
    depth_range = max(float(np.percentile(depths, 95) - np.percentile(depths, 5)), 1e-4)
    inlier_thresh = 0.06 * depth_range

    best_inliers: np.ndarray | None = None
    best_count = -1

    for _ in range(iterations):
        sample_idx = rng.choice(n, size=3, replace=False)
        a_sub = pts_mat[sample_idx]
        d_sub = depths[sample_idx]
        if abs(np.linalg.det(a_sub)) < 1e-6:
            continue
        coeffs = np.linalg.solve(a_sub, d_sub)
        residuals = np.abs(pts_mat @ coeffs - depths)
        inliers = residuals < inlier_thresh
        count = int(np.sum(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 10:
        coeffs, _, _, _ = np.linalg.lstsq(pts_mat, depths, rcond=None)
        return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])

    coeffs, _, _, _ = np.linalg.lstsq(pts_mat[best_inliers], depths[best_inliers], rcond=None)
    return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])


def _fit_robust_edge_line(
    ys: np.ndarray,
    xs: np.ndarray,
    is_left: bool,
) -> tuple[float, float]:
    """Fit x = slope * y + intercept along the outer envelope of floor scanlines."""
    if len(ys) < 4:
        x_const = float(np.median(xs))
        return 0.0, x_const

    # Bias slightly toward the outer envelope so occluded indentations don't pull walls inward
    residual_scale = max(float(np.std(xs)), 8.0)
    pts = np.column_stack((ys, xs)).astype(np.float32)
    vx, vy, y0, x0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    if abs(float(vx)) < 1e-5:
        slope = 0.0
    else:
        slope = float(vy / vx)
    intercept = float(x0) - slope * float(y0)

    # Re-fit on outer-envelope points (points not pulled inward by furniture)
    predicted = slope * ys + intercept
    diff = xs - predicted
    if is_left:
        outer_mask = diff <= residual_scale * 0.6
    else:
        outer_mask = diff >= -residual_scale * 0.6

    if int(np.sum(outer_mask)) >= 4:
        outer_pts = np.column_stack((ys[outer_mask], xs[outer_mask])).astype(np.float32)
        vx2, vy2, y02, x02 = cv2.fitLine(outer_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        if abs(float(vx2)) >= 1e-5:
            slope = float(vy2 / vx2)
            intercept = float(x02) - slope * float(y02)

    return slope, intercept


def estimate_perspective_corners(
    floor_mask: np.ndarray,
    furniture_mask: np.ndarray,
    depth_map: np.ndarray | None = None,
) -> list[list[float]]:
    """Estimate wall-to-wall 4-point floor corners [TL, TR, BR, BL] using
    floor contour geometry + depth-plane RANSAC vanishing/tilt estimation.
    """
    h, w = floor_mask.shape[:2]
    floor_bin = (floor_mask > 0).astype(np.uint8)

    if int(np.sum(floor_bin)) < 100:
        # Safe trapezoidal fallback if no floor was detected
        return [
            [round(w * 0.18, 1), round(h * 0.55, 1)],
            [round(w * 0.82, 1), round(h * 0.55, 1)],
            [round(w * 0.96, 1), round(h * 0.96, 1)],
            [round(w * 0.04, 1), round(h * 0.96, 1)],
        ]

    # Combine visible floor with lower furniture bases to recover occluded side footprints
    ys_vis, xs_vis = np.where(floor_bin > 0)
    y_top = float(np.percentile(ys_vis, 1.5))
    y_bottom_vis = float(np.percentile(ys_vis, 99.0))
    y_bottom = float(h - 1) if y_bottom_vis >= h * 0.92 else y_bottom_vis

    # Ensure sensible vertical floor span
    if y_bottom - y_top < max(30.0, h * 0.08):
        y_top = max(0.0, y_bottom - max(40.0, h * 0.25))

    # Build combined floor footprint restricted strictly below y_top for side wall envelope
    combined = floor_bin.copy()
    if np.any(furniture_mask > 0):
        furn_bin = (furniture_mask > 0).astype(np.uint8)
        furn_bin[: max(0, int(round(y_top))), :] = 0
        combined = np.maximum(combined, furn_bin)

    # Fit depth plane via RANSAC on visible floor pixels to capture horizon tilt
    roll_slope = 0.0
    if depth_map is not None and depth_map.shape[:2] == (h, w):
        step = max(1, len(xs_vis) // 3000)
        xs_sub = xs_vis[::step].astype(np.float64)
        ys_sub = ys_vis[::step].astype(np.float64)
        d_sub = depth_map[ys_vis[::step], xs_vis[::step]].astype(np.float64)
        plane = _fit_ransac_plane(xs_sub, ys_sub, d_sub)
        if plane is not None:
            a_coef, b_coef, _ = plane
            if abs(b_coef) > 1e-5:
                # Slope dy/dx along constant depth iso-line (horizon tilt)
                raw_roll = -a_coef / b_coef
                roll_slope = float(np.clip(raw_roll, -0.12, 0.12))

    # Extract outer left/right envelope per scanline inside [y_top, y_bottom]
    scan_ys: list[float] = []
    scan_lefts: list[float] = []
    scan_rights: list[float] = []

    y_start = max(0, int(round(y_top + (y_bottom - y_top) * 0.05)))
    y_end = min(h - 1, int(round(y_bottom - (y_bottom - y_top) * 0.03)))
    stride = max(1, (y_end - y_start) // 120)

    for y in range(y_start, max(y_start + 1, y_end + 1), stride):
        row_xs = np.where(combined[y] > 0)[0]
        if len(row_xs) >= max(20, int(w * 0.08)):
            scan_ys.append(float(y))
            scan_lefts.append(float(row_xs[0]))
            scan_rights.append(float(row_xs[-1]))

    if len(scan_ys) >= 4:
        ys_arr = np.asarray(scan_ys, dtype=np.float64)
        left_slope, left_intercept = _fit_robust_edge_line(
            ys_arr, np.asarray(scan_lefts, dtype=np.float64), is_left=True
        )
        right_slope, right_intercept = _fit_robust_edge_line(
            ys_arr, np.asarray(scan_rights, dtype=np.float64), is_left=False
        )
        tl_x = left_slope * y_top + left_intercept
        bl_x = left_slope * y_bottom + left_intercept
        tr_x = right_slope * y_top + right_intercept
        br_x = right_slope * y_bottom + right_intercept
    else:
        tl_x = float(np.percentile(xs_vis, 2))
        tr_x = float(np.percentile(xs_vis, 98))
        bl_x = tl_x
        br_x = tr_x

    # If the visible floor touches the left/right edges in foreground, clamp cleanly
    pad_margin_x = w * 0.12
    tl_x = float(np.clip(tl_x, -pad_margin_x, w + pad_margin_x))
    tr_x = float(np.clip(tr_x, -pad_margin_x, w + pad_margin_x))
    bl_x = float(np.clip(bl_x, -pad_margin_x, w + pad_margin_x))
    br_x = float(np.clip(br_x, -pad_margin_x, w + pad_margin_x))

    # Enforce proper left < right ordering
    min_top_w = max(40.0, w * 0.12)
    if tr_x - tl_x < min_top_w:
        mid_top = (tl_x + tr_x) * 0.5
        tl_x = mid_top - min_top_w * 0.5
        tr_x = mid_top + min_top_w * 0.5

    min_bot_w = max(60.0, w * 0.2)
    if br_x - bl_x < min_bot_w:
        mid_bot = (bl_x + br_x) * 0.5
        bl_x = mid_bot - min_bot_w * 0.5
        br_x = mid_bot + min_bot_w * 0.5

    # Apply subtle horizon tilt from RANSAC depth plane to top wall edge
    mid_top_x = (tl_x + tr_x) * 0.5
    tl_y = float(np.clip(y_top + roll_slope * (tl_x - mid_top_x), 0.0, y_bottom - 30.0))
    tr_y = float(np.clip(y_top + roll_slope * (tr_x - mid_top_x), 0.0, y_bottom - 30.0))

    return [
        [round(tl_x, 1), round(tl_y, 1)],
        [round(tr_x, 1), round(tr_y, 1)],
        [round(br_x, 1), round(y_bottom, 1)],
        [round(bl_x, 1), round(y_bottom, 1)],
    ]


def encode_mask_png_b64(mask_u8: np.ndarray) -> str:
    """Encode a single-channel uint8 mask as a base64 PNG string."""
    success, encoded = cv2.imencode(".png", mask_u8)
    if not success:
        raise RuntimeError("Failed to encode segmentation mask as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def analyze_room_masks_and_corners(
    room_bgr: np.ndarray,
    raw_floor_mask: np.ndarray,
    raw_furniture_mask: np.ndarray,
    depth_map: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run boundary refinement, floor-overlap filtering, and perspective corner estimation."""
    refined_floor = refine_mask_boundaries(raw_floor_mask, room_bgr)
    overlapping_furniture = filter_floor_overlapping_furniture(
        refined_floor, raw_furniture_mask
    )
    refined_furniture = refine_mask_boundaries(overlapping_furniture, room_bgr)

    auto_corners = estimate_perspective_corners(
        floor_mask=refined_floor,
        furniture_mask=refined_furniture,
        depth_map=depth_map,
    )

    return {
        "auto_corners": auto_corners,
        "floor_mask": refined_floor,
        "furniture_mask": refined_furniture,
        "floor_mask_b64": encode_mask_png_b64(refined_floor),
        "furniture_mask_b64": encode_mask_png_b64(refined_furniture),
    }


def analyze_room_scene(room_bgr: np.ndarray) -> dict[str, Any]:
    """Run SegFormer semantic segmentation and Depth Anything V2 auto-perspective on room_bgr."""
    if not isinstance(room_bgr, np.ndarray) or room_bgr.size == 0:
        raise ValueError("room_bgr must be a non-empty numpy array.")

    bundle = load_scene_models()
    room_h, room_w = room_bgr.shape[:2]
    rgb_pil = Image.fromarray(cv2.cvtColor(room_bgr, cv2.COLOR_BGR2RGB))

    # 1. SegFormer ADE20K semantic segmentation
    seg_inputs = bundle.seg_processor(images=rgb_pil, return_tensors="pt")
    seg_inputs = {k: v.to(bundle.device) for k, v in seg_inputs.items()}
    with torch.no_grad():
        seg_outputs = bundle.seg_model(**seg_inputs)
        logits = seg_outputs.logits  # (1, num_classes, h_out, w_out)
        upsampled = F.interpolate(
            logits,
            size=(room_h, room_w),
            mode="bilinear",
            align_corners=False,
        )
        pred_classes = upsampled.argmax(dim=1).squeeze(0).cpu().numpy()

    raw_floor = np.isin(pred_classes, bundle.floor_class_ids).astype(np.uint8) * 255
    raw_furniture = (
        np.isin(pred_classes, bundle.furniture_class_ids).astype(np.uint8) * 255
    )

    # 2. Depth Anything V2 monocular depth estimation (optional if available)
    depth_map: np.ndarray | None = None
    if bundle.depth_processor is not None and bundle.depth_model is not None:
        depth_inputs = bundle.depth_processor(images=rgb_pil, return_tensors="pt")
        depth_inputs = {k: v.to(bundle.device) for k, v in depth_inputs.items()}
        with torch.no_grad():
            depth_outputs = bundle.depth_model(**depth_inputs)
            predicted_depth = depth_outputs.predicted_depth
            depth_resized = F.interpolate(
                predicted_depth.unsqueeze(1),
                size=(room_h, room_w),
                mode="bicubic",
                align_corners=False,
            )
            depth_map = depth_resized.squeeze().cpu().numpy().astype(np.float32)

    result = analyze_room_masks_and_corners(
        room_bgr=room_bgr,
        raw_floor_mask=raw_floor,
        raw_furniture_mask=raw_furniture,
        depth_map=depth_map,
    )
    return {
        "auto_corners": result["auto_corners"],
        "floor_mask_b64": result["floor_mask_b64"],
        "furniture_mask_b64": result["furniture_mask_b64"],
        "width": room_w,
        "height": room_h,
    }
