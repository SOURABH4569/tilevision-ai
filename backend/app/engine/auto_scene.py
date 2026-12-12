"""Automatic room scene analysis: ONNX SegFormer ADE20K floor/furniture segmentation
and ONNX Depth Anything V2 + RANSAC perspective floor corner estimation.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
SEGFORMER_ONNX_PATH = MODELS_DIR / "segformer_b2_fp16.onnx"
DEPTH_ONNX_PATH = MODELS_DIR / "depth_anything_v2_fp16.onnx"
LABELS_JSON_PATH = MODELS_DIR / "ade20k_labels.json"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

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
    seg_session: ort.InferenceSession
    depth_session: ort.InferenceSession | None = None
    floor_class_ids: tuple[int, ...] = ()
    furniture_class_ids: tuple[int, ...] = ()


_MODEL_LOCK = threading.Lock()
_CACHED_MODELS: _SceneModelBundle | None = None


def _resolve_ade20k_class_ids(
    id2label: dict[int | str, str],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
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


def _create_ort_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

def load_scene_models(force_reload: bool = False) -> _SceneModelBundle:
    """Load and globally cache ONNX SegFormer ADE20K and Depth Anything V2 sessions."""
    global _CACHED_MODELS
    if _CACHED_MODELS is not None and not force_reload:
        return _CACHED_MODELS

    with _MODEL_LOCK:
        if _CACHED_MODELS is not None and not force_reload:
            return _CACHED_MODELS

        if not SEGFORMER_ONNX_PATH.exists() or not LABELS_JSON_PATH.exists():
            raise FileNotFoundError(
                f"Missing ONNX model files in {MODELS_DIR}. Run export_onnx.py first."
            )

        logger.info("Loading ONNX SegFormer (%s)...", SEGFORMER_ONNX_PATH.name)
        seg_session = _create_ort_session(SEGFORMER_ONNX_PATH)
        id2label = json.loads(LABELS_JSON_PATH.read_text(encoding="utf-8"))
        floor_ids, furniture_ids = _resolve_ade20k_class_ids(id2label)

        depth_session = None
        if DEPTH_ONNX_PATH.exists():
            try:
                logger.info("Loading ONNX Depth Anything V2 (%s)...", DEPTH_ONNX_PATH.name)
                depth_session = _create_ort_session(DEPTH_ONNX_PATH)
            except Exception as exc:
                logger.warning(
                    "Depth Anything V2 ONNX unavailable (%s); using RANSAC fallback.",
                    exc,
                )

        _CACHED_MODELS = _SceneModelBundle(
            seg_session=seg_session,
            depth_session=depth_session,
            floor_class_ids=floor_ids,
            furniture_class_ids=furniture_ids,
        )
        return _CACHED_MODELS


def _preprocess_bgr(room_bgr: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Resize BGR image to (H, W) and normalize with ImageNet mean/std to NCHW float32."""
    target_h, target_w = size_hw
    rgb = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return np.ascontiguousarray((tensor - _IMAGENET_MEAN) / _IMAGENET_STD, dtype=np.float32)


def _guided_filter_gray(
    guide_gray: np.ndarray,
    src_mask: np.ndarray,
    radius: int = 8,
    eps: float = 1e-4,
) -> np.ndarray:
    """Fast edge-preserving Guided Filter for sub-pixel alpha matting."""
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


def refine_furniture_alpha_matte(
    raw_mask: np.ndarray,
    room_bgr: np.ndarray,
) -> np.ndarray:
    """Background-remover style Trimap + GrabCut + Guided Alpha Matting (0..255 soft alpha)."""
    h, w = room_bgr.shape[:2]
    binary = (raw_mask > 0).astype(np.uint8) * 255
    if not np.any(binary):
        return np.zeros((h, w), dtype=np.uint8)

    erode_k = max(5, (min(h, w) // 130) | 1)
    dilate_k = max(13, (min(h, w) // 55) | 1)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))

    sure_fg = cv2.erode(binary, erode_kernel)
    probable_fg = cv2.dilate(binary, dilate_kernel)

    if np.any(sure_fg > 0) and np.any(probable_fg == 0):
        gc_mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[probable_fg > 0] = cv2.GC_PR_FGD
        gc_mask[sure_fg > 0] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(
                room_bgr,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                3,
                cv2.GC_INIT_WITH_MASK,
            )
            snapped = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                1.0,
                0.0,
            ).astype(np.float32)
        except cv2.error:
            snapped = binary.astype(np.float32) / 255.0
    else:
        snapped = binary.astype(np.float32) / 255.0

    raw_soft = binary.astype(np.float32) / 255.0
    combined_soft = np.maximum(snapped, raw_soft * 0.85)

    guide_gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    alpha_matte = _guided_filter_gray(guide_gray, combined_soft, radius=9, eps=1.5e-4)

    alpha_matte = np.clip((alpha_matte - 0.18) / (0.82 - 0.18), 0.0, 1.0)
    return np.ascontiguousarray(np.round(alpha_matte * 255.0).astype(np.uint8))


def refine_floor_alpha_matte(
    raw_floor_mask: np.ndarray,
    furniture_alpha: np.ndarray,
    room_bgr: np.ndarray,
) -> np.ndarray:
    """Build a wall-snapped, gap-free floor alpha matte that extends cleanly under furniture."""
    h, w = room_bgr.shape[:2]
    floor_bin = (raw_floor_mask > 0).astype(np.uint8) * 255
    if not np.any(floor_bin):
        return np.zeros((h, w), dtype=np.uint8)

    k_close = max(19, (min(h, w) // 25) | 1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    filled_floor = cv2.morphologyEx(floor_bin, cv2.MORPH_CLOSE, close_kernel)

    if np.any(furniture_alpha > 40):
        furn_bin = (furniture_alpha > 40).astype(np.uint8)
        dil_k = max(15, (min(h, w) // 35) | 1)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
        floor_contact = cv2.dilate((filled_floor > 0).astype(np.uint8), dil_kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(furn_bin, connectivity=8)
        under_furn = np.zeros((h, w), dtype=np.uint8)
        for cid in range(1, num_labels):
            if stats[cid, cv2.CC_STAT_AREA] < 36:
                continue
            comp = labels == cid
            if np.any(floor_contact[comp] > 0):
                under_furn[comp] = 255

        filled_floor = np.maximum(filled_floor, under_furn)
        filled_floor = cv2.morphologyEx(filled_floor, cv2.MORPH_CLOSE, close_kernel)

    guide_gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    soft_floor = _guided_filter_gray(
        guide_gray,
        filled_floor.astype(np.float32) / 255.0,
        radius=10,
        eps=2e-4,
    )
    soft_floor = np.clip((soft_floor - 0.2) / 0.6, 0.0, 1.0)
    return np.ascontiguousarray(np.round(soft_floor * 255.0).astype(np.uint8))


def filter_floor_overlapping_furniture(
    floor_mask: np.ndarray,
    candidate_furniture_mask: np.ndarray,
) -> np.ndarray:
    """Keep only furniture components that rest on or overlap the floor footprint."""
    if not np.any(candidate_furniture_mask) or not np.any(floor_mask):
        return np.zeros_like(candidate_furniture_mask, dtype=np.uint8)

    h, w = floor_mask.shape[:2]
    dilate_px = max(25, (min(h, w) // 22) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
    floor_zone = cv2.dilate((floor_mask > 0).astype(np.uint8), kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (candidate_furniture_mask > 0).astype(np.uint8), connectivity=8
    )

    kept = np.zeros((h, w), dtype=np.uint8)
    min_area = max(30, int(h * w * 0.00015))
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


def estimate_perspective_corners(
    floor_mask: np.ndarray,
    furniture_mask: np.ndarray,
    depth_map: np.ndarray | None = None,
) -> list[list[float]]:
    """Estimate a wide 3D-foreshortened perspective quad [TL, TR, BR, BL]."""
    h, w = floor_mask.shape[:2]
    floor_bin = (floor_mask > 25).astype(np.uint8)

    if int(np.sum(floor_bin)) < 100:
        return [
            [round(w * 0.15, 1), round(h * 0.40, 1)],
            [round(w * 0.85, 1), round(h * 0.40, 1)],
            [round(w * 1.45, 1), round(float(h - 1), 1)],
            [round(-w * 0.45, 1), round(float(h - 1), 1)],
        ]

    ys_vis, xs_vis = np.where(floor_bin > 0)
    y_top = max(0.0, float(np.percentile(ys_vis, 0.5)) - h * 0.03)
    y_bottom_vis = float(np.percentile(ys_vis, 99.5))
    y_bottom = float(h - 1) if y_bottom_vis >= h * 0.85 else min(float(h - 1), y_bottom_vis + h * 0.03)

    if y_bottom - y_top < max(40.0, h * 0.15):
        y_top = max(0.0, y_bottom - max(60.0, h * 0.38))

    center_x = float(np.median(xs_vis))
    roll_slope = 0.0
    if depth_map is not None and depth_map.shape[:2] == (h, w):
        step = max(1, len(xs_vis) // 3000)
        plane = _fit_ransac_plane(
            xs_vis[::step].astype(np.float64),
            ys_vis[::step].astype(np.float64),
            depth_map[ys_vis[::step], xs_vis[::step]].astype(np.float64),
        )
        if plane is not None and abs(plane[1]) > 1e-5:
            roll_slope = float(np.clip(-plane[0] / plane[1], -0.08, 0.08))

    top_w = w * 0.68
    bot_w = w * 1.88

    tl_x = center_x - top_w * 0.5
    tr_x = center_x + top_w * 0.5
    bl_x = (w * 0.5) - bot_w * 0.5
    br_x = (w * 0.5) + bot_w * 0.5

    tl_y = float(np.clip(y_top + roll_slope * (tl_x - center_x), 0.0, y_bottom - 40.0))
    tr_y = float(np.clip(y_top + roll_slope * (tr_x - center_x), 0.0, y_bottom - 40.0))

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
    """Run Trimap alpha matting, wall-snapped floor mask, and perspective estimation."""
    overlapping_furniture = filter_floor_overlapping_furniture(
        raw_floor_mask, raw_furniture_mask
    )
    furniture_alpha = refine_furniture_alpha_matte(overlapping_furniture, room_bgr)
    floor_alpha = refine_floor_alpha_matte(raw_floor_mask, furniture_alpha, room_bgr)

    auto_corners = estimate_perspective_corners(
        floor_mask=floor_alpha,
        furniture_mask=furniture_alpha,
        depth_map=depth_map,
    )

    return {
        "auto_corners": auto_corners,
        "floor_mask": floor_alpha,
        "furniture_mask": furniture_alpha,
        "floor_mask_b64": encode_mask_png_b64(floor_alpha),
        "furniture_mask_b64": encode_mask_png_b64(furniture_alpha),
    }


def analyze_room_scene(room_bgr: np.ndarray) -> dict[str, Any]:
    """Run ONNX SegFormer semantic segmentation and Depth Anything V2 auto-perspective."""
    if not isinstance(room_bgr, np.ndarray) or room_bgr.size == 0:
        raise ValueError("room_bgr must be a non-empty numpy array.")

    bundle = load_scene_models()
    orig_h, orig_w = room_bgr.shape[:2]

    # Cap internal working resolution at 1024px to stay safely under 512MB RAM on Render
    max_dim = max(orig_h, orig_w)
    if max_dim > 1024:
        scale = 1024.0 / max_dim
        work_w = max(64, int(round(orig_w * scale)))
        work_h = max(64, int(round(orig_h * scale)))
        work_bgr = cv2.resize(room_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        work_w, work_h = orig_w, orig_h
        work_bgr = room_bgr

    # 1. SegFormer ADE20K semantic segmentation (ONNX)
    seg_input = _preprocess_bgr(work_bgr, (512, 512))
    logits = bundle.seg_session.run(["logits"], {"pixel_values": seg_input})[0][0]  # (C, 128, 128)
    pred_small = np.argmax(logits, axis=0).astype(np.uint8)
    pred_classes = cv2.resize(pred_small, (work_w, work_h), interpolation=cv2.INTER_NEAREST)

    raw_floor = np.isin(pred_classes, bundle.floor_class_ids).astype(np.uint8) * 255
    raw_furniture = np.isin(pred_classes, bundle.furniture_class_ids).astype(np.uint8) * 255

    # 2. Depth Anything V2 monocular depth estimation (ONNX)
    depth_map: np.ndarray | None = None
    if bundle.depth_session is not None:
        depth_input = _preprocess_bgr(work_bgr, (518, 518))
        pred_depth = bundle.depth_session.run(
            ["predicted_depth"], {"pixel_values": depth_input}
        )[0][0]
        depth_map = cv2.resize(
            pred_depth.astype(np.float32),
            (work_w, work_h),
            interpolation=cv2.INTER_CUBIC,
        )

    result = analyze_room_masks_and_corners(
        room_bgr=work_bgr,
        raw_floor_mask=raw_floor,
        raw_furniture_mask=raw_furniture,
        depth_map=depth_map,
    )

    floor_alpha = result["floor_mask"]
    furniture_alpha = result["furniture_mask"]
    auto_corners = result["auto_corners"]

    if scale != 1.0:
        inv_scale = 1.0 / scale
        floor_alpha = cv2.resize(floor_alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        furniture_alpha = cv2.resize(
            furniture_alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )
        auto_corners = [
            [round(pt[0] * inv_scale, 1), round(pt[1] * inv_scale, 1)]
            for pt in auto_corners
        ]

    return {
        "auto_corners": auto_corners,
        "floor_mask_b64": encode_mask_png_b64(floor_alpha),
        "furniture_mask_b64": encode_mask_png_b64(furniture_alpha),
        "width": orig_w,
        "height": orig_h,
    }