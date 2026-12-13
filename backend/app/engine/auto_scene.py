"""Automatic room scene analysis: ONNX SegFormer ADE20K (high-RAM) with
ultra-lightweight OpenCV floor/furniture segmentation fallback for 512MB tiers.
"""

from __future__ import annotations

import base64
import gc
import json
import logging
import os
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
LABELS_JSON_PATH = MODELS_DIR / "ade20k_labels.json"

# Default False so Render 512MB Free Tier never hits Out-Of-Memory (OOM)
USE_ONNX_SEGFORMER = os.getenv("USE_ONNX_SEGFORMER", "false").lower() == "true"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_FLOOR_KEYWORDS = ("floor", "rug", "carpet")
_FURNITURE_KEYWORDS = (
    "sofa", "couch", "chair", "armchair", "seat", "stool", "table", "desk",
    "bed", "ottoman", "plant", "pot", "curtain", "cabinet", "bench",
    "chest of drawers", "bookcase", "wardrobe",
)


@dataclass
class _SceneModelBundle:
    seg_session: ort.InferenceSession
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
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def load_scene_models(force_reload: bool = False) -> _SceneModelBundle | None:
    """Load ONNX SegFormer only when USE_ONNX_SEGFORMER=true."""
    if not USE_ONNX_SEGFORMER:
        return None

    global _CACHED_MODELS
    if _CACHED_MODELS is not None and not force_reload:
        return _CACHED_MODELS

    with _MODEL_LOCK:
        if _CACHED_MODELS is not None and not force_reload:
            return _CACHED_MODELS
        if not SEGFORMER_ONNX_PATH.exists() or not LABELS_JSON_PATH.exists():
            return None

        seg_session = _create_ort_session(SEGFORMER_ONNX_PATH)
        id2label = json.loads(LABELS_JSON_PATH.read_text(encoding="utf-8"))
        floor_ids, furniture_ids = _resolve_ade20k_class_ids(id2label)
        _CACHED_MODELS = _SceneModelBundle(
            seg_session=seg_session,
            floor_class_ids=floor_ids,
            furniture_class_ids=furniture_ids,
        )
        gc.collect()
        return _CACHED_MODELS


def _segment_floor_lightweight(room_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ultra-low-RAM (<20MB) Lab-color + edge-guided floor & furniture segmentation."""
    h, w = room_bgr.shape[:2]
    lab = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

    # Sample seed region from bottom-center floor area
    y1, y2 = int(h * 0.72), int(h * 0.94)
    x1, x2 = int(w * 0.25), int(w * 0.75)
    seed_patch = lab[y1:y2, x1:x2]
    median_lab = np.median(seed_patch.reshape(-1, 3), axis=0)

    # Color distance from dominant floor tone (weighted more on chroma a,b than shadow L)
    diff = lab - median_lab
    color_dist = np.sqrt(0.35 * (diff[:, :, 0] ** 2) + 1.4 * (diff[:, :, 1] ** 2) + 1.4 * (diff[:, :, 2] ** 2))

    # Strong wall/furniture boundaries via Canny edges
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
    edges_dil = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    candidate = ((color_dist < 26.0) & (edges_dil == 0)).astype(np.uint8)
    # Keep floor mostly in lower 65% of room
    candidate[: int(h * 0.34), :] = 0

    # Keep largest connected floor component touching bottom half
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    raw_floor = np.zeros((h, w), dtype=np.uint8)
    best_cid = -1
    best_area = 0
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        bottom_y = int(stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT])
        if bottom_y > int(h * 0.65) and area > best_area:
            best_area = area
            best_cid = cid

    if best_cid > 0 and best_area > int(h * w * 0.04):
        raw_floor[labels == best_cid] = 255
    else:
        # Safe trapezoidal floor fallback if lighting is extreme
        pts = np.array([
            [int(w * 0.18), int(h * 0.48)],
            [int(w * 0.82), int(h * 0.48)],
            [w - 1, h - 1],
            [0, h - 1],
        ], dtype=np.int32)
        cv2.fillPoly(raw_floor, [pts], 255)

    # Close interior holes and detect resting furniture blobs inside floor hull
    k_hull = max(25, (min(h, w) // 18) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_hull, k_hull))
    closed_floor = cv2.morphologyEx(raw_floor, cv2.MORPH_CLOSE, kernel)
    raw_furniture = np.where((closed_floor > 0) & (raw_floor == 0), 255, 0).astype(np.uint8)
    return raw_floor, raw_furniture


def _preprocess_bgr(room_bgr: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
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


def refine_furniture_alpha_matte(raw_mask: np.ndarray, room_bgr: np.ndarray) -> np.ndarray:
    h, w = room_bgr.shape[:2]
    binary = (raw_mask > 0).astype(np.float32)
    if not np.any(binary > 0):
        return np.zeros((h, w), dtype=np.uint8)
    guide_gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    alpha_matte = _guided_filter_gray(guide_gray, binary, radius=8, eps=1.5e-4)
    alpha_matte = np.clip((alpha_matte - 0.18) / (0.82 - 0.18), 0.0, 1.0)
    return np.ascontiguousarray(np.round(alpha_matte * 255.0).astype(np.uint8))


def refine_floor_alpha_matte(
    raw_floor_mask: np.ndarray,
    furniture_alpha: np.ndarray,
    room_bgr: np.ndarray,
) -> np.ndarray:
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
        guide_gray, filled_floor.astype(np.float32) / 255.0, radius=10, eps=2e-4
    )
    soft_floor = np.clip((soft_floor - 0.2) / 0.6, 0.0, 1.0)
    return np.ascontiguousarray(np.round(soft_floor * 255.0).astype(np.uint8))


def filter_floor_overlapping_furniture(
    floor_mask: np.ndarray,
    candidate_furniture_mask: np.ndarray,
) -> np.ndarray:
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


def estimate_perspective_corners(
    floor_mask: np.ndarray,
    furniture_mask: np.ndarray,
    depth_map: np.ndarray | None = None,
) -> list[list[float]]:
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
    top_w = w * 0.68
    bot_w = w * 1.88
    return [
        [round(center_x - top_w * 0.5, 1), round(y_top, 1)],
        [round(center_x + top_w * 0.5, 1), round(y_top, 1)],
        [round((w * 0.5) + bot_w * 0.5, 1), round(y_bottom, 1)],
        [round((w * 0.5) - bot_w * 0.5, 1), round(y_bottom, 1)],
    ]


def encode_mask_png_b64(mask_u8: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", mask_u8)
    if not success:
        raise RuntimeError("Failed to encode segmentation mask as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def analyze_room_masks_and_corners(
    room_bgr: np.ndarray,
    raw_floor_mask: np.ndarray,
    raw_furniture_mask: np.ndarray,
    depth_map: np.ndarray | None = None,
    encode_b64: bool = True,
) -> dict[str, Any]:
    overlapping_furniture = filter_floor_overlapping_furniture(raw_floor_mask, raw_furniture_mask)
    furniture_alpha = refine_furniture_alpha_matte(overlapping_furniture, room_bgr)
    floor_alpha = refine_floor_alpha_matte(raw_floor_mask, furniture_alpha, room_bgr)
    auto_corners = estimate_perspective_corners(floor_alpha, furniture_alpha, depth_map)

    out: dict[str, Any] = {
        "auto_corners": auto_corners,
        "floor_mask": floor_alpha,
        "furniture_mask": furniture_alpha,
    }
    if encode_b64:
        out["floor_mask_b64"] = encode_mask_png_b64(floor_alpha)
        out["furniture_mask_b64"] = encode_mask_png_b64(furniture_alpha)
    return out


def analyze_room_scene(room_bgr: np.ndarray) -> dict[str, Any]:
    if not isinstance(room_bgr, np.ndarray) or room_bgr.size == 0:
        raise ValueError("room_bgr must be a non-empty numpy array.")

    orig_h, orig_w = room_bgr.shape[:2]
    max_dim = max(orig_h, orig_w)
    if max_dim > 512:
        scale = 512.0 / max_dim
        work_w = max(64, int(round(orig_w * scale)))
        work_h = max(64, int(round(orig_h * scale)))
        work_bgr = cv2.resize(room_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        work_w, work_h = orig_w, orig_h
        work_bgr = room_bgr

    bundle = load_scene_models()
    if bundle is not None:
        seg_input = _preprocess_bgr(work_bgr, (512, 512))
        logits = bundle.seg_session.run(["logits"], {"pixel_values": seg_input})[0][0]
        pred_small = np.argmax(logits, axis=0).astype(np.uint8)
        del logits, seg_input
        pred_classes = cv2.resize(pred_small, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
        raw_floor = np.isin(pred_classes, bundle.floor_class_ids).astype(np.uint8) * 255
        raw_furniture = np.isin(pred_classes, bundle.furniture_class_ids).astype(np.uint8) * 255
        del pred_small, pred_classes
    else:
        raw_floor, raw_furniture = _segment_floor_lightweight(work_bgr)

    result = analyze_room_masks_and_corners(
        room_bgr=work_bgr,
        raw_floor_mask=raw_floor,
        raw_furniture_mask=raw_furniture,
        depth_map=None,
        encode_b64=False,
    )
    del raw_floor, raw_furniture

    floor_alpha = result["floor_mask"]
    furniture_alpha = result["furniture_mask"]
    auto_corners = result["auto_corners"]

    if scale != 1.0:
        inv_scale = 1.0 / scale
        floor_alpha = cv2.resize(floor_alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        furniture_alpha = cv2.resize(furniture_alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        auto_corners = [
            [round(pt[0] * inv_scale, 1), round(pt[1] * inv_scale, 1)]
            for pt in auto_corners
        ]

    payload = {
        "auto_corners": auto_corners,
        "floor_mask_b64": encode_mask_png_b64(floor_alpha),
        "furniture_mask_b64": encode_mask_png_b64(furniture_alpha),
        "width": orig_w,
        "height": orig_h,
    }
    del floor_alpha, furniture_alpha
    gc.collect()
    return payload