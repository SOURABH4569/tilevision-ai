"""FastAPI entry point and image rendering endpoints for TileVision AI."""

from __future__ import annotations

import io

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.engine.homography import (
    apply_floor_perspective,
    auto_segment_furniture_grabcut,
    decode_foreground_mask,
)
from app.engine.tiler import generate_tiled_surface
from app.engine.validator import ImageValidationError, validate_and_decode_image
from app.schemas import (
    AutoSelectFurnitureParams,
    HealthResponse,
    RenderFloorParams,
    RoomValidationResponse,
)

from app.engine.auto_scene import analyze_room_scene, load_scene_models
from app.engine.homography import (
    apply_floor_perspective,
    auto_segment_furniture_grabcut,
    decode_foreground_mask,
)
from app.engine.tiler import generate_tiled_surface
from app.engine.validator import ImageValidationError, validate_and_decode_image
from app.schemas import (
    AutoAnalyzeRoomResponse,
    AutoSelectFurnitureParams,
    HealthResponse,
    RenderFloorParams,
    RoomValidationResponse,
)


app = FastAPI(title="TileVision AI Engine", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_CANVAS_SIDE = 2400
JPEG_QUALITY = 92


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic ValidationError into a concise, readable message."""
    messages: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "Invalid value")
        messages.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(messages) or "Invalid request parameters."

@app.on_event("startup")
def preload_ai_models() -> None:
    """Warm up SegFormer & Depth Anything V2 models in memory."""
    load_scene_models()

@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", engine="OpenCV Deterministic Pipeline v0.2")


@app.post("/api/v1/validate-room", response_model=RoomValidationResponse)
async def validate_room_image(file: UploadFile = File(...)) -> RoomValidationResponse:
    """Validate an uploaded room image and return its dimensions."""
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only JPG, PNG, or WEBP allowed.")

    contents = await file.read()
    try:
        room_bgr = validate_and_decode_image(contents, filename=file.filename or None)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    height, width = room_bgr.shape[:2]
    size_mb = len(contents) / (1024 * 1024)
    return RoomValidationResponse(
        filename=file.filename,
        width=width,
        height=height,
        size_mb=round(size_mb, 2),
        status="ready_for_floor_selection",
    )

@app.post("/api/v1/auto-analyze-room", response_model=AutoAnalyzeRoomResponse)
async def auto_analyze_room(
    room_image: UploadFile = File(...),
) -> AutoAnalyzeRoomResponse:
    """Auto-detect wall-to-wall floor corners and foreground furniture via AI."""
    room_bytes = await room_image.read()
    try:
        room_bgr = validate_and_decode_image(
            room_bytes, filename=room_image.filename or None
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid room_image: {exc}") from exc

    try:
        analysis = analyze_room_scene(room_bgr)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Scene analysis failed: {exc}"
        ) from exc

    return AutoAnalyzeRoomResponse(**analysis)

@app.post("/api/v1/auto-select-furniture")
async def auto_select_furniture(
    room_image: UploadFile = File(...),
    bbox: str = Form(...),
) -> StreamingResponse:
    """Segment furniture inside [x1, y1, x2, y2] via GrabCut and return a B&W mask PNG."""
    try:
        params = AutoSelectFurnitureParams(bbox=bbox)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=_format_validation_error(exc)) from exc

    room_bytes = await room_image.read()
    try:
        room_bgr = validate_and_decode_image(
            room_bytes, filename=room_image.filename or None
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid room_image: {exc}") from exc

    try:
        mask_u8 = auto_segment_furniture_grabcut(room_bgr, params.bbox, iterations=5)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    success, encoded = cv2.imencode(".png", mask_u8)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode foreground mask PNG.")

    return StreamingResponse(
        io.BytesIO(encoded.tobytes()),
        media_type="image/png",
        headers={"Content-Disposition": 'inline; filename="foreground_mask.png"'},
    )


@app.post("/api/v1/render-floor")
async def render_floor(
    room_image: UploadFile = File(...),
    tile_image: UploadFile = File(...),
    corners: str = Form(...),
    layout: str = Form("straight"),
    rotation: int = Form(0),
    grout_color: str = Form("#CCCCCC"),
    grout_thickness: int = Form(4),
    tile_scale: float = Form(1.0),
    shadow_intensity: float = Form(0.6),
    finish: str = Form("matte"),
    floor_mask: UploadFile | None = File(None),
    foreground_mask: UploadFile | None = File(None),
) -> StreamingResponse:
    """Render a tile texture under furniture with cutouts, contact shadows, and finish."""
    try:
        params = RenderFloorParams(
            corners=corners,
            layout=layout,
            rotation=rotation,
            grout_color=grout_color,
            grout_thickness=grout_thickness,
            tile_scale=tile_scale,
            shadow_intensity=shadow_intensity,
            finish=finish,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=_format_validation_error(exc)) from exc

    room_bytes = await room_image.read()
    tile_bytes = await tile_image.read()

    try:
        room_bgr = validate_and_decode_image(
            room_bytes, filename=room_image.filename or None
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid room_image: {exc}") from exc

    try:
        tile_bgr = validate_and_decode_image(
            tile_bytes, filename=tile_image.filename or None
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tile_image: {exc}") from exc

    room_h, room_w = room_bgr.shape[:2]

    floor_mask_arr: np.ndarray | None = None
    if floor_mask is not None:
        floor_bytes = await floor_mask.read()
        if floor_bytes:
            try:
                floor_mask_arr = decode_foreground_mask(
                    floor_bytes,
                    target_width=room_w,
                    target_height=room_h,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid floor_mask: {exc}"
                ) from exc

    fg_mask_arr: np.ndarray | None = None
    if foreground_mask is not None:
        mask_bytes = await foreground_mask.read()
        if not mask_bytes:
            raise HTTPException(status_code=400, detail="Invalid foreground_mask: empty file.")
        try:
            fg_mask_arr = decode_foreground_mask(
                mask_bytes,
                target_width=room_w,
                target_height=room_h,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid foreground_mask: {exc}"
            ) from exc

    canvas_side = min(max(room_w, room_h), MAX_CANVAS_SIDE)

    try:
        tiled_canvas = generate_tiled_surface(
            tile_img=tile_bgr,
            canvas_size=(canvas_side, canvas_side),
            layout=params.layout,
            rotation=params.rotation,
            grout_color=params.grout_color,
            grout_thickness=params.grout_thickness,
            tile_scale=params.tile_scale,
        )
        composited_bgr = apply_floor_perspective(
            room_img=room_bgr,
            tiled_canvas=tiled_canvas,
            corners=params.corners,
            floor_mask=floor_mask_arr,
            foreground_mask=fg_mask_arr,
            shadow_intensity=params.shadow_intensity,
            finish=params.finish,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    success, encoded = cv2.imencode(
        ".jpg",
        composited_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
    )
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode rendered image.")

    return StreamingResponse(
        io.BytesIO(encoded.tobytes()),
        media_type="image/jpeg",
        headers={"Content-Disposition": 'inline; filename="rendered_floor.jpg"'},
    )