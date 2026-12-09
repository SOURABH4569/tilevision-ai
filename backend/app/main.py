"""FastAPI entry point and image rendering endpoints for TileVision AI."""

from __future__ import annotations

import io

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.engine.homography import apply_floor_perspective
from app.engine.tiler import generate_tiled_surface
from app.engine.validator import ImageValidationError, validate_and_decode_image
from app.schemas import HealthResponse, RenderFloorParams, RoomValidationResponse

app = FastAPI(title="TileVision AI Engine", version="0.1.0")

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


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", engine="OpenCV Deterministic Pipeline v0.1")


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
) -> StreamingResponse:
    """Render a tile texture onto 4 room floor corners and stream back a JPEG."""
    try:
        params = RenderFloorParams(
            corners=corners,
            layout=layout,
            rotation=rotation,
            grout_color=grout_color,
            grout_thickness=grout_thickness,
            tile_scale=tile_scale,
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
