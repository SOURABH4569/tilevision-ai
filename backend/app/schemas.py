"""Pydantic request and response models for the TileVision AI API."""

from __future__ import annotations

import json
import math
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

LayoutMode = Literal["straight", "brick", "diagonal"]
RotationDegrees = Literal[0, 90, 180, 270]

_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _polygon_area(points: list[list[float]]) -> float:
    """Compute polygon area using the shoelace formula."""
    n = len(points)
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    engine: str


class RoomValidationResponse(BaseModel):
    """Response payload for room image pre-validation."""

    filename: str | None
    width: int
    height: int
    size_mb: float
    status: str


class RenderFloorParams(BaseModel):
    """Validated parameters for POST /api/v1/render-floor."""

    corners: list[list[float]] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Four [x, y] floor corners: [top-left, top-right, bottom-right, bottom-left].",
    )
    layout: LayoutMode = "straight"
    rotation: RotationDegrees = 0
    grout_color: str = "#CCCCCC"
    grout_thickness: int = Field(default=4, ge=0, le=50)
    tile_scale: float = Field(default=1.0, gt=0.0, le=10.0)

    @field_validator("layout", mode="before")
    @classmethod
    def _normalize_layout(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "grid":
                return "straight"
            return normalized
        return value

    @field_validator("corners", mode="before")
    @classmethod
    def _parse_corners(cls, value: object) -> list[list[float]]:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError("corners must be a valid JSON list of 4 [x, y] points.") from exc

        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError("corners must contain exactly 4 [x, y] points.")

        parsed: list[list[float]] = []
        for idx, pt in enumerate(value):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"Corner {idx} must be a [x, y] pair.")
            x, y = pt
            if isinstance(x, bool) or isinstance(y, bool):
                raise ValueError(f"Corner {idx} coordinates must be numeric.")
            try:
                fx, fy = float(x), float(y)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Corner {idx} coordinates must be numeric.") from exc
            if not (math.isfinite(fx) and math.isfinite(fy)):
                raise ValueError(f"Corner {idx} coordinates must be finite numbers.")
            parsed.append([fx, fy])

        if _polygon_area(parsed) < 10.0:
            raise ValueError("corners define a degenerate or collinear polygon.")

        return parsed

    @field_validator("grout_color")
    @classmethod
    def _validate_grout_color(cls, value: str) -> str:
        cleaned = value.strip()
        match = _HEX_COLOR_RE.match(cleaned)
        if not match:
            raise ValueError("grout_color must be a valid hex color (#RGB or #RRGGBB).")
        hex_digits = match.group(1)
        if len(hex_digits) == 3:
            hex_digits = "".join(ch * 2 for ch in hex_digits)
        return f"#{hex_digits.upper()}"
