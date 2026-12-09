"""Image format, size, and dimension checks with safe OpenCV BGR conversion."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_RESOLUTION = (300, 300)  # (min_width, min_height)
MAX_IMAGE_WIDTH = 2000


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails validation."""


def validate_image_metadata(filename: str, size_bytes: int) -> None:
    """Validate uploaded image extension and file size."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported image format for '{filename}'. Allowed: JPG, PNG, WEBP."
        )
    if size_bytes <= 0 or size_bytes > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError("Image size must be between 1 byte and 15 MB.")


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    """Convert a Pillow Image (handling EXIF orientation and alpha) to BGR ndarray."""
    img = ImageOps.exif_transpose(img)

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba)
        rgb = composited.convert("RGB")
    elif img.mode != "RGB":
        rgb = img.convert("RGB")
    else:
        rgb = img

    rgb_array = np.asarray(rgb, dtype=np.uint8)
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


def validate_and_decode_image(
    image_bytes: bytes,
    filename: str | None = None,
    *,
    min_width: int = MIN_RESOLUTION[0],
    min_height: int = MIN_RESOLUTION[1],
    max_bytes: int = MAX_FILE_SIZE_BYTES,
    max_width: int = MAX_IMAGE_WIDTH,
) -> np.ndarray:
    """Validate image bytes and decode into a resized OpenCV BGR numpy array.

    Checks:
    - Non-empty payload within ``max_bytes`` (default 15 MB)
    - Allowed filename extension (if provided) and verified JPEG/PNG/WEBP format
    - Minimum dimensions of ``min_width`` x ``min_height`` (default 300x300)
    - Aspect-ratio-preserving downscale when width exceeds ``max_width`` (default 2000px)
    """
    if not image_bytes:
        raise ImageValidationError("Image payload is empty.")
    if len(image_bytes) > max_bytes:
        raise ImageValidationError("Image size exceeds the 15 MB limit.")

    if filename is not None:
        validate_image_metadata(filename, len(image_bytes))

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image content format '{img_format or 'unknown'}'. "
                    "Allowed: JPG, PNG, WEBP."
                )
            img.load()
            bgr_img = _pil_to_bgr(img)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ImageValidationError("Invalid or corrupted image file.") from exc

    height, width = bgr_img.shape[:2]
    if width < min_width or height < min_height:
        raise ImageValidationError(
            f"Image resolution {width}x{height} is below the minimum {min_width}x{min_height}."
        )

    if width > max_width:
        scale = max_width / float(width)
        new_height = max(1, int(round(height * scale)))
        bgr_img = cv2.resize(bgr_img, (max_width, new_height), interpolation=cv2.INTER_AREA)

    return np.ascontiguousarray(bgr_img)
