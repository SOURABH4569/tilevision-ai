# TileVision AI - Technical Specification (MVP Stage 1)

## Tech Stack
- **Backend:** Python 3.11+, FastAPI, OpenCV (`cv2`), NumPy, Pillow, Pydantic.
- **Frontend:** React, TypeScript, Vite, Tailwind CSS, HTML5 Canvas.

## Core Design Principles
1. **Exact SKU Texture Fidelity:** Never use generative AI to alter tile patterns. Preserve original tile colors, marble veins, and textures deterministically.
2. **Perspective Accuracy:** Map flat tiled grids onto 4 user-selected floor corners `[top-left, top-right, bottom-right, bottom-left]` using OpenCV `getPerspectiveTransform` and `warpPerspective`.
3. **Realistic Blending:** Feather mask edges slightly (Gaussian blur on mask) and preserve luminance/shadows from the original floor so tiles look grounded, not pasted.

## API Contract
- `POST /api/v1/render-floor`
  - **Form Data:** `room_image` (file), `tile_image` (file), `corners` (JSON string of 4 `[x, y]` points), `layout` (`straight` | `brick` | `diagonal`), `rotation` (`0` | `90` | `180` | `270`), `grout_color` (hex string), `grout_thickness` (int px), `tile_scale` (float).
  - **Response:** Rendered PNG/JPEG image bytes or Base64 string.