import React, { useCallback, useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";

export type CornerTuple = [number, number];
export type FloorCorners = [CornerTuple, CornerTuple, CornerTuple, CornerTuple];

export interface FloorCanvasProps {
  imageUrl?: string;
  corners: FloorCorners | null;
  onCornersChange: (corners: FloorCorners) => void;
  onNaturalSizeChange?: (size: { width: number; height: number }) => void;
}

const HANDLE_META = [
  { label: "TL", name: "Top-Left", color: "#06B6D4" },
  { label: "TR", name: "Top-Right", color: "#F59E0B" },
  { label: "BR", name: "Bottom-Right", color: "#10B981" },
  { label: "BL", name: "Bottom-Left", color: "#F43F5E" },
] as const;

const HANDLE_RADIUS = 10;
const HIT_RADIUS = 24;

export function getDefaultFloorCorners(width: number, height: number): FloorCorners {
  return [
    [Math.round(width * 0.2), Math.round(height * 0.55)],
    [Math.round(width * 0.8), Math.round(height * 0.55)],
    [Math.round(width * 0.94), Math.round(height * 0.94)],
    [Math.round(width * 0.06), Math.round(height * 0.94)],
  ];
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export const FloorCanvas: React.FC<FloorCanvasProps> = ({
  imageUrl,
  corners,
  onCornersChange,
  onNaturalSizeChange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);

  const [naturalSize, setNaturalSize] = useState<{ width: number; height: number } | null>(null);
  const [displaySize, setDisplaySize] = useState<{ width: number; height: number }>({
    width: 640,
    height: 420,
  });
  const [activeHandle, setActiveHandle] = useState<number | null>(null);
  const [hoverHandle, setHoverHandle] = useState<number | null>(null);

  // Compute responsive display dimensions preserving exact image aspect ratio
  const recomputeDisplaySize = useCallback(
    (natWidth: number, natHeight: number) => {
      const container = containerRef.current;
      const availWidth = container ? Math.max(260, container.clientWidth) : 640;
      const maxHeight = 560;

      const scaleByWidth = availWidth / natWidth;
      const scaleByHeight = maxHeight / natHeight;
      const scale = Math.min(scaleByWidth, scaleByHeight);

      setDisplaySize({
        width: Math.max(1, Math.round(natWidth * scale)),
        height: Math.max(1, Math.round(natHeight * scale)),
      });
    },
    []
  );

  // Load room image whenever imageUrl changes
  useEffect(() => {
    if (!imageUrl) {
      imageRef.current = null;
      setNaturalSize(null);
      return;
    }

    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      imageRef.current = img;
      const size = { width: img.naturalWidth, height: img.naturalHeight };
      setNaturalSize(size);
      onNaturalSizeChange?.(size);
      recomputeDisplaySize(size.width, size.height);
    };
    img.src = imageUrl;

    return () => {
      cancelled = true;
    };
  }, [imageUrl, onNaturalSizeChange, recomputeDisplaySize]);

  // Observe container resize to keep canvas responsive
  useEffect(() => {
    const container = containerRef.current;
    if (!container || !naturalSize) return;

    const observer = new ResizeObserver(() => {
      recomputeDisplaySize(naturalSize.width, naturalSize.height);
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, [naturalSize, recomputeDisplaySize]);

  // Draw room photo, polygon overlay, perspective cross-guides, and 4 handles
  useEffect(() => {
    const canvas = canvasRef.current;
    const img = imageRef.current;
    if (!canvas || !img || !naturalSize) return;

    const dpr = window.devicePixelRatio || 1;
    const { width: dispW, height: dispH } = displaySize;
    canvas.width = Math.round(dispW * dpr);
    canvas.height = Math.round(dispH * dpr);
    canvas.style.width = `${dispW}px`;
    canvas.style.height = `${dispH}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, dispW, dispH);
    ctx.drawImage(img, 0, 0, dispW, dispH);

    if (!corners) return;

    const scaleX = dispW / naturalSize.width;
    const scaleY = dispH / naturalSize.height;
    const pts = corners.map(([nx, ny]) => [nx * scaleX, ny * scaleY] as const);

    // Semi-transparent floor polygon fill
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i][0], pts[i][1]);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(6, 182, 212, 0.22)";
    ctx.fill();

    // Subtle interior perspective cross-guides
    ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    ctx.lineTo(pts[2][0], pts[2][1]);
    ctx.moveTo(pts[1][0], pts[1][1]);
    ctx.lineTo(pts[3][0], pts[3][1]);
    ctx.stroke();

    // Polygon outline
    ctx.setLineDash([]);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i][0], pts[i][1]);
    }
    ctx.closePath();
    ctx.stroke();

    ctx.strokeStyle = "rgba(6, 182, 212, 0.9)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();

    // 4 brightly colored draggable handles
    pts.forEach(([dx, dy], idx) => {
      const meta = HANDLE_META[idx];
      const isFocused = activeHandle === idx || hoverHandle === idx;
      const radius = isFocused ? HANDLE_RADIUS + 3 : HANDLE_RADIUS;

      ctx.save();
      // Outer contrast halo
      ctx.beginPath();
      ctx.arc(dx, dy, radius + 3, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
      ctx.fill();

      // Colored handle body
      ctx.beginPath();
      ctx.arc(dx, dy, radius, 0, Math.PI * 2);
      ctx.fillStyle = meta.color;
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      // Corner label pill
      ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
      const textWidth = ctx.measureText(meta.label).width;
      const pillW = textWidth + 10;
      const pillH = 18;
      const offsetY = idx < 2 ? -radius - pillH - 6 : radius + 6;
      const pillX = clamp(dx - pillW / 2, 4, dispW - pillW - 4);
      const pillY = clamp(dy + offsetY, 4, dispH - pillH - 4);

      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, 5);
      ctx.fill();
      ctx.strokeStyle = meta.color;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.textBaseline = "middle";
      ctx.fillText(meta.label, pillX + 5, pillY + pillH / 2 + 0.5);
      ctx.restore();
    });
  }, [corners, displaySize, naturalSize, activeHandle, hoverHandle]);

  const clientToNatural = (clientX: number, clientY: number): CornerTuple | null => {
    const canvas = canvasRef.current;
    if (!canvas || !naturalSize) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const rx = clamp(clientX - rect.left, 0, rect.width);
    const ry = clamp(clientY - rect.top, 0, rect.height);
    const nx = Math.round((rx / rect.width) * naturalSize.width);
    const ny = Math.round((ry / rect.height) * naturalSize.height);
    return [nx, ny];
  };

  const findHitHandle = (clientX: number, clientY: number): number | null => {
    const canvas = canvasRef.current;
    if (!canvas || !corners || !naturalSize) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const scaleX = rect.width / naturalSize.width;
    const scaleY = rect.height / naturalSize.height;

    let closestIdx: number | null = null;
    let closestDist = HIT_RADIUS;

    corners.forEach(([nx, ny], idx) => {
      const dx = nx * scaleX - px;
      const dy = ny * scaleY - py;
      const dist = Math.hypot(dx, dy);
      if (dist <= closestDist) {
        closestDist = dist;
        closestIdx = idx;
      }
    });
    return closestIdx;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const hit = findHitHandle(e.clientX, e.clientY);
    if (hit === null) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setActiveHandle(hit);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (activeHandle !== null && corners) {
      const nextPt = clientToNatural(e.clientX, e.clientY);
      if (!nextPt) return;
      const updated = corners.map((pt, idx) =>
        idx === activeHandle ? nextPt : pt
      ) as FloorCorners;
      onCornersChange(updated);
      return;
    }
    setHoverHandle(findHitHandle(e.clientX, e.clientY));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (activeHandle !== null) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      setActiveHandle(null);
    }
  };

  const handleReset = () => {
    if (!naturalSize) return;
    onCornersChange(getDefaultFloorCorners(naturalSize.width, naturalSize.height));
  };

  const cursorClass =
    activeHandle !== null
      ? "cursor-grabbing"
      : hoverHandle !== null
        ? "cursor-grab"
        : "cursor-crosshair";

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          {HANDLE_META.map((meta, idx) => (
            <span key={meta.label} className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2.5 w-2.5 rounded-full ring-1 ring-white/60"
                style={{ backgroundColor: meta.color }}
              />
              <span className="font-medium text-slate-300">{meta.label}</span>
              {corners && (
                <span className="font-mono text-[11px] text-slate-500">
                  ({corners[idx][0]}, {corners[idx][1]})
                </span>
              )}
            </span>
          ))}
        </div>

        {naturalSize && (
          <div className="flex items-center gap-3">
            <span className="font-mono text-[11px] text-slate-500">
              Source: {naturalSize.width} × {naturalSize.height} px
            </span>
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-cyan-500/60 hover:text-white"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Corners
            </button>
          </div>
        )}
      </div>

      <div
        ref={containerRef}
        className="relative flex min-h-[320px] w-full items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70 p-2"
      >
        {imageUrl ? (
          <canvas
            ref={canvasRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className={`touch-none select-none rounded-lg shadow-lg ${cursorClass}`}
          />
        ) : (
          <div className="flex flex-col items-center gap-2 px-6 py-14 text-center">
            <p className="text-sm font-medium text-slate-300">
              Upload a room photo or load the sample room to outline the floor
            </p>
            <p className="text-xs text-slate-500">
              Supports JPG, PNG, and WEBP (minimum 300 × 300 px)
            </p>
          </div>
        )}
      </div>
    </div>
  );
};

export default FloorCanvas;
