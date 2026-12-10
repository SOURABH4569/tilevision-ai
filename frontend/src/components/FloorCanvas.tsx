import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  BoxSelect,
  Eraser,
  Info,
  Loader2,
  Paintbrush,
  PencilRuler,
  RotateCcw,
  Trash2,
  Undo2,
} from "lucide-react";

export type CornerTuple = [number, number];
export type FloorCorners = [CornerTuple, CornerTuple, CornerTuple, CornerTuple];
export type BoundingBox = [number, number, number, number];
type StageMode = "corners" | "furniture";
type FurnitureTool = "magic-box" | "brush" | "eraser";

export interface FloorCanvasProps {
  imageUrl?: string;
  corners: FloorCorners | null;
  initialMaskB64?: string | null;
  onCornersChange: (corners: FloorCorners) => void;
  onNaturalSizeChange?: (size: { width: number; height: number }) => void;
  onMaskFileChange?: (maskFile: File | null) => void;
  onAutoSelectFurniture?: (bbox: BoundingBox) => Promise<Blob>;
}

const HANDLE_META = [
  { label: "TL", name: "Top-Left", color: "#06B6D4" },
  { label: "TR", name: "Top-Right", color: "#F59E0B" },
  { label: "BR", name: "Bottom-Right", color: "#10B981" },
  { label: "BL", name: "Bottom-Left", color: "#F43F5E" },
] as const;

const HANDLE_RADIUS = 10;
const HIT_RADIUS = 24;
const MAX_UNDO_STEPS = 20;
const MASK_FILL_COLOR = "#0ea5e9"; // Translucent blue/cyan highlight when blended at ~45% alpha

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
  initialMaskB64,
  onCornersChange,
  onNaturalSizeChange,
  onMaskFileChange,
  onAutoSelectFurniture,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);

  // Offscreen mask canvas maintained at exact natural image resolution
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const lastStrokePtRef = useRef<CornerTuple | null>(null);

  const [stageMode, setStageMode] = useState<StageMode>("corners");
  const [furnitureTool, setFurnitureTool] = useState<FurnitureTool>("magic-box");
  const [brushSize, setBrushSize] = useState<number>(28);
  const [undoCount, setUndoCount] = useState<number>(0);
  const [hasMask, setHasMask] = useState<boolean>(false);
  const [maskVersion, setMaskVersion] = useState<number>(0);
  const [isAutoSelecting, setIsAutoSelecting] = useState<boolean>(false);

  const [naturalSize, setNaturalSize] = useState<{ width: number; height: number } | null>(null);
  const [displaySize, setDisplaySize] = useState<{ width: number; height: number }>({
    width: 640,
    height: 420,
  });

  // Interaction states
  const [activeHandle, setActiveHandle] = useState<number | null>(null);
  const [hoverHandle, setHoverHandle] = useState<number | null>(null);
  const [isBrushing, setIsBrushing] = useState<boolean>(false);
  const [hoverNaturalPt, setHoverNaturalPt] = useState<CornerTuple | null>(null);
  const [boxDragStart, setBoxDragStart] = useState<CornerTuple | null>(null);
  const [boxDragCurrent, setBoxDragCurrent] = useState<CornerTuple | null>(null);

  const recomputeDisplaySize = useCallback((natWidth: number, natHeight: number) => {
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
  }, []);

  const syncMaskExport = useCallback(() => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) {
      setHasMask(false);
      onMaskFileChange?.(null);
      return;
    }

    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;

    const { data } = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    let anyOpaque = false;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] > 10) {
        anyOpaque = true;
        break;
      }
    }

    setHasMask(anyOpaque);
    if (!anyOpaque) {
      onMaskFileChange?.(null);
      return;
    }

    maskCanvas.toBlob((blob) => {
      if (!blob) {
        onMaskFileChange?.(null);
        return;
      }
      onMaskFileChange?.(new File([blob], "foreground_mask.png", { type: "image/png" }));
    }, "image/png");
  }, [onMaskFileChange]);

  const pushUndoSnapshot = useCallback(() => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;
    const snap = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    const nextStack = [...undoStackRef.current, snap].slice(-MAX_UNDO_STEPS);
    undoStackRef.current = nextStack;
    setUndoCount(nextStack.length);
  }, []);

  // Load room image and reset offscreen mask canvas whenever imageUrl changes
  useEffect(() => {
    if (!imageUrl) {
      imageRef.current = null;
      maskCanvasRef.current = null;
      undoStackRef.current = [];
      setUndoCount(0);
      setHasMask(false);
      setNaturalSize(null);
      onMaskFileChange?.(null);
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

      const offscreen = document.createElement("canvas");
      offscreen.width = size.width;
      offscreen.height = size.height;
      maskCanvasRef.current = offscreen;
      undoStackRef.current = [];
      setUndoCount(0);
      setHasMask(false);
      setMaskVersion((v) => v + 1);
      onMaskFileChange?.(null);
    };
    img.src = imageUrl;

    return () => {
      cancelled = true;
    };
  }, [imageUrl, onMaskFileChange, onNaturalSizeChange, recomputeDisplaySize]);

  // Observe container resize
  useEffect(() => {
    const container = containerRef.current;
    if (!container || !naturalSize) return;

    const observer = new ResizeObserver(() => {
      if (container.clientWidth > 0) {
        recomputeDisplaySize(naturalSize.width, naturalSize.height);
      }
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, [naturalSize, recomputeDisplaySize]);

  // Load AI-generated foreground mask when provided
  useEffect(() => {
    if (!initialMaskB64 || !naturalSize) return;
    let cancelled = false;

    const loadAiMask = async () => {
      const res = await fetch(`data:image/png;base64,${initialMaskB64}`);
      const blob = await res.blob();
      if (cancelled) return;
      await mergeGrabCutMaskBlob(blob);
    };

    void loadAiMask();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialMaskB64, naturalSize]);

  // Render room photo, translucent furniture cutout mask, floor polygon/handles, and active tool overlay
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

    const scaleX = dispW / naturalSize.width;
    const scaleY = dispH / naturalSize.height;

    // Draw translucent furniture cutout overlay if present
    const maskCanvas = maskCanvasRef.current;
    if (maskCanvas) {
      ctx.save();
      ctx.globalAlpha = stageMode === "furniture" ? 0.52 : 0.3;
      ctx.drawImage(maskCanvas, 0, 0, dispW, dispH);
      ctx.restore();
    }

    // Draw floor polygon & corner handles
    if (corners) {
      const pts = corners.map(([nx, ny]) => [nx * scaleX, ny * scaleY] as const);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(pts[i][0], pts[i][1]);
      }
      ctx.closePath();
      ctx.fillStyle =
        stageMode === "corners"
          ? "rgba(6, 182, 212, 0.22)"
          : "rgba(6, 182, 212, 0.08)";
      ctx.fill();

      if (stageMode === "corners") {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[2][0], pts[2][1]);
        ctx.moveTo(pts[1][0], pts[1][1]);
        ctx.lineTo(pts[3][0], pts[3][1]);
        ctx.stroke();
      }

      ctx.setLineDash(stageMode === "corners" ? [] : [5, 4]);
      ctx.strokeStyle = stageMode === "corners" ? "#ffffff" : "rgba(255, 255, 255, 0.5)";
      ctx.lineWidth = stageMode === "corners" ? 2.5 : 1.5;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(pts[i][0], pts[i][1]);
      }
      ctx.closePath();
      ctx.stroke();

      if (stageMode === "corners") {
        ctx.strokeStyle = "rgba(6, 182, 212, 0.9)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.restore();

      if (stageMode === "corners") {
        pts.forEach(([dx, dy], idx) => {
          const meta = HANDLE_META[idx];
          const isFocused = activeHandle === idx || hoverHandle === idx;
          const radius = isFocused ? HANDLE_RADIUS + 3 : HANDLE_RADIUS;

          ctx.save();
          ctx.beginPath();
          ctx.arc(dx, dy, radius + 3, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
          ctx.fill();

          ctx.beginPath();
          ctx.arc(dx, dy, radius, 0, Math.PI * 2);
          ctx.fillStyle = meta.color;
          ctx.fill();
          ctx.lineWidth = 2.5;
          ctx.strokeStyle = "#ffffff";
          ctx.stroke();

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
      }
    }

    // Draw Magic Box selection rectangle while dragging
    if (stageMode === "furniture" && furnitureTool === "magic-box" && boxDragStart && boxDragCurrent) {
      const x1 = Math.min(boxDragStart[0], boxDragCurrent[0]) * scaleX;
      const y1 = Math.min(boxDragStart[1], boxDragCurrent[1]) * scaleY;
      const w = Math.abs(boxDragCurrent[0] - boxDragStart[0]) * scaleX;
      const h = Math.abs(boxDragCurrent[1] - boxDragStart[1]) * scaleY;

      ctx.save();
      ctx.fillStyle = "rgba(16, 185, 129, 0.16)";
      ctx.fillRect(x1, y1, w, h);
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x1, y1, w, h);

      const natW = Math.round(Math.abs(boxDragCurrent[0] - boxDragStart[0]));
      const natH = Math.round(Math.abs(boxDragCurrent[1] - boxDragStart[1]));
      const badge = `${natW} × ${natH} px`;
      ctx.setLineDash([]);
      ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
      const tw = ctx.measureText(badge).width;
      const bx = clamp(x1, 4, dispW - tw - 16);
      const by = clamp(y1 - 24, 4, dispH - 22);
      ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
      ctx.beginPath();
      ctx.roundRect(bx, by, tw + 12, 20, 5);
      ctx.fill();
      ctx.fillStyle = "#6ee7b7";
      ctx.textBaseline = "middle";
      ctx.fillText(badge, bx + 6, by + 10);
      ctx.restore();
    }

    // Draw live Brush / Eraser cursor ring
    if (
      stageMode === "furniture" &&
      (furnitureTool === "brush" || furnitureTool === "eraser") &&
      hoverNaturalPt
    ) {
      const cx = hoverNaturalPt[0] * scaleX;
      const cy = hoverNaturalPt[1] * scaleY;
      const dispRadius = Math.max(2, (brushSize / 2) * scaleX);

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, dispRadius, 0, Math.PI * 2);
      ctx.strokeStyle = furnitureTool === "brush" ? "#38bdf8" : "#fb7185";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }
  }, [
    corners,
    displaySize,
    naturalSize,
    activeHandle,
    hoverHandle,
    stageMode,
    furnitureTool,
    maskVersion,
    boxDragStart,
    boxDragCurrent,
    hoverNaturalPt,
    brushSize,
  ]);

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

  const paintStrokeSegment = (fromPt: CornerTuple, toPt: CornerTuple, erase: boolean) => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
    ctx.strokeStyle = MASK_FILL_COLOR;
    ctx.fillStyle = MASK_FILL_COLOR;
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.beginPath();
    ctx.moveTo(fromPt[0], fromPt[1]);
    ctx.lineTo(toPt[0], toPt[1]);
    ctx.stroke();

    if (fromPt[0] === toPt[0] && fromPt[1] === toPt[1]) {
      ctx.beginPath();
      ctx.arc(toPt[0], toPt[1], brushSize / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    setMaskVersion((v) => v + 1);
  };

  const mergeGrabCutMaskBlob = async (maskBlob: Blob) => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;

    const url = URL.createObjectURL(maskBlob);
    try {
      const loadedImg = await new Promise<HTMLImageElement>((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error("Failed to decode auto-selection mask."));
        im.src = url;
      });

      const scratch = document.createElement("canvas");
      scratch.width = maskCanvas.width;
      scratch.height = maskCanvas.height;
      const sCtx = scratch.getContext("2d");
      if (!sCtx) return;

      sCtx.drawImage(loadedImg, 0, 0, scratch.width, scratch.height);
      const imgData = sCtx.getImageData(0, 0, scratch.width, scratch.height);
      const px = imgData.data;

      // Convert white pixels (255) into solid teal-blue mask pixels, black -> transparent
      for (let i = 0; i < px.length; i += 4) {
        if (px[i] > 127) {
          px[i] = 14;
          px[i + 1] = 165;
          px[i + 2] = 233;
          px[i + 3] = 255;
        } else {
          px[i + 3] = 0;
        }
      }
      sCtx.putImageData(imgData, 0, 0);

      pushUndoSnapshot();
      ctx.save();
      ctx.globalCompositeOperation = "source-over";
      ctx.drawImage(scratch, 0, 0);
      ctx.restore();

      setMaskVersion((v) => v + 1);
      syncMaskExport();
    } finally {
      URL.revokeObjectURL(url);
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isAutoSelecting) return;

    if (stageMode === "corners") {
      const hit = findHitHandle(e.clientX, e.clientY);
      if (hit === null) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      setActiveHandle(hit);
      return;
    }

    const pt = clientToNatural(e.clientX, e.clientY);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);

    if (furnitureTool === "magic-box") {
      setBoxDragStart(pt);
      setBoxDragCurrent(pt);
    } else {
      pushUndoSnapshot();
      setIsBrushing(true);
      lastStrokePtRef.current = pt;
      paintStrokeSegment(pt, pt, furnitureTool === "eraser");
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = clientToNatural(e.clientX, e.clientY);
    setHoverNaturalPt(pt);

    if (stageMode === "corners") {
      if (activeHandle !== null && corners && pt) {
        const updated = corners.map((c, idx) =>
          idx === activeHandle ? pt : c
        ) as FloorCorners;
        onCornersChange(updated);
        return;
      }
      setHoverHandle(findHitHandle(e.clientX, e.clientY));
      return;
    }

    if (furnitureTool === "magic-box" && boxDragStart && pt) {
      setBoxDragCurrent(pt);
      return;
    }

    if (isBrushing && pt && lastStrokePtRef.current) {
      paintStrokeSegment(lastStrokePtRef.current, pt, furnitureTool === "eraser");
      lastStrokePtRef.current = pt;
    }
  };

  const handlePointerUp = async (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }

    if (stageMode === "corners") {
      if (activeHandle !== null) setActiveHandle(null);
      return;
    }

    if (furnitureTool === "magic-box" && boxDragStart && boxDragCurrent) {
      const x1 = Math.min(boxDragStart[0], boxDragCurrent[0]);
      const y1 = Math.min(boxDragStart[1], boxDragCurrent[1]);
      const x2 = Math.max(boxDragStart[0], boxDragCurrent[0]);
      const y2 = Math.max(boxDragStart[1], boxDragCurrent[1]);
      setBoxDragStart(null);
      setBoxDragCurrent(null);

      if (x2 - x1 >= 10 && y2 - y1 >= 10 && onAutoSelectFurniture) {
        setIsAutoSelecting(true);
        try {
          const maskBlob = await onAutoSelectFurniture([x1, y1, x2, y2]);
          await mergeGrabCutMaskBlob(maskBlob);
        } catch {
          // Error is surfaced by parent handler
        } finally {
          setIsAutoSelecting(false);
        }
      }
      return;
    }

    if (isBrushing) {
      setIsBrushing(false);
      lastStrokePtRef.current = null;
      syncMaskExport();
    }
  };

  const handleUndo = () => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas || undoStackRef.current.length === 0) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;

    const prev = undoStackRef.current[undoStackRef.current.length - 1];
    undoStackRef.current = undoStackRef.current.slice(0, -1);
    setUndoCount(undoStackRef.current.length);
    ctx.putImageData(prev, 0, 0);
    setMaskVersion((v) => v + 1);
    syncMaskExport();
  };

  const handleClearMask = () => {
    const maskCanvas = maskCanvasRef.current;
    if (!maskCanvas) return;
    const ctx = maskCanvas.getContext("2d");
    if (!ctx) return;
    pushUndoSnapshot();
    ctx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    setMaskVersion((v) => v + 1);
    syncMaskExport();
  };

  const handleResetCorners = () => {
    if (!naturalSize) return;
    onCornersChange(getDefaultFloorCorners(naturalSize.width, naturalSize.height));
  };

  const cursorClass =
    stageMode === "corners"
      ? activeHandle !== null
        ? "cursor-grabbing"
        : hoverHandle !== null
          ? "cursor-grab"
          : "cursor-crosshair"
      : furnitureTool === "magic-box"
        ? "cursor-crosshair"
        : "cursor-none";

  return (
    <div className="flex flex-col gap-3">
      {/* Step Switcher: 1. Floor Corners vs 2. Keep Furniture on Top */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 p-2">
        <div className="inline-flex rounded-lg bg-slate-900 p-1">
          <button
            type="button"
            onClick={() => setStageMode("corners")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${stageMode === "corners"
                ? "bg-cyan-500 text-slate-950 shadow-sm"
                : "text-slate-400 hover:text-white"
              }`}
          >
            <PencilRuler className="h-3.5 w-3.5" />
            1. Floor Corners
          </button>
          <button
            type="button"
            onClick={() => setStageMode("furniture")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${stageMode === "furniture"
                ? "bg-emerald-500 text-slate-950 shadow-sm"
                : "text-slate-400 hover:text-white"
              }`}
          >
            <BoxSelect className="h-3.5 w-3.5" />
            2. Keep Furniture on Top
            {hasMask && (
              <span className="ml-1 rounded-full bg-slate-950/30 px-1.5 py-0.5 text-[10px]">
                Active
              </span>
            )}
          </button>
        </div>

        {naturalSize && (
          <span className="font-mono text-[11px] text-slate-500">
            Source: {naturalSize.width} × {naturalSize.height} px
          </span>
        )}
      </div>

      {/* Contextual Mode Controls & Guide */}
      {stageMode === "corners" ? (
        <div className="flex flex-col gap-2.5 rounded-xl border border-cyan-500/25 bg-cyan-500/5 px-3.5 py-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="flex items-start gap-2 text-xs text-cyan-100">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
              <span>
                Place the 4 corners at the room&apos;s wall edges—even behind sofas or
                tables. Tiles will automatically go underneath!
              </span>
            </p>
            {naturalSize && (
              <button
                type="button"
                onClick={handleResetCorners}
                className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-cyan-500/60 hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset Corners
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400">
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
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/25 bg-emerald-500/5 px-3.5 py-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setFurnitureTool("magic-box")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${furnitureTool === "magic-box"
                  ? "bg-emerald-500 text-slate-950"
                  : "border border-slate-700 bg-slate-900 text-slate-300 hover:text-white"
                }`}
            >
              <BoxSelect className="h-3.5 w-3.5" />
              Magic Box Select
            </button>
            <button
              type="button"
              onClick={() => setFurnitureTool("brush")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${furnitureTool === "brush"
                  ? "bg-cyan-500 text-slate-950"
                  : "border border-slate-700 bg-slate-900 text-slate-300 hover:text-white"
                }`}
            >
              <Paintbrush className="h-3.5 w-3.5" />
              Brush
            </button>
            <button
              type="button"
              onClick={() => setFurnitureTool("eraser")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${furnitureTool === "eraser"
                  ? "bg-rose-500 text-white"
                  : "border border-slate-700 bg-slate-900 text-slate-300 hover:text-white"
                }`}
            >
              <Eraser className="h-3.5 w-3.5" />
              Eraser
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {furnitureTool !== "magic-box" && (
              <div className="flex items-center gap-2 text-xs">
                <span className="text-slate-400">Size</span>
                <input
                  type="range"
                  min={6}
                  max={80}
                  step={2}
                  value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                  aria-label="Brush size"
                  className="h-1.5 w-24 cursor-pointer rounded-lg bg-slate-800"
                />
                <span className="w-10 font-mono text-[11px] text-cyan-300">
                  {brushSize}px
                </span>
              </div>
            )}

            <button
              type="button"
              onClick={handleUndo}
              disabled={undoCount === 0}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Undo2 className="h-3.5 w-3.5" />
              Undo
            </button>
            <button
              type="button"
              onClick={handleClearMask}
              disabled={!hasMask}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-rose-300 transition hover:border-rose-500/50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
          </div>

          <p className="w-full text-[11px] text-emerald-200/80">
            {furnitureTool === "magic-box"
              ? "Drag a rectangle around any sofa, chair, or table to auto-detect its silhouette."
              : furnitureTool === "brush"
                ? "Paint over thin table legs or missed edges to keep them above the new tiles."
                : "Erase accidental mask strokes so tiles show through."}
          </p>
        </div>
      )}

      {/* Interactive HTML5 Canvas Stage */}
      <div
        ref={containerRef}
        className="relative flex min-h-[320px] w-full items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70 p-2"
      >
        {isAutoSelecting && (
          <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 rounded-xl bg-slate-950/70 backdrop-blur-xs">
            <Loader2 className="h-7 w-7 animate-spin text-emerald-400" />
            <p className="text-xs font-medium text-emerald-200">
              Separating furniture silhouette with GrabCut...
            </p>
          </div>
        )}

        {imageUrl ? (
          <canvas
            ref={canvasRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            onPointerLeave={() => setHoverNaturalPt(null)}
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
