import React, { useRef, useState } from "react";
import { MoveHorizontal } from "lucide-react";

export interface CompareSliderProps {
  leftUrl: string;
  rightUrl: string;
  leftLabel?: string;
  rightLabel?: string;
  leftSubLabel?: string;
  rightSubLabel?: string;
  initialPosition?: number;
}

/**
 * Interactive vertical split-screen comparison slider supporting mouse & touch dragging.
 * Left side reveals `leftUrl` from 0%..position%; right side reveals `rightUrl`.
 */
export const CompareSlider: React.FC<CompareSliderProps> = ({
  leftUrl,
  rightUrl,
  leftLabel = "Original",
  rightLabel = "New Floor",
  leftSubLabel,
  rightSubLabel,
  initialPosition = 50,
}) => {
  const [position, setPosition] = useState<number>(initialPosition);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const updateFromClientX = (clientX: number) => {
    const stage = stageRef.current;
    if (!stage) return;
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setPosition(Math.round(pct * 10) / 10);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isDragging) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      setIsDragging(false);
    }
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-center rounded-xl border border-slate-800 bg-slate-950/60 p-2">
        {/* Shrink-wrap stage to the exact rendered image bounds for accurate 0-100% wipe */}
        <div
          ref={stageRef}
          role="slider"
          tabIndex={0}
          aria-label={`Comparison slider between ${leftLabel} and ${rightLabel}`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(position)}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") setPosition((p) => Math.max(0, p - 2));
            if (e.key === "ArrowRight") setPosition((p) => Math.min(100, p + 2));
          }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="relative inline-block max-w-full cursor-ew-resize touch-none select-none overflow-hidden rounded-lg focus:outline-none focus:ring-2 focus:ring-cyan-500/60"
        >
          {/* Base layer (Right side): New Floor / Tile B */}
          <img
            src={rightUrl}
            alt={rightLabel}
            draggable={false}
            className="block max-h-[560px] w-auto max-w-full object-contain"
          />

          {/* Clipped overlay (Left side): Original / Tile A */}
          <div
            className="pointer-events-none absolute inset-0 overflow-hidden"
            style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
          >
            <img
              src={leftUrl}
              alt={leftLabel}
              draggable={false}
              className="block h-full w-full object-contain"
            />
          </div>

          {/* Left badge */}
          <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-1.5 rounded-md bg-slate-950/85 px-2.5 py-1 text-xs font-semibold text-slate-100 shadow ring-1 ring-white/15 backdrop-blur-sm">
            <span>{leftLabel}</span>
            {leftSubLabel && (
              <span className="font-normal text-slate-400">· {leftSubLabel}</span>
            )}
          </div>

          {/* Right badge */}
          <div className="pointer-events-none absolute right-3 top-3 flex items-center gap-1.5 rounded-md bg-cyan-950/90 px-2.5 py-1 text-xs font-semibold text-cyan-200 shadow ring-1 ring-cyan-400/35 backdrop-blur-sm">
            <span>{rightLabel}</span>
            {rightSubLabel && (
              <span className="font-normal text-cyan-300/80">· {rightSubLabel}</span>
            )}
          </div>

          {/* Vertical divider + draggable handle */}
          <div
            className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_10px_rgba(0,0,0,0.85)]"
            style={{ left: `${position}%` }}
          >
            <div
              className={`absolute left-1/2 top-1/2 flex h-10 w-10 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-cyan-500 text-slate-950 shadow-xl transition-transform ${
                isDragging ? "scale-110" : ""
              }`}
            >
              <MoveHorizontal className="h-4 w-4" />
            </div>
          </div>
        </div>
      </div>

      {/* Accessible scrub bar */}
      <div className="flex items-center gap-3 px-1">
        <span className="text-xs font-medium text-slate-300">{leftLabel}</span>
        <input
          type="range"
          min={0}
          max={100}
          step={0.5}
          value={position}
          onChange={(e) => setPosition(Number(e.target.value))}
          aria-label={`Wipe position between ${leftLabel} and ${rightLabel}`}
          className="h-1.5 flex-1 cursor-pointer rounded-lg bg-slate-800"
        />
        <span className="w-11 text-right font-mono text-[11px] text-slate-400">
          {Math.round(position)}%
        </span>
        <span className="text-xs font-medium text-cyan-300">{rightLabel}</span>
      </div>
    </div>
  );
};

export default CompareSlider;
