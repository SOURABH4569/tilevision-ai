import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowLeftRight,
  Columns2,
  Download,
  Grid2x2,
  ImagePlus,
  Layers,
  Loader2,
  Palette,
  PencilRuler,
  RotateCw,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import { CompareSlider } from "./components/CompareSlider";
import {
  BoundingBox,
  FloorCanvas,
  FloorCorners,
  getDefaultFloorCorners,
} from "./components/FloorCanvas";
import {
  TilePreset,
  buildTilePresets,
  dataUrlToFile,
  generateSampleRoomFile,
} from "./utils/samplePresets";

type LayoutMode = "straight" | "brick" | "diagonal";
type RotationAngle = 0 | 90 | 180 | 270;
type FinishMode = "matte" | "satin" | "glossy";
type ViewMode = "canvas" | "before-after" | "ab-compare" | "preview";
type ActiveTileSlot = "A" | "B";

interface TileSelection {
  presetId: string | null;
  file: File | null;
  previewUrl: string;
  label: string;
}

interface AutoAnalyzeResponse {
  auto_corners: FloorCorners;
  floor_mask_b64: string;
  furniture_mask_b64: string;
  width: number;
  height: number;
}

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const LAYOUT_OPTIONS: { value: LayoutMode; label: string }[] = [
  { value: "straight", label: "Straight" },
  { value: "brick", label: "Brick (50%)" },
  { value: "diagonal", label: "Diagonal (45°)" },
];

const ROTATION_OPTIONS: RotationAngle[] = [0, 90, 180, 270];

const FINISH_OPTIONS: { value: FinishMode; label: string }[] = [
  { value: "matte", label: "Matte" },
  { value: "satin", label: "Satin" },
  { value: "glossy", label: "Glossy" },
];

const GROUT_SWATCHES = ["#E5E7EB", "#9CA3AF", "#6B7280", "#374151", "#D6C7B2"];

function makePresetSelection(preset: TilePreset): TileSelection {
  return {
    presetId: preset.id,
    file: null,
    previewUrl: preset.dataUrl,
    label: preset.name,
  };
}

async function base64PngToFile(b64: string, filename: string): Promise<File> {
  const res = await fetch(`data:image/png;base64,${b64}`);
  const blob = await res.blob();
  return new File([blob], filename, { type: "image/png" });
}

export function App() {
  const tilePresets = useMemo<TilePreset[]>(() => buildTilePresets(), []);

  // Room, AI floor boundary & furniture cutout state
  const [roomFile, setRoomFile] = useState<File | null>(null);
  const [roomUrl, setRoomUrl] = useState<string>("");
  const [corners, setCorners] = useState<FloorCorners | null>(null);
  const [floorMaskFile, setFloorMaskFile] = useState<File | null>(null);
  const [foregroundMaskFile, setForegroundMaskFile] = useState<File | null>(null);
  const [aiMaskB64, setAiMaskB64] = useState<string | null>(null);

  // Tile A (primary) & Tile B (comparison) state
  const [activeSlot, setActiveSlot] = useState<ActiveTileSlot>("A");
  const [tileA, setTileA] = useState<TileSelection>(() =>
    makePresetSelection(tilePresets[0])
  );
  const [tileB, setTileB] = useState<TileSelection>(() =>
    makePresetSelection(tilePresets[1] ?? tilePresets[0])
  );

  // Tiling, grout, finish & lighting parameters
  const [layout, setLayout] = useState<LayoutMode>("straight");
  const [rotation, setRotation] = useState<RotationAngle>(0);
  const [tileScale, setTileScale] = useState<number>(0.45);
  const [groutColor, setGroutColor] = useState<string>("#D1D5DB");
  const [groutThickness, setGroutThickness] = useState<number>(4);
  const [finish, setFinish] = useState<FinishMode>("satin");
  const [shadowIntensity, setShadowIntensity] = useState<number>(0.65);

  // Render output & UI state
  const [viewMode, setViewMode] = useState<ViewMode>("canvas");
  const [renderedUrlA, setRenderedUrlA] = useState<string>("");
  const [renderedUrlB, setRenderedUrlB] = useState<string>("");
  const [isRendering, setIsRendering] = useState<boolean>(false);
  const [renderingLabel, setRenderingLabel] = useState<string>(
    "AI detecting floor, perspective & furniture..."
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (roomUrl.startsWith("blob:")) URL.revokeObjectURL(roomUrl);
    };
  }, [roomUrl]);

  useEffect(() => {
    return () => {
      if (tileA.previewUrl.startsWith("blob:")) URL.revokeObjectURL(tileA.previewUrl);
    };
  }, [tileA.previewUrl]);

  useEffect(() => {
    return () => {
      if (tileB.previewUrl.startsWith("blob:")) URL.revokeObjectURL(tileB.previewUrl);
    };
  }, [tileB.previewUrl]);

  useEffect(() => {
    return () => {
      if (renderedUrlA.startsWith("blob:")) URL.revokeObjectURL(renderedUrlA);
    };
  }, [renderedUrlA]);

  useEffect(() => {
    return () => {
      if (renderedUrlB.startsWith("blob:")) URL.revokeObjectURL(renderedUrlB);
    };
  }, [renderedUrlB]);

  const activeTile = activeSlot === "A" ? tileA : tileB;
  const setActiveTile = activeSlot === "A" ? setTileA : setTileB;

  const resolveTileFile = useCallback(
    async (selection: TileSelection): Promise<File> => {
      if (selection.file) return selection.file;
      const preset = tilePresets.find((p) => p.id === selection.presetId);
      if (!preset) {
        throw new Error("Please select or upload a tile texture.");
      }
      return dataUrlToFile(preset.dataUrl, `${preset.id}.png`);
    },
    [tilePresets]
  );

  const renderSingleFloor = useCallback(
    async (
      targetRoomFile: File,
      targetTileFile: File,
      targetCorners: FloorCorners,
      targetFloorMask: File | null,
      targetFgMaskFile: File | null
    ): Promise<string> => {
      const formData = new FormData();
      formData.append("room_image", targetRoomFile);
      formData.append("tile_image", targetTileFile);
      formData.append("corners", JSON.stringify(targetCorners));
      formData.append("layout", layout);
      formData.append("rotation", String(rotation));
      formData.append("grout_color", groutColor);
      formData.append("grout_thickness", String(groutThickness));
      formData.append("tile_scale", String(tileScale));
      formData.append("shadow_intensity", String(shadowIntensity));
      formData.append("finish", finish);
      if (targetFloorMask) {
        formData.append("floor_mask", targetFloorMask);
      }
      if (targetFgMaskFile) {
        formData.append("foreground_mask", targetFgMaskFile);
      }

      const response = await fetch(`${API_BASE_URL}/api/v1/render-floor`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let message = `Rendering failed (HTTP ${response.status}).`;
        try {
          const payload = (await response.json()) as { detail?: string };
          if (payload.detail) message = payload.detail;
        } catch {
          // Keep status-based fallback message
        }
        throw new Error(message);
      }

      const blob = await response.blob();
      return URL.createObjectURL(blob);
    },
    [finish, groutColor, groutThickness, layout, rotation, shadowIntensity, tileScale]
  );

  // 1-Click Auto-Analyze & Auto-Render pipeline
  const runOneClickAutoPipeline = useCallback(
    async (targetFile: File) => {
      setIsRendering(true);
      setRenderingLabel("Step 1/2: AI detecting wall-safe floor & furniture...");
      setErrorMsg(null);

      try {
        const analyzeForm = new FormData();
        analyzeForm.append("room_image", targetFile);

        const analyzeRes = await fetch(`${API_BASE_URL}/api/v1/auto-analyze-room`, {
          method: "POST",
          body: analyzeForm,
        });

        if (!analyzeRes.ok) {
          let message = `AI scene detection failed (HTTP ${analyzeRes.status}).`;
          try {
            const payload = (await analyzeRes.json()) as { detail?: string };
            if (payload.detail) message = payload.detail;
          } catch {
            // fallback
          }
          throw new Error(message);
        }

        const analysis = (await analyzeRes.json()) as AutoAnalyzeResponse;
        setCorners(analysis.auto_corners);
        setAiMaskB64(analysis.furniture_mask_b64);

        const [aiFloorFile, fgMaskFile] = await Promise.all([
          base64PngToFile(analysis.floor_mask_b64, "ai_floor_mask.png"),
          base64PngToFile(analysis.furniture_mask_b64, "ai_furniture_mask.png"),
        ]);

        setFloorMaskFile(aiFloorFile);
        setForegroundMaskFile(fgMaskFile);

        setRenderingLabel("Step 2/2: Rendering 3D perspective tiles under furniture...");
        const fileA = await resolveTileFile(tileA);
        const urlA = await renderSingleFloor(
          targetFile,
          fileA,
          analysis.auto_corners,
          aiFloorFile,
          fgMaskFile
        );
        setRenderedUrlA(urlA);
        setViewMode("before-after");
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "AI auto-detection failed. You can still adjust corners manually.";
        setErrorMsg(message);
        setViewMode("canvas");
      } finally {
        setIsRendering(false);
      }
    },
    [renderSingleFloor, resolveTileFile, tileA]
  );

  const handleRoomUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setRoomFile(file);
    setCorners(null);
    setFloorMaskFile(null);
    setForegroundMaskFile(null);
    setAiMaskB64(null);
    setRenderedUrlA("");
    setRenderedUrlB("");
    setRoomUrl(URL.createObjectURL(file));
    void runOneClickAutoPipeline(file);
  };

  const handleLoadSampleRoom = async () => {
    try {
      setErrorMsg(null);
      const { file, dataUrl } = await generateSampleRoomFile();
      setRoomFile(file);
      setCorners(null);
      setFloorMaskFile(null);
      setForegroundMaskFile(null);
      setAiMaskB64(null);
      setRenderedUrlA("");
      setRenderedUrlB("");
      setRoomUrl(dataUrl);
      void runOneClickAutoPipeline(file);
    } catch {
      setErrorMsg("Failed to generate sample room image.");
    }
  };

  const handleTileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setActiveTile({
      presetId: null,
      file,
      previewUrl: URL.createObjectURL(file),
      label: file.name,
    });
  };

  const handleSelectPreset = (preset: TilePreset) => {
    setErrorMsg(null);
    setActiveTile(makePresetSelection(preset));
  };

  const handleNaturalSizeChange = useCallback(
    (size: { width: number; height: number }) => {
      setCorners((prev) => prev ?? getDefaultFloorCorners(size.width, size.height));
    },
    []
  );

  const handleCornersManualChange = (nextCorners: FloorCorners) => {
    setCorners(nextCorners);
    // Clear AI floor clip if user manually drags corners outside detected floor
    setFloorMaskFile(null);
  };

  const handleAutoSelectFurniture = useCallback(
    async (bbox: BoundingBox): Promise<Blob> => {
      if (!roomFile) {
        const msg = "Upload a room image before using Magic Box Select.";
        setErrorMsg(msg);
        throw new Error(msg);
      }

      setErrorMsg(null);
      const formData = new FormData();
      formData.append("room_image", roomFile);
      formData.append("bbox", JSON.stringify(bbox));

      try {
        const response = await fetch(`${API_BASE_URL}/api/v1/auto-select-furniture`, {
          method: "POST",
          body: formData,
        });
        if (!response.ok) {
          let message = `Auto-selection failed (HTTP ${response.status}).`;
          try {
            const payload = (await response.json()) as { detail?: string };
            if (payload.detail) message = payload.detail;
          } catch {
            // fallback
          }
          throw new Error(message);
        }
        return await response.blob();
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Unable to reach furniture segmentation service.";
        setErrorMsg(message);
        throw err;
      }
    },
    [roomFile]
  );

  const handleRenderFloor = async () => {
    if (!roomFile) {
      setErrorMsg("Please upload a room photo or load the sample room first.");
      return;
    }
    if (!corners) {
      setErrorMsg("Please outline the 4 floor corners on the room canvas.");
      return;
    }

    setIsRendering(true);
    setRenderingLabel("Warping tile perspective & blending floor shadows...");
    setErrorMsg(null);

    try {
      const fileA = await resolveTileFile(tileA);
      const urlA = await renderSingleFloor(
        roomFile,
        fileA,
        corners,
        floorMaskFile,
        foregroundMaskFile
      );
      setRenderedUrlA(urlA);
      setViewMode("before-after");
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Unable to reach rendering server at http://localhost:8000.";
      setErrorMsg(message);
    } finally {
      setIsRendering(false);
    }
  };

  const handleCompareAB = async () => {
    if (!roomFile) {
      setErrorMsg("Please upload a room photo or load the sample room first.");
      return;
    }
    if (!corners) {
      setErrorMsg("Please outline the 4 floor corners on the room canvas.");
      return;
    }

    setIsRendering(true);
    setRenderingLabel("Rendering Tile A & Tile B in parallel for side-by-side comparison...");
    setErrorMsg(null);

    try {
      const [fileA, fileB] = await Promise.all([
        resolveTileFile(tileA),
        resolveTileFile(tileB),
      ]);

      const [urlA, urlB] = await Promise.all([
        renderSingleFloor(roomFile, fileA, corners, floorMaskFile, foregroundMaskFile),
        renderSingleFloor(roomFile, fileB, corners, floorMaskFile, foregroundMaskFile),
      ]);

      setRenderedUrlA(urlA);
      setRenderedUrlB(urlB);
      setViewMode("ab-compare");
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Unable to reach rendering server at http://localhost:8000.";
      setErrorMsg(message);
    } finally {
      setIsRendering(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800/80 bg-slate-900/60 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/30">
              <Grid2x2 className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white sm:text-lg">
                TileVision AI
              </h1>
              <p className="text-xs text-slate-400">
                1-Click AI Floor &amp; Under-Furniture Visualizer
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {roomFile && (
              <button
                type="button"
                onClick={() => void runOneClickAutoPipeline(roomFile)}
                disabled={isRendering}
                className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-2 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Wand2 className="h-3.5 w-3.5" />
                1-Click AI Auto-Render
              </button>
            )}
            {renderedUrlA && (
              <a
                href={viewMode === "ab-compare" && renderedUrlB ? renderedUrlB : renderedUrlA}
                download={
                  viewMode === "ab-compare" && renderedUrlB
                    ? "tilevision-tile-b-design.jpg"
                    : "tilevision-floor-design.jpg"
                }
                className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3.5 py-2 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25"
              >
                <Download className="h-4 w-4" />
                Download Design
              </a>
            )}
            <button
              type="button"
              onClick={handleCompareAB}
              disabled={isRendering || !roomFile}
              className="inline-flex items-center gap-2 rounded-lg border border-violet-500/50 bg-violet-500/15 px-3.5 py-2 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <ArrowLeftRight className="h-4 w-4" />
              Compare A vs B
            </button>
            <button
              type="button"
              onClick={handleRenderFloor}
              disabled={isRendering || !roomFile}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 shadow-sm transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRendering ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Processing...
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Apply Tile
                </>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-12">
        {/* Left Sidebar */}
        <aside className="flex flex-col gap-5 lg:col-span-4">
          {/* 1. Room Photo Upload */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                <ImagePlus className="h-4 w-4 text-cyan-400" />
                1. Room Photo (Auto-AI)
              </h2>
              <button
                type="button"
                onClick={handleLoadSampleRoom}
                className="text-xs font-medium text-cyan-400 transition hover:text-cyan-300"
              >
                Load Sample Room
              </button>
            </div>

            <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-slate-700 bg-slate-950/50 px-4 py-4 text-center transition hover:border-cyan-500/60 hover:bg-slate-900">
              <Upload className="h-5 w-5 text-slate-400" />
              <span className="text-xs font-medium text-slate-200">
                {roomFile ? roomFile.name : "Upload room photo for instant AI render"}
              </span>
              <span className="text-[11px] text-slate-500">
                Auto-detects floor, perspective &amp; furniture
              </span>
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={handleRoomUpload}
                className="hidden"
              />
            </label>
          </section>

          {/* 2. Tile A & Tile B Texture Selector */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Layers className="h-4 w-4 text-cyan-400" />
                2. Tile Textures (A &amp; B)
              </h2>
              <label className="cursor-pointer text-xs font-medium text-cyan-400 transition hover:text-cyan-300">
                Upload Tile {activeSlot}
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  onChange={handleTileUpload}
                  className="hidden"
                />
              </label>
            </div>

            <div className="mb-3 grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setActiveSlot("A")}
                className={`flex items-center gap-2.5 rounded-xl border p-2 text-left transition ${
                  activeSlot === "A"
                    ? "border-cyan-400 bg-cyan-500/10 ring-1 ring-cyan-400/40"
                    : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <img
                  src={tileA.previewUrl}
                  alt={tileA.label}
                  className="h-9 w-9 shrink-0 rounded-lg border border-slate-700 object-cover"
                />
                <div className="min-w-0">
                  <span className="block text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                    Tile A (Primary)
                  </span>
                  <span className="block truncate text-xs font-medium text-slate-200">
                    {tileA.label}
                  </span>
                </div>
              </button>

              <button
                type="button"
                onClick={() => setActiveSlot("B")}
                className={`flex items-center gap-2.5 rounded-xl border p-2 text-left transition ${
                  activeSlot === "B"
                    ? "border-violet-400 bg-violet-500/10 ring-1 ring-violet-400/40"
                    : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <img
                  src={tileB.previewUrl}
                  alt={tileB.label}
                  className="h-9 w-9 shrink-0 rounded-lg border border-slate-700 object-cover"
                />
                <div className="min-w-0">
                  <span className="block text-[10px] font-semibold uppercase tracking-wider text-violet-300">
                    Tile B (Compare)
                  </span>
                  <span className="block truncate text-xs font-medium text-slate-200">
                    {tileB.label}
                  </span>
                </div>
              </button>
            </div>

            <p className="mb-2 text-[11px] text-slate-400">
              Select preset or upload custom image for{" "}
              <span className="font-semibold text-slate-200">Tile {activeSlot}</span>:
            </p>
            <div className="grid grid-cols-3 gap-2.5">
              {tilePresets.map((preset) => {
                const isSelected = activeTile.presetId === preset.id;
                const activeBorder =
                  activeSlot === "A"
                    ? "border-cyan-400 bg-cyan-500/10 ring-1 ring-cyan-400/40"
                    : "border-violet-400 bg-violet-500/10 ring-1 ring-violet-400/40";
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => handleSelectPreset(preset)}
                    className={`group flex flex-col overflow-hidden rounded-xl border text-left transition ${
                      isSelected
                        ? activeBorder
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-600"
                    }`}
                  >
                    <img
                      src={preset.dataUrl}
                      alt={preset.name}
                      className="h-14 w-full object-cover"
                    />
                    <div className="p-2">
                      <p className="truncate text-[11px] font-semibold text-slate-200">
                        {preset.name}
                      </p>
                      <p className="truncate text-[10px] text-slate-500">
                        {preset.subtitle}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>

          {/* 3. Pattern & Realism Controls */}
          <section className="flex flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
              <SlidersHorizontal className="h-4 w-4 text-cyan-400" />
              3. Pattern &amp; Realism Controls
            </h2>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Layout Pattern
              </label>
              <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-slate-950/70 p-1">
                {LAYOUT_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setLayout(opt.value)}
                    className={`rounded-lg px-2 py-1.5 text-xs font-medium transition ${
                      layout === opt.value
                        ? "bg-cyan-500 text-slate-950 shadow-sm"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
                <RotateCw className="h-3.5 w-3.5 text-slate-400" />
                Tile Rotation
              </label>
              <div className="grid grid-cols-4 gap-1.5 rounded-xl bg-slate-950/70 p-1">
                {ROTATION_OPTIONS.map((deg) => (
                  <button
                    key={deg}
                    type="button"
                    onClick={() => setRotation(deg)}
                    className={`rounded-lg px-2 py-1.5 text-xs font-medium transition ${
                      rotation === deg
                        ? "bg-cyan-500 text-slate-950 shadow-sm"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {deg}°
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label htmlFor="tile-scale" className="font-medium text-slate-300">
                  Tile Scale
                </label>
                <span className="font-mono text-cyan-300">{tileScale.toFixed(2)}×</span>
              </div>
              <input
                id="tile-scale"
                type="range"
                min={0.2}
                max={3.0}
                step={0.05}
                value={tileScale}
                onChange={(e) => setTileScale(Number(e.target.value))}
                className="h-1.5 w-full cursor-pointer rounded-lg bg-slate-800"
              />
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label
                  htmlFor="grout-color"
                  className="flex items-center gap-1.5 font-medium text-slate-300"
                >
                  <Palette className="h-3.5 w-3.5 text-slate-400" />
                  Grout Color
                </label>
                <span className="font-mono text-slate-400">
                  {groutColor.toUpperCase()}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <input
                  id="grout-color"
                  type="color"
                  value={groutColor}
                  onChange={(e) => setGroutColor(e.target.value)}
                  className="h-8 w-11 cursor-pointer rounded-md border border-slate-700 bg-slate-950 p-0.5"
                />
                <div className="flex flex-1 items-center justify-end gap-1.5">
                  {GROUT_SWATCHES.map((swatch) => (
                    <button
                      key={swatch}
                      type="button"
                      onClick={() => setGroutColor(swatch)}
                      aria-label={`Select grout color ${swatch}`}
                      className={`h-6 w-6 rounded-full border transition ${
                        groutColor.toUpperCase() === swatch
                          ? "scale-110 border-cyan-400 ring-2 ring-cyan-400/40"
                          : "border-slate-700 hover:scale-105"
                      }`}
                      style={{ backgroundColor: swatch }}
                    />
                  ))}
                </div>
              </div>
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label htmlFor="grout-thickness" className="font-medium text-slate-300">
                  Grout Thickness
                </label>
                <span className="font-mono text-cyan-300">{groutThickness} px</span>
              </div>
              <input
                id="grout-thickness"
                type="range"
                min={0}
                max={15}
                step={1}
                value={groutThickness}
                onChange={(e) => setGroutThickness(Number(e.target.value))}
                className="h-1.5 w-full cursor-pointer rounded-lg bg-slate-800"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Surface Finish
              </label>
              <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-slate-950/70 p-1">
                {FINISH_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setFinish(opt.value)}
                    className={`rounded-lg px-2 py-1.5 text-xs font-medium transition ${
                      finish === opt.value
                        ? "bg-cyan-500 text-slate-950 shadow-sm"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <label htmlFor="shadow-realism" className="font-medium text-slate-300">
                  Shadow Realism
                </label>
                <span className="font-mono text-cyan-300">
                  {Math.round(shadowIntensity * 100)}%
                </span>
              </div>
              <input
                id="shadow-realism"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={shadowIntensity}
                onChange={(e) => setShadowIntensity(Number(e.target.value))}
                className="h-1.5 w-full cursor-pointer rounded-lg bg-slate-800"
              />
            </div>
          </section>
        </aside>

        {/* Right Workspace */}
        <section className="flex flex-col gap-4 lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 px-4 py-3">
            <div className="inline-flex flex-wrap rounded-xl bg-slate-950/80 p-1">
              <button
                type="button"
                disabled={!renderedUrlA || !roomUrl}
                onClick={() => setViewMode("before-after")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                  viewMode === "before-after"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Columns2 className="h-3.5 w-3.5 text-cyan-400" />
                Before / After
              </button>

              <button
                type="button"
                disabled={!renderedUrlA || !renderedUrlB}
                onClick={() => setViewMode("ab-compare")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                  viewMode === "ab-compare"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <ArrowLeftRight className="h-3.5 w-3.5 text-violet-400" />
                Tile A vs B
              </button>

              <button
                type="button"
                disabled={!renderedUrlA}
                onClick={() => setViewMode("preview")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                  viewMode === "preview"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
                Final Result
              </button>

              <button
                type="button"
                onClick={() => setViewMode("canvas")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  viewMode === "canvas"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <PencilRuler className="h-3.5 w-3.5 text-amber-400" />
                Fine-Tune Manually (Optional)
              </button>
            </div>

            <p className="text-xs text-slate-400">
              {viewMode === "canvas"
                ? "Optional: tweak AI floor corners or touch up furniture mask"
                : viewMode === "before-after"
                  ? "Drag slider between Original room and AI-rendered New Floor"
                  : viewMode === "ab-compare"
                    ? "Drag slider between Tile A (left) and Tile B (right)"
                    : "Full AI-detected floor with under-furniture realism"}
            </p>
          </div>

          {errorMsg && (
            <div
              role="alert"
              className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs font-medium text-rose-200"
            >
              {errorMsg}
            </div>
          )}

          {/* Main Stage */}
          <div className="relative rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
            {isRendering && (
              <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-3 rounded-2xl bg-slate-950/75 backdrop-blur-sm">
                <Loader2 className="h-9 w-9 animate-spin text-cyan-400" />
                <p className="text-sm font-medium text-white">{renderingLabel}</p>
              </div>
            )}

            <div className={viewMode === "canvas" ? "block" : "hidden"}>
              <FloorCanvas
                imageUrl={roomUrl}
                corners={corners}
                initialMaskB64={aiMaskB64}
                onCornersChange={handleCornersManualChange}
                onNaturalSizeChange={handleNaturalSizeChange}
                onMaskFileChange={setForegroundMaskFile}
                onAutoSelectFurniture={handleAutoSelectFurniture}
              />
            </div>

            {viewMode === "before-after" && renderedUrlA && roomUrl && (
              <div className="flex flex-col gap-3">
                <CompareSlider
                  leftUrl={roomUrl}
                  rightUrl={renderedUrlA}
                  leftLabel="Original"
                  rightLabel="New Floor (AI)"
                  rightSubLabel={tileA.label}
                />
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <button
                    type="button"
                    onClick={() => setViewMode("canvas")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-amber-500/50 hover:text-white"
                  >
                    <PencilRuler className="h-3.5 w-3.5 text-amber-400" />
                    Fine-Tune Corners / Furniture (Optional)
                  </button>
                  <a
                    href={renderedUrlA}
                    download="tilevision-floor-design.jpg"
                    className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
                  >
                    <Download className="h-4 w-4" />
                    Download Design
                  </a>
                </div>
              </div>
            )}

            {viewMode === "ab-compare" && renderedUrlA && renderedUrlB && (
              <div className="flex flex-col gap-3">
                <CompareSlider
                  leftUrl={renderedUrlA}
                  rightUrl={renderedUrlB}
                  leftLabel="Tile A"
                  leftSubLabel={tileA.label}
                  rightLabel="Tile B"
                  rightSubLabel={tileB.label}
                />
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <button
                    type="button"
                    onClick={() => setViewMode("canvas")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-amber-500/50 hover:text-white"
                  >
                    <PencilRuler className="h-3.5 w-3.5 text-amber-400" />
                    Fine-Tune Corners / Furniture (Optional)
                  </button>
                  <div className="flex flex-wrap items-center gap-2">
                    <a
                      href={renderedUrlA}
                      download="tilevision-tile-a-design.jpg"
                      className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Download Tile A
                    </a>
                    <a
                      href={renderedUrlB}
                      download="tilevision-tile-b-design.jpg"
                      className="inline-flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-1.5 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Download Tile B
                    </a>
                  </div>
                </div>
              </div>
            )}

            {viewMode === "preview" && renderedUrlA && (
              <div className="flex flex-col gap-3">
                <div className="flex max-h-[560px] items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-950/60">
                  <img
                    src={renderedUrlA}
                    alt="Rendered tiled floor preview"
                    className="max-h-[560px] w-full object-contain"
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <button
                    type="button"
                    onClick={() => setViewMode("canvas")}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-amber-500/50 hover:text-white"
                  >
                    <PencilRuler className="h-3.5 w-3.5 text-amber-400" />
                    Fine-Tune Corners / Furniture (Optional)
                  </button>
                  <a
                    href={renderedUrlA}
                    download="tilevision-floor-design.jpg"
                    className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
                  >
                    <Download className="h-4 w-4" />
                    Download Design
                  </a>
                </div>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;