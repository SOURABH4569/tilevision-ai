export interface TilePreset {
  id: string;
  name: string;
  subtitle: string;
  dataUrl: string;
}

function createCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function generateCalacattaMarbleDataUrl(): string {
  const size = 400;
  const canvas = createCanvas(size, size);
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  const grad = ctx.createLinearGradient(0, 0, size, size);
  grad.addColorStop(0, "#f8f6f2");
  grad.addColorStop(0.5, "#f1ede4");
  grad.addColorStop(1, "#f7f5f0");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Soft cloudy marble patches
  for (let i = 0; i < 18; i++) {
    const x = ((i * 97) % size);
    const y = ((i * 131) % size);
    const r = 60 + (i % 4) * 25;
    const rad = ctx.createRadialGradient(x, y, 4, x, y, r);
    rad.addColorStop(0, "rgba(210, 204, 192, 0.18)");
    rad.addColorStop(1, "rgba(210, 204, 192, 0)");
    ctx.fillStyle = rad;
    ctx.fillRect(0, 0, size, size);
  }

  // Organic grey and warm gold veins
  const veins = [
    { start: [-20, 90], c1: [120, 60], c2: [240, 210], end: [420, 175], color: "rgba(130, 134, 140, 0.42)", width: 3.2 },
    { start: [40, -10], c1: [140, 140], c2: [220, 240], end: [360, 410], color: "rgba(155, 148, 138, 0.34)", width: 2.2 },
    { start: [-10, 290], c1: [140, 250], c2: [260, 340], end: [410, 300], color: "rgba(186, 152, 92, 0.32)", width: 1.8 },
    { start: [180, 10], c1: [240, 90], c2: [290, 130], end: [410, 95], color: "rgba(140, 142, 148, 0.25)", width: 1.4 },
  ];

  for (const v of veins) {
    ctx.beginPath();
    ctx.moveTo(v.start[0], v.start[1]);
    ctx.bezierCurveTo(v.c1[0], v.c1[1], v.c2[0], v.c2[1], v.end[0], v.end[1]);
    ctx.strokeStyle = v.color;
    ctx.lineWidth = v.width;
    ctx.stroke();
  }

  return canvas.toDataURL("image/png");
}

function generateCharcoalSlateDataUrl(): string {
  const size = 400;
  const canvas = createCanvas(size, size);
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  const grad = ctx.createLinearGradient(0, 0, size, size);
  grad.addColorStop(0, "#374151");
  grad.addColorStop(0.5, "#2f3846");
  grad.addColorStop(1, "#3b4454");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Mineral mottling & fine stone grain
  for (let i = 0; i < 420; i++) {
    const x = (i * 73 + (i % 13) * 19) % size;
    const y = (i * 137 + (i % 17) * 23) % size;
    const w = 4 + (i % 12);
    const h = 2 + (i % 7);
    ctx.fillStyle =
      i % 3 === 0
        ? "rgba(255, 255, 255, 0.04)"
        : i % 2 === 0
          ? "rgba(15, 23, 42, 0.14)"
          : "rgba(148, 163, 184, 0.05)";
    ctx.fillRect(x, y, w, h);
  }

  // Subtle cleft striations
  for (let i = 0; i < 12; i++) {
    const y = 24 + i * 32;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.quadraticCurveTo(size * 0.5, y + ((i % 2 === 0 ? 1 : -1) * 12), size, y + 4);
    ctx.strokeStyle = "rgba(17, 24, 39, 0.22)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  return canvas.toDataURL("image/png");
}

function generateTerracottaDataUrl(): string {
  const size = 400;
  const canvas = createCanvas(size, size);
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  const grad = ctx.createRadialGradient(size * 0.45, size * 0.45, 30, size * 0.5, size * 0.5, size * 0.8);
  grad.addColorStop(0, "#cf7653");
  grad.addColorStop(0.65, "#bc6342");
  grad.addColorStop(1, "#a65336");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Warm clay & mineral flecks
  for (let i = 0; i < 360; i++) {
    const x = (i * 89 + (i % 11) * 17) % size;
    const y = (i * 113 + (i % 19) * 13) % size;
    const radius = 1 + (i % 4);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle =
      i % 4 === 0
        ? "rgba(253, 224, 195, 0.12)"
        : "rgba(90, 38, 22, 0.14)";
    ctx.fill();
  }

  return canvas.toDataURL("image/png");
}

export function buildTilePresets(): TilePreset[] {
  return [
    {
      id: "calacatta-marble",
      name: "Calacatta Gold",
      subtitle: "Polished Vein Marble",
      dataUrl: generateCalacattaMarbleDataUrl(),
    },
    {
      id: "charcoal-slate",
      name: "Basalt Slate",
      subtitle: "Matte Charcoal Stone",
      dataUrl: generateCharcoalSlateDataUrl(),
    },
    {
      id: "terracotta-clay",
      name: "Sienna Terracotta",
      subtitle: "Warm Artisan Clay",
      dataUrl: generateTerracottaDataUrl(),
    },
  ];
}

export async function dataUrlToFile(dataUrl: string, filename: string): Promise<File> {
  const response = await fetch(dataUrl);
  const blob = await response.blob();
  return new File([blob], filename, { type: blob.type || "image/png" });
}

export async function generateSampleRoomFile(): Promise<{ file: File; dataUrl: string }> {
  const w = 960;
  const h = 640;
  const canvas = createCanvas(w, h);
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Could not initialize 2D context for sample room.");
  }

  // Back wall
  const wallGrad = ctx.createLinearGradient(0, 0, 0, 355);
  wallGrad.addColorStop(0, "#e2e8f0");
  wallGrad.addColorStop(1, "#cbd5e1");
  ctx.fillStyle = wallGrad;
  ctx.fillRect(0, 0, w, 355);

  // Left and right perspective walls
  ctx.fillStyle = "#cfd8e3";
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(190, 60);
  ctx.lineTo(190, 355);
  ctx.lineTo(0, 560);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "#d8e0ea";
  ctx.beginPath();
  ctx.moveTo(w, 0);
  ctx.lineTo(770, 60);
  ctx.lineTo(770, 355);
  ctx.lineTo(w, 560);
  ctx.closePath();
  ctx.fill();

  // Window with sunlight
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(350, 75, 260, 175);
  ctx.fillStyle = "#bae6fd";
  ctx.fillRect(362, 87, 112, 151);
  ctx.fillRect(486, 87, 112, 151);

  // Baseboards
  ctx.fillStyle = "#f1f5f9";
  ctx.fillRect(190, 340, 580, 16);

  // Existing floor trapezoid
  const floorGrad = ctx.createLinearGradient(0, 355, 0, h);
  floorGrad.addColorStop(0, "#b8a99a");
  floorGrad.addColorStop(1, "#948475");
  ctx.fillStyle = floorGrad;
  ctx.beginPath();
  ctx.moveTo(190, 355);
  ctx.lineTo(770, 355);
  ctx.lineTo(w, 560);
  ctx.lineTo(w, h);
  ctx.lineTo(0, h);
  ctx.lineTo(0, 560);
  ctx.closePath();
  ctx.fill();

  // Sunlight patch on center-left floor
  const sunGrad = ctx.createLinearGradient(320, 360, 560, 620);
  sunGrad.addColorStop(0, "rgba(255, 251, 235, 0.42)");
  sunGrad.addColorStop(1, "rgba(255, 251, 235, 0)");
  ctx.fillStyle = sunGrad;
  ctx.beginPath();
  ctx.moveTo(350, 356);
  ctx.lineTo(610, 356);
  ctx.lineTo(720, 620);
  ctx.lineTo(260, 620);
  ctx.closePath();
  ctx.fill();

  // Soft ambient corner shadow on right floor
  const shadowGrad = ctx.createRadialGradient(780, 520, 20, 780, 520, 260);
  shadowGrad.addColorStop(0, "rgba(15, 23, 42, 0.34)");
  shadowGrad.addColorStop(1, "rgba(15, 23, 42, 0)");
  ctx.fillStyle = shadowGrad;
  ctx.fillRect(0, 355, w, h - 355);

  // Modern sofa resting along back-left wall for Magic Box & under-furniture testing
  ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
  ctx.beginPath();
  ctx.ellipse(475, 438, 175, 18, 0, 0, Math.PI * 2);
  ctx.fill();

  // Sofa legs
  ctx.fillStyle = "#3f2e21";
  ctx.fillRect(322, 412, 10, 22);
  ctx.fillRect(618, 412, 10, 22);

  // Sofa backrest & cushions
  ctx.fillStyle = "#334155";
  ctx.beginPath();
  ctx.roundRect(310, 275, 330, 105, 14);
  ctx.fill();

  ctx.fillStyle = "#475569";
  ctx.beginPath();
  ctx.roundRect(318, 332, 314, 52, 10);
  ctx.fill();

  // Sofa seat cushions & armrests
  ctx.fillStyle = "#64748b";
  ctx.beginPath();
  ctx.roundRect(334, 336, 138, 40, 8);
  ctx.roundRect(478, 336, 138, 40, 8);
  ctx.fill();

  ctx.fillStyle = "#3b495e";
  ctx.beginPath();
  ctx.roundRect(302, 315, 34, 102, 10);
  ctx.roundRect(614, 315, 34, 102, 10);
  ctx.fill();

  // Accent throw pillow
  ctx.fillStyle = "#d97706";
  ctx.beginPath();
  ctx.roundRect(344, 308, 42, 42, 8);
  ctx.fill();

  // Wooden coffee table in foreground
  ctx.fillStyle = "rgba(15, 23, 42, 0.25)";
  ctx.beginPath();
  ctx.ellipse(480, 548, 115, 14, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#5c3d28";
  ctx.fillRect(392, 496, 10, 48);
  ctx.fillRect(558, 496, 10, 48);
  ctx.fillRect(412, 488, 8, 34);
  ctx.fillRect(540, 488, 8, 34);

  ctx.fillStyle = "#8c5e3c";
  ctx.beginPath();
  ctx.roundRect(374, 474, 212, 24, 6);
  ctx.fill();

  const dataUrl = canvas.toDataURL("image/png");
  const file = await dataUrlToFile(dataUrl, "sample-room.png");
  return { file, dataUrl };
}

