import type { Detection } from "../api/types";
import { classColor } from "./palette";

/** Draw detections onto `canvas`, which overlays media displayed at `canvas`'s CSS size; boxes are in source pixels. */
export function drawDetections(canvas: HTMLCanvasElement, dets: Detection[], srcW: number, srcH: number) {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(r.width * dpr) || canvas.height !== Math.round(r.height * dpr)) {
    canvas.width = Math.round(r.width * dpr);
    canvas.height = Math.round(r.height * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, r.width, r.height);
  // object-fit: contain - work out where the media actually sits inside the element.
  const s = Math.min(r.width / srcW, r.height / srcH);
  const ox = (r.width - srcW * s) / 2;
  const oy = (r.height - srcH * s) / 2;
  ctx.font = "600 12px Inter, system-ui, sans-serif";
  ctx.textBaseline = "top";
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.bbox;
    const x = ox + x1 * s, y = oy + y1 * s, w = (x2 - x1) * s, h = (y2 - y1) * s;
    const color = classColor(d.c);
    ctx.lineWidth = 2;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, w, h);
    const label = `${d.class_name} ${(d.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width + 8;
    const ly = y >= 18 ? y - 18 : y;
    ctx.fillStyle = color;
    ctx.fillRect(x - 1, ly, tw, 18);
    ctx.fillStyle = "#111";  // dark text clears 4.5:1 on every categorical slot; white does not on aqua/yellow
    ctx.fillText(label, x + 3, ly + 3);
  }
}
