import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { type Rle, rleToDataUrl } from "../lib/rle";

export type Bbox = [number, number, number, number];
export interface CanvasBox { id: string; bbox: Bbox; color: string; label: string; dimmed?: boolean; dashed?: boolean; mask?: Rle | null }

type Drag =
  | { kind: "move"; id: string; start: [number, number]; orig: Bbox }
  | { kind: "resize"; id: string; handle: string; orig: Bbox }
  | { kind: "draw"; start: [number, number] };

const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"] as const;

function norm([x1, y1, x2, y2]: Bbox): Bbox {
  return [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
}
function clamp(b: Bbox, w: number, h: number): Bbox {
  return [Math.max(0, b[0]), Math.max(0, b[1]), Math.min(w, b[2]), Math.min(h, b[3])];
}

/**
 * Image + SVG overlay in IMAGE pixel space (viewBox = natural size), so stored coordinates are used as-is.
 * Strokes and handles are sized in screen pixels regardless of zoom.
 */
export function BoxCanvas({ src, width, height, boxes, selectedId, onSelect, onCommit, drawColor, onDraw, showMasks = true, height_css = "calc(100vh - 230px)" }: {
  src: string; width: number; height: number; boxes: CanvasBox[]; selectedId: string | null; showMasks?: boolean;
  onSelect: (id: string | null) => void; onCommit: (id: string, b: Bbox) => void;
  drawColor: string | null; onDraw: (b: Bbox) => void; height_css?: string;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [scale, setScale] = useState(1); // screen px per image px
  const [drag, setDrag] = useState<Drag | null>(null);
  const [live, setLive] = useState<Bbox | null>(null);

  useLayoutEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect();
      setScale(Math.min(r.width / width, r.height / height) || 1);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [width, height]);

  const toImage = (e: { clientX: number; clientY: number }): [number, number] => {
    const svg = svgRef.current!;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    return [Math.min(width, Math.max(0, p.x)), Math.min(height, Math.max(0, p.y))];
  };

  // Box for a drag at image point (x, y). Used for both live preview and the final commit, so the
  // committed box is computed from the pointer-up position itself (never from possibly-stale render state).
  const boxAt = (d: Drag, x: number, y: number): Bbox => {
    if (d.kind === "move") {
      const [x1, y1, x2, y2] = d.orig;
      const bw = x2 - x1, bh = y2 - y1;
      const nx = Math.min(width - bw, Math.max(0, x1 + x - d.start[0])), ny = Math.min(height - bh, Math.max(0, y1 + y - d.start[1]));
      return [nx, ny, nx + bw, ny + bh];
    }
    if (d.kind === "resize") {
      let [x1, y1, x2, y2] = d.orig;
      if (d.handle.includes("w")) x1 = x;
      if (d.handle.includes("e")) x2 = x;
      if (d.handle.includes("n")) y1 = y;
      if (d.handle.includes("s")) y2 = y;
      return clamp(norm([x1, y1, x2, y2]), width, height);
    }
    return norm([d.start[0], d.start[1], x, y]);
  };

  useEffect(() => {
    if (!drag) return;
    const move = (e: PointerEvent) => setLive(boxAt(drag, ...toImage(e)));
    const up = (e: PointerEvent) => {
      const b = boxAt(drag, ...toImage(e));
      const minPx = 3 / scale;
      const big = b[2] - b[0] > minPx && b[3] - b[1] > minPx;
      const rounded = b.map((v) => Math.round(v * 10) / 10) as Bbox;
      if (drag.kind === "draw") { if (big) onDraw(rounded); }
      else if (big && b.some((v, i) => Math.abs(v - drag.orig[i]) > 0.5)) onCommit(drag.id, rounded);
      setDrag(null);
      setLive(null);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    return () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
  }, [drag, scale, width, height]); // eslint-disable-line react-hooks/exhaustive-deps

  const px = (n: number) => n / scale; // screen px -> image px
  const sel = boxes.find((b) => b.id === selectedId);
  const selBox = drag && drag.kind !== "draw" && live ? live : sel?.bbox;

  return (
    <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet"
      style={{ width: "100%", height: height_css, background: "var(--mantine-color-dark-9)", borderRadius: 8, touchAction: "none",
               cursor: drawColor ? "crosshair" : "default", userSelect: "none" }}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        if (drawColor) { setDrag({ kind: "draw", start: toImage(e) }); return; }
        onSelect(null);
      }}>
      <image href={src} x={0} y={0} width={width} height={height} />
      {showMasks && boxes.map((b) => b.mask && b.mask.size[0] === height && b.mask.size[1] === width && (
        <image key={`m-${b.id}`} href={rleToDataUrl(b.id, b.mask, b.color)} x={0} y={0} width={width} height={height}
          opacity={b.dimmed ? 0.35 : 1} pointerEvents="none" style={{ imageRendering: "pixelated" }} />
      ))}
      {boxes.map((b) => {
        const isSel = b.id === selectedId;
        const [x1, y1, x2, y2] = isSel && selBox ? selBox : b.bbox;
        return (
          <g key={b.id} opacity={b.dimmed && !isSel ? 0.45 : 1}>
            <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill={isSel ? `${b.color}22` : "transparent"} stroke={b.color}
              strokeWidth={isSel ? 3 : 2} vectorEffect="non-scaling-stroke" strokeDasharray={b.dashed ? "6 4" : undefined}
              style={{ cursor: drawColor ? "crosshair" : "move" }}
              onPointerDown={(e) => {
                if (drawColor || e.button !== 0) return;
                e.stopPropagation();
                onSelect(b.id);
                setDrag({ kind: "move", id: b.id, start: toImage(e), orig: b.bbox });
              }} />
            <g transform={`translate(${x1},${Math.max(0, y1 - px(18))}) scale(${1 / scale})`} pointerEvents="none">
              <rect width={b.label.length * 7 + 10} height={18} fill={b.color} rx={3} />
              <text x={5} y={13} fontSize={12} fontFamily="ui-sans-serif, system-ui" fontWeight={600} fill="#111">{b.label}</text>
            </g>
          </g>
        );
      })}
      {selBox && sel && !drawColor && HANDLES.map((h) => {
        const [x1, y1, x2, y2] = selBox;
        const cx = h.includes("w") ? x1 : h.includes("e") ? x2 : (x1 + x2) / 2;
        const cy = h.includes("n") ? y1 : h.includes("s") ? y2 : (y1 + y2) / 2;
        const s = px(9);
        return (
          <rect key={h} x={cx - s / 2} y={cy - s / 2} width={s} height={s} fill="#fff" stroke={sel.color} strokeWidth={1.5}
            vectorEffect="non-scaling-stroke" style={{ cursor: `${h}-resize` }}
            onPointerDown={(e) => { e.stopPropagation(); setDrag({ kind: "resize", id: sel.id, handle: h, orig: sel.bbox }); }} />
        );
      })}
      {drag?.kind === "draw" && live && drawColor && (
        <rect x={live[0]} y={live[1]} width={live[2] - live[0]} height={live[3] - live[1]} fill={`${drawColor}22`} stroke={drawColor}
          strokeWidth={2} vectorEffect="non-scaling-stroke" strokeDasharray="6 4" />
      )}
    </svg>
  );
}
