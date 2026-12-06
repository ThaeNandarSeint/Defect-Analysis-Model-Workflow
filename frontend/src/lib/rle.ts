/** COCO uncompressed RLE (column-major, starts with a zero-run) -> tinted RGBA data URL for an SVG <image>. */
export interface Rle { size: [number, number]; counts: number[] }

const cache = new Map<string, string>();

function hexToRgb(hex: string): [number, number, number] {
  const v = parseInt(hex.replace("#", ""), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export function rleToDataUrl(key: string, rle: Rle, color: string, alpha = 110): string {
  const ck = `${key}:${color}:${rle.counts.length}`;
  const hit = cache.get(ck);
  if (hit) return hit;
  const [h, w] = rle.size;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  const [r, g, b] = hexToRgb(color);
  let pos = 0;
  rle.counts.forEach((run, i) => {
    if (i % 2 === 1) {
      for (let k = pos; k < pos + run; k++) {
        // column-major index k -> (x = k / h, y = k % h)
        const x = Math.floor(k / h), y = k % h;
        const o = (y * w + x) * 4;
        img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = alpha;
      }
    }
    pos += run;
  });
  ctx.putImageData(img, 0, 0);
  const url = canvas.toDataURL("image/png");
  if (cache.size > 300) cache.clear();
  cache.set(ck, url);
  return url;
}
