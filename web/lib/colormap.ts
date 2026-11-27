// Small perceptual colormaps (control points, linearly interpolated) for heatmap overlays.
type Stop = [number, number, number];

const MAPS: Record<string, Stop[]> = {
  inferno: [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]],
  viridis: [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]],
  turbo: [[48, 18, 59], [70, 107, 227], [41, 187, 236], [49, 242, 153], [163, 253, 61], [237, 208, 58], [251, 128, 34], [208, 47, 5], [122, 4, 3]],
  magma: [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]],
};
export const COLORMAPS = Object.keys(MAPS);

export function colorAt(name: string, t: number): Stop {
  const s = MAPS[name] ?? MAPS.inferno;
  const x = Math.min(1, Math.max(0, t)) * (s.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  const a = s[i];
  const b = s[Math.min(i + 1, s.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function gradientCss(name: string): string {
  const stops = Array.from({ length: 8 }, (_, k) => {
    const [r, g, b] = colorAt(name, k / 7);
    return `rgb(${r | 0},${g | 0},${b | 0}) ${((k / 7) * 100).toFixed(0)}%`;
  });
  return `linear-gradient(90deg, ${stops.join(",")})`;
}

/** Paint a G×G map onto a canvas of size G×G (CSS scales it smoothly). Low values fade out. */
export function paintHeat(cv: HTMLCanvasElement, map: number[][], cmap: string, opacity: number, mask?: boolean[][]) {
  const G = map.length;
  cv.width = G;
  cv.height = G;
  const ctx = cv.getContext("2d")!;
  const img = ctx.createImageData(G, G);
  let lo = Infinity;
  let hi = -Infinity;
  for (const row of map) for (const v of row) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const rng = hi - lo || 1;
  for (let r = 0; r < G; r++)
    for (let c = 0; c < G; c++) {
      const t = (map[r][c] - lo) / rng;
      const [R, Gc, B] = colorAt(cmap, t);
      const k = 4 * (r * G + c);
      img.data[k] = R;
      img.data[k + 1] = Gc;
      img.data[k + 2] = B;
      img.data[k + 3] = mask?.[r]?.[c] ? 0 : Math.round(255 * opacity * (0.12 + 0.88 * t));
    }
  ctx.putImageData(img, 0, 0);
}

export function hexToRgb(h: string): Stop {
  return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
}

/** Categorical tissue map (class index per cell) at G×G. */
export function paintTissue(cv: HTMLCanvasElement, tmap: number[][], colors: string[], opacity: number) {
  const G = tmap.length;
  cv.width = G;
  cv.height = G;
  const ctx = cv.getContext("2d")!;
  const img = ctx.createImageData(G, G);
  for (let r = 0; r < G; r++)
    for (let c = 0; c < G; c++) {
      const [R, Gc, B] = hexToRgb(colors[tmap[r][c]] ?? "#888888");
      const k = 4 * (r * G + c);
      img.data.set([R, Gc, B, Math.round(255 * opacity)], k);
    }
  ctx.putImageData(img, 0, 0);
}

/** Region boundaries (and optional highlighted cells) drawn at high resolution. */
export function paintBoundaries(
  cv: HTMLCanvasElement,
  tmap: number[][] | null,
  highlight: [number, number][] | null,
  selected: [number, number] | null,
  marks: { r: number; c: number; kind: string }[] = [],
) {
  const G = (tmap ?? []).length || 16;
  const S = 32;
  cv.width = G * S;
  cv.height = G * S;
  const ctx = cv.getContext("2d")!;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (tmap) {
    ctx.strokeStyle = "rgba(94,234,212,0.95)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (let r = 0; r < G; r++)
      for (let c = 0; c < G; c++) {
        if (c + 1 < G && tmap[r][c] !== tmap[r][c + 1]) { ctx.moveTo((c + 1) * S, r * S); ctx.lineTo((c + 1) * S, (r + 1) * S); }
        if (r + 1 < G && tmap[r][c] !== tmap[r + 1][c]) { ctx.moveTo(c * S, (r + 1) * S); ctx.lineTo((c + 1) * S, (r + 1) * S); }
      }
    ctx.stroke();
  }
  if (highlight) {
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 5;
    ctx.setLineDash([8, 5]);
    for (const [r, c] of highlight) ctx.strokeRect(c * S + 3, r * S + 3, S - 6, S - 6);
    ctx.setLineDash([]);
  }
  const markColor: Record<string, string> = { correct: "#3DDC97", wrong: "#FF7A66", missed: "#F7C04A" };
  for (const m of marks) {
    ctx.fillStyle = markColor[m.kind] ?? "#fff";
    ctx.beginPath();
    ctx.arc(m.c * S + S / 2, m.r * S + S / 2, S / 5, 0, Math.PI * 2);
    ctx.fill();
  }
  if (selected) {
    ctx.strokeStyle = "#2DD4BF";
    ctx.lineWidth = 4;
    ctx.strokeRect(selected[1] * S + 2, selected[0] * S + 2, S - 4, S - 4);
  }
}
