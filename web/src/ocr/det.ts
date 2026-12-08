import * as ort from 'onnxruntime-web';
import { resizeRgba, rgbaToChwFloat, type RgbaImage } from './image';

export type Quad = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

export interface DetConfig {
  limitSideLen?: number;
  thresh?: number;
  boxThresh?: number;
  unclipRatio?: number;
  maxCandidates?: number;
  dropMarkFragments?: boolean;
}

/**
 * Pure TypeScript DBNet text detector matching `aksonocr_lite/det.py` (`PP-OCRv6_medium_det`).
 * Includes connected-component extraction, Andrew's Monotone Chain convex hull,
 * rotating-calipers minimum-area bounding rectangle, mathematically exact rectangle unclip,
 * and Thai floating-diacritic absorption with dense-line ink-span guard.
 */
export async function detectTextLines(
  session: ort.InferenceSession,
  img: RgbaImage,
  cfg: DetConfig = {},
): Promise<Quad[]> {
  const limitSideLen = cfg.limitSideLen ?? 1280;
  const thresh = cfg.thresh ?? 0.3;
  const boxThresh = cfg.boxThresh ?? 0.3;
  const unclipRatio = cfg.unclipRatio ?? 2.0;
  const maxCandidates = cfg.maxCandidates ?? 3000;
  const doDropMarks = cfg.dropMarkFragments ?? true;

  let src = img;
  const origW = img.width;
  const origH = img.height;

  if (origH + origW < 64) {
    const pw = Math.max(32, origW);
    const ph = Math.max(32, origH);
    const pad = new Uint8ClampedArray(pw * ph * 4);
    for (let y = 0; y < origH; y++) {
      pad.set(img.data.subarray(y * origW * 4, (y + 1) * origW * 4), y * pw * 4);
    }
    src = { data: pad, width: pw, height: ph };
  }

  // DetResizeForTest (limit_type = "max")
  const maxDim = Math.max(src.width, src.height);
  const ratio = maxDim > limitSideLen ? limitSideLen / maxDim : 1.0;
  let rw = Math.floor(src.width * ratio);
  let rh = Math.floor(src.height * ratio);
  rw = Math.max(Math.round(rw / 32) * 32, 32);
  rh = Math.max(Math.round(rh / 32) * 32, 32);

  const resized = resizeRgba(src, rw, rh);
  // CRITICAL: PP-OCRv6_medium_det expects BGR + ImageNet mean/std (matching cv2 BGR in det.py)
  const chw = rgbaToChwFloat(resized, 'bgr', 'imagenet');
  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor('float32', chw, [1, 3, rh, rw]);

  let pred: Float32Array;
  let predH: number;
  let predW: number;
  try {
    const outMap = await session.run({ [inputName]: tensor });
    const outTensor = outMap[session.outputNames[0]];
    pred = new Float32Array(outTensor.data as Float32Array);
    predH = outTensor.dims[2];
    predW = outTensor.dims[3];
    outTensor.dispose();
  } finally {
    tensor.dispose();
  }

  const rawBoxes = extractDbBoxes(pred, predW, predH, origW, origH, {
    thresh,
    boxThresh,
    unclipRatio,
    maxCandidates,
  });

  let quads = sortedBoxes(rawBoxes);
  if (doDropMarks) {
    quads = dropMarkFragments(quads, img);
  }
  return quads;
}

function extractDbBoxes(
  pred: Float32Array,
  pw: number,
  ph: number,
  destW: number,
  destH: number,
  opts: { thresh: number; boxThresh: number; unclipRatio: number; maxCandidates: number },
): Quad[] {
  const { thresh, boxThresh, unclipRatio, maxCandidates } = opts;
  const total = pw * ph;
  const bin = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (pred[i] > thresh) bin[i] = 1;
  }

  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  const sx = destW / pw;
  const sy = destH / ph;
  const results: Quad[] = [];
  let candidates = 0;

  for (let y = 0; y < ph && candidates < maxCandidates; y++) {
    const rowOff = y * pw;
    for (let x = 0; x < pw && candidates < maxCandidates; x++) {
      const start = rowOff + x;
      if (bin[start] === 0 || visited[start] === 1) continue;

      // 8-connected flood fill collecting boundary pixels (saves huge hull work)
      let head = 0;
      let tail = 0;
      queue[tail++] = start;
      visited[start] = 1;

      const boundary: [number, number][] = [];
      let minX = x, maxX = x, minY = y, maxY = y;
      let count = 0;

      while (head < tail) {
        const idx = queue[head++];
        const cy = Math.floor(idx / pw);
        const cx = idx - cy * pw;
        count++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        let isEdge = cx === 0 || cx === pw - 1 || cy === 0 || cy === ph - 1;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= ph) continue;
          const nRow = ny * pw;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = cx + dx;
            if (nx < 0 || nx >= pw) continue;
            const nIdx = nRow + nx;
            if (bin[nIdx] === 0) {
              if (dx === 0 || dy === 0) isEdge = true;
            } else if (visited[nIdx] === 0) {
              visited[nIdx] = 1;
              queue[tail++] = nIdx;
            }
          }
        }
        if (isEdge) {
          boundary.push([cx, cy]);
        }
      }

      candidates++;
      if (count < 8 || maxX - minX < 2 || maxY - minY < 2) continue;

      const { quad, sside } = minAreaRectQuad(boundary);
      if (sside < 3) continue;

      if (boxScoreFast(pred, pw, ph, quad) < boxThresh) continue;

      const unclipped = unclipRectQuad(quad, unclipRatio);
      const { quad: finalQuad, sside: finalSside } = orderRectQuad(unclipped);
      if (finalSside < 5) continue;

      const scaled: Quad = [
        [clamp(Math.round(finalQuad[0][0] * sx), 0, destW), clamp(Math.round(finalQuad[0][1] * sy), 0, destH)],
        [clamp(Math.round(finalQuad[1][0] * sx), 0, destW), clamp(Math.round(finalQuad[1][1] * sy), 0, destH)],
        [clamp(Math.round(finalQuad[2][0] * sx), 0, destW), clamp(Math.round(finalQuad[2][1] * sy), 0, destH)],
        [clamp(Math.round(finalQuad[3][0] * sx), 0, destW), clamp(Math.round(finalQuad[3][1] * sy), 0, destH)],
      ];
      results.push(scaled);
    }
  }
  return results;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function cross2D(o: [number, number], a: [number, number], b: [number, number]): number {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

function convexHull(pts: [number, number][]): [number, number][] {
  if (pts.length <= 3) return pts.slice();
  const sorted = pts.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const lower: [number, number][] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross2D(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: [number, number][] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross2D(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/**
 * Compute minimum-area oriented bounding rectangle of boundary points (matches `cv2.minAreaRect`).
 */
function minAreaRectQuad(pts: [number, number][]): { quad: Quad; sside: number } {
  const hull = convexHull(pts);
  if (hull.length < 3) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of pts) {
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    return orderRectQuad([
      [x0, y0],
      [x1, y0],
      [x1, y1],
      [x0, y1],
    ]);
  }

  let bestArea = Infinity;
  let bestCorners: [number, number][] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];

  const n = hull.length;
  for (let i = 0; i < n; i++) {
    const p1 = hull[i];
    const p2 = hull[(i + 1) % n];
    const ex = p2[0] - p1[0];
    const ey = p2[1] - p1[1];
    const len = Math.hypot(ex, ey);
    if (len < 1e-9) continue;
    const ux = ex / len;
    const uy = ey / len;
    const vx = -uy;
    const vy = ux;

    let minU = Infinity, maxU = -Infinity;
    let minV = Infinity, maxV = -Infinity;
    for (let j = 0; j < n; j++) {
      const hx = hull[j][0];
      const hy = hull[j][1];
      const u = hx * ux + hy * uy;
      const v = hx * vx + hy * vy;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const w = maxU - minU;
    const h = maxV - minV;
    const area = w * h;
    if (area < bestArea) {
      bestArea = area;
      bestCorners = [
        [minU * ux + minV * vx, minU * uy + minV * vy],
        [maxU * ux + minV * vx, maxU * uy + minV * vy],
        [maxU * ux + maxV * vx, maxU * uy + maxV * vy],
        [minU * ux + maxV * vx, minU * uy + maxV * vy],
      ];
    }
  }
  return orderRectQuad(bestCorners);
}

/**
 * Order 4 rectangle points clockwise starting from top-left (matches `_mini_box` in det.py).
 */
function orderRectQuad(pts: [number, number][]): { quad: Quad; sside: number } {
  const p = pts.slice(0, 4).sort((a, b) => a[0] - b[0]);
  const [i1, i4] = p[1][1] > p[0][1] ? [0, 1] : [1, 0];
  const [i2, i3] = p[3][1] > p[2][1] ? [2, 3] : [3, 2];
  const quad: Quad = [
    [p[i1][0], p[i1][1]],
    [p[i2][0], p[i2][1]],
    [p[i3][0], p[i3][1]],
    [p[i4][0], p[i4][1]],
  ];
  const w = Math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]);
  const h = Math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]);
  return { quad, sside: Math.min(w, h) };
}

/**
 * Exact polygon unclip for an oriented rectangle:
 * `pyclipper.Execute(area * ratio / perimeter)` on a rectangle expands every edge outward by `d`,
 * whose min-area bounding rectangle is mathematically identical to expanding both half-extents by `+d`.
 */
function unclipRectQuad(quad: Quad, ratio: number): [number, number][] {
  const cx = 0.25 * (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]);
  const cy = 0.25 * (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]);

  const e1x = quad[1][0] - quad[0][0];
  const e1y = quad[1][1] - quad[0][1];
  const w = Math.hypot(e1x, e1y);

  const e2x = quad[3][0] - quad[0][0];
  const e2y = quad[3][1] - quad[0][1];
  const h = Math.hypot(e2x, e2y);

  const area = w * h;
  const perim = 2 * (w + h);
  if (perim < 1e-6 || w < 1e-6 || h < 1e-6) return quad;

  const d = (area * ratio) / perim;
  const u1x = e1x / w;
  const u1y = e1y / w;
  const u2x = e2x / h;
  const u2y = e2y / h;
  const hw = 0.5 * w + d;
  const hh = 0.5 * h + d;

  return [
    [cx - hw * u1x - hh * u2x, cy - hw * u1y - hh * u2y],
    [cx + hw * u1x - hh * u2x, cy + hw * u1y - hh * u2y],
    [cx + hw * u1x + hh * u2x, cy + hw * u1y + hh * u2y],
    [cx - hw * u1x + hh * u2x, cy - hw * u1y + hh * u2y],
  ];
}

function pointInConvexQuad(px: number, py: number, q: Quad): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i];
    const b = q[(i + 1) & 3];
    const c = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
    if (c === 0) continue;
    const s = c > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return true;
}

function boxScoreFast(pred: Float32Array, pw: number, ph: number, quad: Quad): number {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of quad) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const x0 = clamp(Math.floor(minX), 0, pw - 1);
  const x1 = clamp(Math.ceil(maxX), 0, pw - 1);
  const y0 = clamp(Math.floor(minY), 0, ph - 1);
  const y1 = clamp(Math.ceil(maxY), 0, ph - 1);

  let sum = 0;
  let cnt = 0;
  for (let y = y0; y <= y1; y++) {
    const rowOff = y * pw;
    for (let x = x0; x <= x1; x++) {
      if (pointInConvexQuad(x + 0.5, y + 0.5, quad)) {
        sum += pred[rowOff + x];
        cnt++;
      }
    }
  }
  return cnt > 0 ? sum / cnt : 0;
}

export function sortedBoxes(quads: Quad[]): Quad[] {
  const boxes = quads.slice().sort((a, b) => (a[0][1] !== b[0][1] ? a[0][1] - b[0][1] : a[0][0] - b[0][0]));
  for (let i = 0; i < boxes.length - 1; i++) {
    for (let j = i; j >= 0; j--) {
      if (Math.abs(boxes[j + 1][0][1] - boxes[j][0][1]) < 10 && boxes[j + 1][0][0] < boxes[j][0][0]) {
        const tmp = boxes[j];
        boxes[j] = boxes[j + 1];
        boxes[j + 1] = tmp;
      } else {
        break;
      }
    }
  }
  return boxes;
}

function quadRect(q: Quad): [number, number, number, number] {
  return [
    Math.min(q[0][0], q[1][0], q[2][0], q[3][0]),
    Math.min(q[0][1], q[1][1], q[2][1], q[3][1]),
    Math.max(q[0][0], q[1][0], q[2][0], q[3][0]),
    Math.max(q[0][1], q[1][1], q[2][1], q[3][1]),
  ];
}

function quadArea(q: Quad): number {
  let s = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i];
    const b = q[(i + 1) & 3];
    s += a[0] * b[1] - b[0] * a[1];
  }
  return Math.abs(0.5 * s);
}

function protrudingInkHeight(
  img: RgbaImage,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): number {
  const ix0 = Math.max(0, Math.round(x0));
  const ix1 = Math.min(img.width, Math.round(x1));
  const iy0 = Math.max(0, Math.round(y0));
  const iy1 = Math.min(img.height, Math.round(y1));
  const pw = ix1 - ix0;
  const ph = iy1 - iy0;
  if (pw < 3 || ph < 3) return 0;

  const grays = new Float32Array(pw * ph);
  const d = img.data;
  let k = 0;
  for (let y = iy0; y < iy1; y++) {
    const rowOff = y * img.width;
    for (let x = ix0; x < ix1; x++) {
      const p = (rowOff + x) * 4;
      grays[k++] = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
    }
  }
  const sorted = Float32Array.from(grays).sort();
  const bg = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.85))];
  const lo = sorted[Math.floor(sorted.length * 0.05)];
  if (bg - lo < 18) return 0;

  const thr = bg - Math.max(18, 0.4 * (bg - lo));
  const minInkCols = Math.max(2, Math.floor(0.03 * pw));
  let firstY = -1;
  let lastY = -1;
  for (let y = 0; y < ph; y++) {
    let cnt = 0;
    const off = y * pw;
    for (let x = 0; x < pw; x++) {
      if (grays[off + x] < thr) cnt++;
    }
    if (cnt >= minInkCols) {
      if (firstY < 0) firstY = y;
      lastY = y;
    }
  }
  return firstY < 0 ? 0 : lastY - firstY + 1;
}

/**
 * Exact TypeScript port of `drop_mark_fragments()` in `aksonocr_lite/det.py`.
 * Absorbs floating Thai vowels & tone marks back into their parent line while protecting dense ID/table lines.
 */
export function dropMarkFragments(quads: Quad[], img: RgbaImage | null = null): Quad[] {
  if (quads.length <= 1) return quads.slice();
  const outQuads: Quad[] = quads.map((q) => [
    [q[0][0], q[0][1]],
    [q[1][0], q[1][1]],
    [q[2][0], q[2][1]],
    [q[3][0], q[3][1]],
  ]);
  const rects = outQuads.map(quadRect);
  const hs = rects
    .filter((r) => r[2] - r[0] >= 1.5 * (r[3] - r[1]))
    .map((r) => r[3] - r[1])
    .sort((a, b) => a - b);
  const medH = hs.length > 0 ? hs[Math.floor(hs.length / 2)] : null;
  const boxy = outQuads.map(
    (q, i) => quadArea(q) >= 0.7 * Math.max((rects[i][2] - rects[i][0]) * (rects[i][3] - rects[i][1]), 1),
  );

  const expandTop = new Map<number, number>();
  const expandBot = new Map<number, number>();
  const dropped = new Set<number>();

  for (let i = 0; i < rects.length; i++) {
    const [x0, y0, x1, y1] = rects[i];
    const w = Math.max(x1 - x0, 1);
    const h = Math.max(y1 - y0, 1);
    const cy = 0.5 * (y0 + y1);
    const isTiny = medH === null || h < 0.5 * medH;
    const belowMedLine = medH === null || h < 0.85 * medH;
    const ar = w / h;

    let bestParent = -1;
    let bestScore = -1;

    for (let j = 0; j < rects.length; j++) {
      if (i === j || !boxy[j]) continue;
      const [X0, Y0, X1, Y1] = rects[j];
      const W = Math.max(X1 - X0, 1);
      const H = Math.max(Y1 - Y0, 1);
      if (W < 1.8 * w || w > 0.55 * W) continue;
      const ix = Math.max(0, Math.min(x1, X1) - Math.max(x0, X0));
      if (ix < 0.78 * w) continue;
      const iy = Math.max(0, Math.min(y1, Y1) - Math.max(y0, Y0));

      if (isTiny && h <= 0.55 * H && w <= 0.5 * W && ix >= 0.8 * w) {
        const near =
          (cy >= Y0 - 0.8 * H && cy <= Y0 + 0.3 * H) ||
          (cy >= Y1 - 0.3 * H && cy <= Y1 + 0.8 * H);
        if (near || ix * iy >= 0.6 * w * h) {
          const sc = ix / w + 1;
          if (sc > bestScore) {
            bestScore = sc;
            bestParent = j;
          }
          continue;
        }
      }

      const allowNearMed =
        img !== null && medH !== null && h <= 1.05 * medH && H <= 1.5 * medH && ar <= 2.15;
      if (
        (belowMedLine || allowNearMed) &&
        W >= 2.2 * H &&
        (w <= 0.45 * W || (iy > 0 && w <= 0.55 * W))
      ) {
        const aboveProt = Y0 - y0;
        const belowProt = y1 - Y1;
        const isAsc =
          aboveProt > 0 &&
          aboveProt <= 0.72 * H &&
          y1 >= Y0 - 0.08 * H &&
          y1 <= Y0 + 0.65 * H &&
          h <= 1.05 * H;
        const isDesc =
          belowProt > 0 &&
          belowProt <= 0.52 * H &&
          y0 <= Y1 + 0.08 * H &&
          y0 >= Y1 - 0.65 * H &&
          h <= 0.85 * H;
        if (!isAsc && !isDesc) continue;
        if (ar > 2.3 && img === null) continue;
        if (img !== null) {
          const py0 = isAsc ? y0 : Y1;
          const py1 = isAsc ? Y0 : y1;
          const inkH = protrudingInkHeight(img, x0, py0, x1, py1);
          const refH = medH !== null ? Math.min(H, medH) : H;
          if (!belowMedLine) {
            if (inkH > 0.33 * refH) continue;
          } else {
            if (ar > 2.3 && inkH > 0.34 * refH) continue;
            if (inkH > 0.62 * refH) continue;
          }
        }
        const sc = ix / w + iy / Math.max(h, 1);
        if (sc > bestScore) {
          bestScore = sc;
          bestParent = j;
        }
      }
    }

    if (bestParent >= 0) {
      dropped.add(i);
      const [, Y0, , Y1] = rects[bestParent];
      const H = Math.max(Y1 - Y0, 1);
      if (y0 < Y0 && Y0 - y0 <= 0.68 * H) {
        const capTop = Y0 - Math.min(Y0 - y0, 0.56 * H);
        expandTop.set(bestParent, Math.min(expandTop.get(bestParent) ?? Y0, capTop));
      }
      if (y1 > Y1 && y1 - Y1 <= 0.48 * H) {
        const capBot = Y1 + Math.min(y1 - Y1, 0.42 * H);
        expandBot.set(bestParent, Math.max(expandBot.get(bestParent) ?? Y1, capBot));
      }
    }
  }

  for (const [j, newY0] of expandTop.entries()) {
    if (dropped.has(j)) continue;
    const q = outQuads[j];
    const dy = Math.min(q[0][1], q[1][1]) - newY0;
    if (dy > 0) {
      q[0][1] = Math.max(0, q[0][1] - dy);
      q[1][1] = Math.max(0, q[1][1] - dy);
    }
  }
  for (const [j, newY1] of expandBot.entries()) {
    if (dropped.has(j)) continue;
    const q = outQuads[j];
    const dy = newY1 - Math.max(q[2][1], q[3][1]);
    if (dy > 0) {
      q[2][1] += dy;
      q[3][1] += dy;
    }
  }

  return outQuads.filter((_, i) => !dropped.has(i));
}
