import * as ort from 'onnxruntime-web';
import { resizeRgba, rgbaToChwFloat, type RgbaImage } from './image';
import type { OcrLine } from './types';

export const LAYOUT_LABELS = [
  'abstract', 'algorithm', 'aside_text', 'chart', 'content', 'display_formula', 'doc_title',
  'figure_title', 'footer', 'footer_image', 'footnote', 'formula_number', 'header', 'header_image',
  'image', 'inline_formula', 'number', 'paragraph_title', 'reference', 'reference_content', 'seal',
  'table', 'text', 'vertical_text', 'vision_footnote',
] as const;

const LAYOUT_SIZE = 800;
const HEADING_LABELS = new Set(['doc_title', 'paragraph_title']);
const FIGURE_LABELS = new Set(['image', 'chart', 'seal']);
const FORMULA_LABELS = new Set(['display_formula', 'inline_formula', 'algorithm']);
const NO_ORPHAN_ABSORB = new Set([
  'header', 'footer', 'header_image', 'footer_image', 'number', 'page_number',
  'image', 'chart', 'seal',
]);
const TOP_BAND_LABELS = new Set(['header', 'header_image']);
const BOT_BAND_LABELS = new Set(['footer', 'footer_image']);

export interface RawBlock {
  label: string;
  score: number;
  bbox: [number, number, number, number];
  order: number | null;
  lineIds: number[];
}

function boxIou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1 + 1) * Math.max(0, y2 - y1 + 1);
  const a1 = (a[2] - a[0] + 1) * (a[3] - a[1] + 1);
  const a2 = (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
  return inter / Math.max(1e-6, a1 + a2 - inter);
}

function nmsBoxes(
  boxes: { cls: number; score: number; bbox: [number, number, number, number] }[],
  iouSame = 0.6,
  iouDiff = 0.98,
): number[] {
  const idxs = boxes.map((_, i) => i).sort((a, b) => boxes[b].score - boxes[a].score);
  const selected: number[] = [];
  let rem = idxs;
  while (rem.length > 0) {
    const cur = rem[0];
    selected.push(cur);
    const cb = boxes[cur];
    const next: number[] = [];
    for (let k = 1; k < rem.length; k++) {
      const idx = rem[k];
      const b = boxes[idx];
      const thr = cb.cls === b.cls ? iouSame : iouDiff;
      if (boxIou(cb.bbox, b.bbox) < thr) next.push(idx);
    }
    rem = next;
  }
  return selected;
}

function isContained(a: [number, number, number, number], b: [number, number, number, number]): boolean {
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  if (areaA <= 0) return false;
  const xi1 = Math.max(a[0], b[0]);
  const yi1 = Math.max(a[1], b[1]);
  const xi2 = Math.min(a[2], b[2]);
  const yi2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, xi2 - xi1) * Math.max(0, yi2 - yi1);
  return inter / areaA >= 0.9;
}

/**
 * Exact TypeScript port of `LayoutDetector._post_v4()` in `aksonocr_lite/layout.py`
 * running Apache-2.0 `PP-DocLayoutV4_onnx` (quad boxes + NMS + containment + D²RO reading order).
 */
export async function detectLayoutV4(
  session: ort.InferenceSession,
  img: RgbaImage,
  threshold = 0.32,
): Promise<RawBlock[]> {
  const w = img.width;
  const h = img.height;
  const resized = resizeRgba(img, LAYOUT_SIZE, LAYOUT_SIZE);
  // PP-DocLayoutV4 expects RGB / 255.0
  const chw = rgbaToChwFloat(resized, 'rgb', 'unit');

  const imShape = new ort.Tensor('float32', new Float32Array([LAYOUT_SIZE, LAYOUT_SIZE]), [1, 2]);
  const image = new ort.Tensor('float32', chw, [1, 3, LAYOUT_SIZE, LAYOUT_SIZE]);
  const scaleFactor = new ort.Tensor(
    'float32',
    new Float32Array([LAYOUT_SIZE / h, LAYOUT_SIZE / w]),
    [1, 2],
  );

  const feeds: Record<string, ort.Tensor> = {};
  for (const name of session.inputNames) {
    if (name === 'im_shape') feeds[name] = imShape;
    else if (name === 'image') feeds[name] = image;
    else if (name === 'scale_factor') feeds[name] = scaleFactor;
  }

  let rawBoxes: Float32Array;
  let numVal: number;
  let ordIdxData: BigInt64Array | Int32Array;
  let relData: Float32Array;
  let relStride: number;

  try {
    const outMap = await session.run(feeds);
    const o0 = outMap[session.outputNames[0]];
    const o1 = outMap[session.outputNames[1]];
    const o2 = outMap[session.outputNames[2]];
    const o3 = outMap[session.outputNames[3]];

    rawBoxes = new Float32Array(o0.data as Float32Array);
    numVal = Number((o1.data as Int32Array)[0] ?? 0);
    ordIdxData =
      o2.data instanceof BigInt64Array
        ? new BigInt64Array(o2.data)
        : new Int32Array(o2.data as Int32Array);
    relData = new Float32Array(o3.data as Float32Array);
    relStride = o3.dims[2] ?? 300;

    for (const k of Object.keys(outMap)) outMap[k].dispose();
  } finally {
    imShape.dispose();
    image.dispose();
    scaleFactor.dispose();
  }

  const maxRows = Math.floor(rawBoxes.length / 10);
  const n = Math.min(numVal, maxRows);
  if (n <= 0) return [];

  const cands: { cls: number; score: number; bbox: [number, number, number, number]; qid: number }[] = [];
  const seenQ = new Set<number>();

  for (let k = 0; k < n; k++) {
    const off = k * 10;
    const cls = Math.trunc(rawBoxes[off]);
    const score = rawBoxes[off + 1];
    if (cls < 0 || cls >= LAYOUT_LABELS.length || score < threshold) continue;
    const q = Number(ordIdxData[k]);
    if (seenQ.has(q)) continue;
    seenQ.add(q);

    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < 4; i++) {
      const px = Math.max(0, Math.min(w, rawBoxes[off + 2 + 2 * i]));
      const py = Math.max(0, Math.min(h, rawBoxes[off + 3 + 2 * i]));
      if (px < x0) x0 = px;
      if (px > x1) x1 = px;
      if (py < y0) y0 = py;
      if (py > y1) y1 = py;
    }
    if (x1 - x0 < 2 || y1 - y0 < 2) continue;
    cands.push({ cls, score, bbox: [x0, y0, x1, y1], qid: q });
  }
  if (cands.length === 0) return [];

  let kept = cands;
  if (kept.length > 1) {
    const sel = nmsBoxes(kept, 0.6, 0.98);
    kept = sel.map((i) => kept[i]);
  }

  // Drop full-page background `image` wrapper boxes when other elements exist
  if (kept.length > 1) {
    const areaThr = w > h ? 0.82 : 0.93;
    const imgCls = LAYOUT_LABELS.indexOf('image');
    const pageArea = Math.max(1, w * h);
    const filtered = kept.filter(
      (b) =>
        b.cls !== imgCls ||
        (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]) <= areaThr * pageArea,
    );
    if (filtered.length > 0) kept = filtered;
  }

  // Containment dedup (merge_bboxes_mode = "large")
  if (kept.length > 1) {
    const contained = new Uint8Array(kept.length);
    for (let i = 0; i < kept.length; i++) {
      for (let j = 0; j < kept.length; j++) {
        if (i !== j && isContained(kept[i].bbox, kept[j].bbox)) {
          contained[i] = 1;
          break;
        }
      }
    }
    const filtered = kept.filter((_, i) => contained[i] === 0);
    if (filtered.length > 0) kept = filtered;
  }

  // Native D²RO reading order from antisymmetric relative-precedence matrix rel[0, q_i, q_j]
  const m = kept.length;
  const wins = new Int32Array(m);
  const relSum = new Float32Array(m);
  for (let i = 0; i < m; i++) {
    const qi = kept[i].qid;
    let wCnt = 0;
    let rSum = 0;
    for (let j = 0; j < m; j++) {
      const qj = kept[j].qid;
      const v = relData[qi * relStride + qj] ?? 0;
      if (v > 0) wCnt++;
      rSum += v;
    }
    wins[i] = wCnt;
    relSum[i] = rSum;
  }

  const perm = Array.from({ length: m }, (_, i) => i).sort((a, b) => {
    if (wins[b] !== wins[a]) return wins[b] - wins[a];
    if (relSum[b] !== relSum[a]) return relSum[b] - relSum[a];
    if (kept[a].bbox[1] !== kept[b].bbox[1]) return kept[a].bbox[1] - kept[b].bbox[1];
    return kept[a].bbox[0] - kept[b].bbox[0];
  });

  return perm.map((idx, rank) => {
    const rawLabel = LAYOUT_LABELS[kept[idx].cls];
    return {
      label: FORMULA_LABELS.has(rawLabel) ? 'text' : rawLabel,
      score: kept[idx].score,
      bbox: kept[idx].bbox,
      order: rank + 1,
      lineIds: [],
    };
  });
}

// ------------------------------------------------------------------ Reading-Order & Line Helpers

function centerOf(b: [number, number, number, number]): [number, number] {
  return [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])];
}

function insideBox(pt: [number, number], b: [number, number, number, number], pad = 2): boolean {
  return pt[0] >= b[0] - pad && pt[0] <= b[2] + pad && pt[1] >= b[1] - pad && pt[1] <= b[3] + pad;
}

function areaOf(b: [number, number, number, number]): number {
  return Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
}

function overlapArea(a: [number, number, number, number], b: [number, number, number, number]): number {
  const x0 = Math.max(a[0], b[0]);
  const y0 = Math.max(a[1], b[1]);
  const x1 = Math.min(a[2], b[2]);
  const y1 = Math.min(a[3], b[3]);
  return x1 <= x0 || y1 <= y0 ? 0 : (x1 - x0) * (y1 - y0);
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = vals.slice().sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/**
 * Snowball-proof horizontal row-major ordering (matches `_row_major_generic()` in layout.py).
 */
export function rowMajorGeneric<T>(
  items: T[],
  getBbox: (item: T) => [number, number, number, number],
  minOverlap = 0.3,
): T[] {
  if (items.length <= 1) return items.slice();
  const sorted = items.slice().sort((a, b) => {
    const ba = getBbox(a), bb = getBbox(b);
    return ba[1] !== bb[1] ? ba[1] - bb[1] : ba[0] - bb[0];
  });
  const rows: T[][] = [];

  for (const item of sorted) {
    const [x0, y0, x1, y1] = getBbox(item);
    const bh = Math.max(1, y1 - y0);
    const bw = Math.max(1, x1 - x0);
    let placed = false;

    for (const r of rows) {
      const hasXOverlap = r.some((m) => {
        const mb = getBbox(m);
        const ix = Math.max(0, Math.min(x1, mb[2]) - Math.max(x0, mb[0]));
        return ix >= 0.3 * Math.min(bw, Math.max(1, mb[2] - mb[0]));
      });
      if (hasXOverlap) continue;

      const ry0 = r.reduce((acc, m) => acc + getBbox(m)[1], 0) / r.length;
      const ry1 = r.reduce((acc, m) => acc + getBbox(m)[3], 0) / r.length;
      const rh = Math.max(1, ry1 - ry0);
      if (Math.max(bh, rh) > 2.8 * Math.min(bh, rh)) continue;

      const ov = Math.min(y1, ry1) - Math.max(y0, ry0);
      if (ov > 0 && ov >= minOverlap * Math.min(bh, rh) && ov >= 0.25 * Math.max(bh, rh)) {
        r.push(item);
        placed = true;
        break;
      }
    }
    if (!placed) rows.push([item]);
  }

  rows.sort((r1, r2) => {
    const cy1 = r1.reduce((acc, m) => acc + 0.5 * (getBbox(m)[1] + getBbox(m)[3]), 0) / r1.length;
    const cy2 = r2.reduce((acc, m) => acc + 0.5 * (getBbox(m)[1] + getBbox(m)[3]), 0) / r2.length;
    return cy1 - cy2;
  });

  const out: T[] = [];
  for (const r of rows) {
    r.sort((a, b) => getBbox(a)[0] - getBbox(b)[0]);
    out.push(...r);
  }
  return out;
}

export function fillMissingOrder(blocks: RawBlock[]): void {
  const ordered = blocks.filter((b) => b.order !== null);
  const unordered = blocks.filter((b) => b.order === null);
  if (unordered.length === 0) return;
  const uSorted = rowMajorGeneric(unordered, (b) => b.bbox, 0.3);

  if (ordered.length === 0) {
    uSorted.forEach((u, k) => {
      u.order = k + 1;
    });
    return;
  }

  const minOrd = Math.min(...ordered.map((b) => b.order!));
  const minY0 = Math.min(...ordered.map((b) => b.bbox[1]));
  const maxY1 = Math.max(...ordered.map((b) => b.bbox[3]));

  const topItems: RawBlock[] = [];
  const botItems: RawBlock[] = [];
  const midItems: RawBlock[] = [];

  for (const u of uSorted) {
    if (u.bbox[3] <= minY0 + 10 || (TOP_BAND_LABELS.has(u.label) && u.bbox[1] <= minY0 + 20)) {
      topItems.push(u);
    } else if (u.bbox[1] >= maxY1 - 10 || (BOT_BAND_LABELS.has(u.label) && u.bbox[3] >= maxY1 - 20)) {
      botItems.push(u);
    } else {
      midItems.push(u);
    }
  }

  if (topItems.length > 0) {
    const step = minOrd > 0 ? minOrd / (topItems.length + 1) : 0.1;
    const start = minOrd > 0 ? 0 : minOrd - step * (topItems.length + 1);
    topItems.forEach((u, idx) => {
      u.order = start + (idx + 1) * step;
      ordered.push(u);
    });
  }

  for (const u of midItems) {
    const ub = u.bbox;
    const colOrd = ordered.filter((b) => Math.min(ub[2], b.bbox[2]) - Math.max(ub[0], b.bbox[0]) > 0);
    const pool = colOrd.length > 0 ? colOrd : ordered;
    const above = pool.filter((b) => b.bbox[1] <= ub[1]).map((b) => b.order!);
    if (above.length > 0) {
      const base = Math.max(...above);
      const nexts = ordered.map((b) => b.order!).filter((v) => v > base);
      u.order = nexts.length > 0 ? 0.5 * (base + Math.min(...nexts)) : base + 0.5;
    } else {
      const nxt = Math.min(...pool.map((b) => b.order!));
      const prevs = ordered.map((b) => b.order!).filter((v) => v < nxt);
      const prev = prevs.length > 0 ? Math.max(...prevs) : nxt - 1;
      u.order = 0.5 * (prev + nxt);
    }
    ordered.push(u);
  }

  const curMax = Math.max(...ordered.map((b) => b.order!));
  botItems.forEach((u, idx) => {
    u.order = curMax + 0.5 * (idx + 1);
    ordered.push(u);
  });
}

function isPairedKeyValueCols(left: number[], right: number[], lines: OcrLine[]): boolean {
  if (left.length === 0 || right.length === 0) return true;
  let rShortNum = 0;
  for (const i of right) {
    const t = lines[i].text.trim();
    if (t.length <= 12 || (t.length <= 22 && /[0-9๐-๙]/.test(t))) rShortNum++;
  }
  if (rShortNum / right.length >= 0.5) return true;

  const [smaller, larger] = left.length <= right.length ? [left, right] : [right, left];
  if (Math.abs(left.length - right.length) <= 1) {
    let aligned = 0;
    for (const i of smaller) {
      const yi0 = lines[i].bbox[1];
      const yi1 = lines[i].bbox[3];
      const hi = Math.max(1, yi1 - yi0);
      const hit = larger.some((j) => {
        const bj = lines[j].bbox;
        const ov = Math.min(yi1, bj[3]) - Math.max(yi0, bj[1]);
        return ov >= 0.45 * Math.min(hi, Math.max(1, bj[3] - bj[1]));
      });
      if (hit) aligned++;
    }
    if (aligned / smaller.length >= 0.75) return true;
  }
  return false;
}

function sortLinesRowsOnly(idxs: number[], lines: OcrLine[]): number[] {
  if (idxs.length <= 1) return idxs.slice();
  const medH = median(idxs.map((i) => Math.max(1, lines[i].bbox[3] - lines[i].bbox[1])));
  const ordered = idxs.slice().sort((a, b) => {
    const ca = 0.5 * (lines[a].bbox[1] + lines[a].bbox[3]);
    const cb = 0.5 * (lines[b].bbox[1] + lines[b].bbox[3]);
    return ca !== cb ? ca - cb : lines[a].bbox[0] - lines[b].bbox[0];
  });

  const rows: number[][] = [];
  for (const i of ordered) {
    const [x0, y0, x1, y1] = lines[i].bbox;
    const yc = 0.5 * (y0 + y1);
    const bh = Math.max(1, y1 - y0);
    const bw = Math.max(1, x1 - x0);
    let placed = false;

    for (let rIdx = rows.length - 1; rIdx >= 0; rIdx--) {
      const r = rows[rIdx];
      const xOv = r.some((k) => {
        const kb = lines[k].bbox;
        return Math.max(0, Math.min(x1, kb[2]) - Math.max(x0, kb[0])) >= 0.3 * Math.min(bw, Math.max(1, kb[2] - kb[0]));
      });
      if (xOv) continue;

      const ry0 = r.reduce((s, k) => s + lines[k].bbox[1], 0) / r.length;
      const ry1 = r.reduce((s, k) => s + lines[k].bbox[3], 0) / r.length;
      const ryc = 0.5 * (ry0 + ry1);
      const ov = Math.min(y1, ry1) - Math.max(y0, ry0);
      const minH = Math.max(1, Math.min(bh, ry1 - ry0));
      if ((ov > 0 && ov >= 0.45 * minH) || Math.abs(yc - ryc) <= 0.35 * medH) {
        r.push(i);
        placed = true;
        break;
      }
      if (y0 > ry1 + medH) break;
    }
    if (!placed) rows.push([i]);
  }

  rows.sort((r1, r2) => {
    const cy1 = r1.reduce((s, k) => s + 0.5 * (lines[k].bbox[1] + lines[k].bbox[3]), 0) / r1.length;
    const cy2 = r2.reduce((s, k) => s + 0.5 * (lines[k].bbox[1] + lines[k].bbox[3]), 0) / r2.length;
    return cy1 - cy2;
  });

  const out: number[] = [];
  for (const r of rows) {
    r.sort((a, b) => lines[a].bbox[0] - lines[b].bbox[0]);
    out.push(...r);
  }
  return out;
}

export function sortBlockLines(idxs: number[], lines: OcrLine[], splitColumns = false): number[] {
  if (idxs.length <= 1) return idxs.slice();
  if (splitColumns && idxs.length >= 8) {
    const medH = median(idxs.map((i) => Math.max(1, lines[i].bbox[3] - lines[i].bbox[1])));
    const gapThr = Math.max(24, 1.5 * medH);

    const recCols = (sub: number[]): number[] => {
      if (sub.length < 6) return sortLinesRowsOnly(sub, lines);
      const byX = sub.slice().sort((a, b) =>
        lines[a].bbox[0] !== lines[b].bbox[0]
          ? lines[a].bbox[0] - lines[b].bbox[0]
          : lines[a].bbox[2] - lines[b].bbox[2],
      );
      const cols: number[][] = [[byX[0]]];
      let curX1 = lines[byX[0]].bbox[2];
      for (let k = 1; k < byX.length; k++) {
        const i = byX[k];
        if (lines[i].bbox[0] - curX1 >= gapThr) {
          cols.push([i]);
          curX1 = lines[i].bbox[2];
        } else {
          cols[cols.length - 1].push(i);
          curX1 = Math.max(curX1, lines[i].bbox[2]);
        }
      }
      if (cols.length >= 2 && cols.every((c) => c.length >= 3)) {
        const anyPaired = cols.some(
          (_, k) => k + 1 < cols.length && isPairedKeyValueCols(cols[k], cols[k + 1], lines),
        );
        if (!anyPaired) {
          return cols.flatMap((c) => recCols(c));
        }
      }
      return sortLinesRowsOnly(sub, lines);
    };
    return recCols(idxs);
  }
  return sortLinesRowsOnly(idxs, lines);
}

/**
 * Recursive XY-Cut reading order for multi-column pages without requiring PP-DocLayoutV4 weights.
 */
export function xyCutBlocks(blocks: RawBlock[], minYGap = 4, minXGap = 14): RawBlock[] {
  if (blocks.length <= 1) return blocks.slice();

  const splitProj = (sub: RawBlock[], axis: 0 | 1, minGap: number): RawBlock[][] | null => {
    const ordered = sub.slice().sort((a, b) =>
      a.bbox[axis] !== b.bbox[axis] ? a.bbox[axis] - b.bbox[axis] : a.bbox[axis + 2] - b.bbox[axis + 2],
    );
    const groups: RawBlock[][] = [[ordered[0]]];
    let curEnd = ordered[0].bbox[axis + 2];
    for (let i = 1; i < ordered.length; i++) {
      const b = ordered[i];
      if (b.bbox[axis] - curEnd >= minGap) {
        groups.push([b]);
        curEnd = b.bbox[axis + 2];
      } else {
        groups[groups.length - 1].push(b);
        curEnd = Math.max(curEnd, b.bbox[axis + 2]);
      }
    }
    return groups.length > 1 ? groups : null;
  };

  const splitAroundSpan = (sub: RawBlock[]): RawBlock[][] | null => {
    const sx0 = Math.min(...sub.map((b) => b.bbox[0]));
    const sx1 = Math.max(...sub.map((b) => b.bbox[2]));
    const sw = Math.max(1, sx1 - sx0);
    const wide = new Set(sub.filter((b) => b.bbox[2] - b.bbox[0] >= 0.6 * sw));
    if (wide.size === 0 || wide.size === sub.length) return null;
    const yBands = splitProj(sub, 1, minYGap);
    if (!yBands) return null;
    const merged: RawBlock[][] = [];
    let buf: RawBlock[] = [];
    for (const band of yBands) {
      if (band.some((b) => wide.has(b))) {
        if (buf.length > 0) {
          merged.push(buf);
          buf = [];
        }
        merged.push(band);
      } else {
        buf.push(...band);
      }
    }
    if (buf.length > 0) merged.push(buf);
    return merged.length > 1 ? merged : null;
  };

  const rec = (sub: RawBlock[]): RawBlock[] => {
    if (sub.length <= 1) return sub;
    const xCols = splitProj(sub, 0, minXGap);
    if (xCols) return xCols.flatMap((c) => rec(c));
    const spanParts = splitAroundSpan(sub);
    if (spanParts) return spanParts.flatMap((p) => rec(p));
    const yParts = splitProj(sub, 1, minYGap);
    if (yParts) return yParts.flatMap((p) => rec(p));
    return rowMajorGeneric(sub, (b) => b.bbox, 0.3);
  };

  return rec(blocks);
}

export function assignLinesToBlocks(lines: OcrLine[], regions: RawBlock[]): RawBlock[] {
  for (const r of regions) r.lineIds = [];
  const orphans: number[] = [];
  const bodyRegions = regions.filter((r) => !NO_ORPHAN_ABSORB.has(r.label));

  for (let i = 0; i < lines.length; i++) {
    const lb = lines[i].bbox;
    const c = centerOf(lb);
    const hits = regions.filter((r) => insideBox(c, r.bbox));
    if (hits.length > 0) {
      const la = Math.max(1, areaOf(lb));
      hits.sort((a, b) => {
        const oa = overlapArea(lb, a.bbox) / la;
        const ob = overlapArea(lb, b.bbox) / la;
        if (Math.abs(ob - oa) > 1e-6) return ob - oa;
        const fa = FIGURE_LABELS.has(a.label) ? 0 : 1;
        const fb = FIGURE_LABELS.has(b.label) ? 0 : 1;
        if (fb !== fa) return fb - fa;
        return areaOf(a.bbox) - areaOf(b.bbox);
      });
      hits[0].lineIds.push(i);
      continue;
    }

    const lh = Math.max(12, lb[3] - lb[1]);
    const maxSnap = Math.max(36, 2.2 * lh);
    if (bodyRegions.length > 0) {
      const distTo = (r: RawBlock) => {
        const b = r.bbox;
        const dx = Math.max(b[0] - c[0], 0, c[0] - b[2]);
        const dy = Math.max(b[1] - c[1], 0, c[1] - b[3]);
        return Math.hypot(dx, dy);
      };
      let best = bodyRegions[0];
      let bestD = distTo(best);
      for (let k = 1; k < bodyRegions.length; k++) {
        const d = distTo(bodyRegions[k]);
        if (d < bestD) {
          bestD = d;
          best = bodyRegions[k];
        }
      }
      if (bestD <= maxSnap) {
        best.lineIds.push(i);
        continue;
      }
    }
    orphans.push(i);
  }

  if (orphans.length === 0) return [];
  const medH = median(orphans.map((i) => Math.max(12, lines[i].bbox[3] - lines[i].bbox[1])));
  const yGapThr = Math.max(40, 2.8 * medH);
  const sorted = orphans.slice().sort((a, b) =>
    lines[a].bbox[1] !== lines[b].bbox[1]
      ? lines[a].bbox[1] - lines[b].bbox[1]
      : lines[a].bbox[0] - lines[b].bbox[0],
  );
  const groups: number[][] = [[sorted[0]]];
  let curY1 = lines[sorted[0]].bbox[3];
  for (let k = 1; k < sorted.length; k++) {
    const i = sorted[k];
    if (lines[i].bbox[1] - curY1 > yGapThr) {
      groups.push([i]);
      curY1 = lines[i].bbox[3];
    } else {
      groups[groups.length - 1].push(i);
      curY1 = Math.max(curY1, lines[i].bbox[3]);
    }
  }

  return groups.map((g) => ({
    label: 'text',
    score: 0.95,
    bbox: [
      Math.min(...g.map((i) => lines[i].bbox[0])),
      Math.min(...g.map((i) => lines[i].bbox[1])),
      Math.max(...g.map((i) => lines[i].bbox[2])),
      Math.max(...g.map((i) => lines[i].bbox[3])),
    ],
    order: null,
    lineIds: g,
  }));
}

export function promoteTextRichFigures(blocks: RawBlock[], lines: OcrLine[], pageArea: number): void {
  for (const b of blocks) {
    if (!FIGURE_LABELS.has(b.label) || b.label === 'chart') continue;
    const text = b.lineIds.map((i) => lines[i].text).join('\n').trim();
    if (
      b.lineIds.length >= 3 ||
      text.length >= 50 ||
      (areaOf(b.bbox) >= 0.18 * pageArea && b.lineIds.length > 0 && text.length >= 15)
    ) {
      b.label = 'text';
    }
  }
}

export function filterBadLines(lines: OcrLine[], pageW: number, pageH: number): OcrLine[] {
  if (lines.length === 0) return lines;
  const boxes = lines.map((l) => l.bbox);
  const medH = median(boxes.map((b) => Math.max(1, b[3] - b[1])));
  const medA = median(boxes.map((b) => areaOf(b)));
  const minH = Math.max(10, medH * 0.32);
  const minA = Math.max(36, medA * 0.08);
  const small = boxes.map((b) => b[3] - b[1] < minH || areaOf(b) < minA);
  const drop = new Set<number>();

  const mx = 0.015 * pageW;
  const my = 0.015 * pageH;
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    const bh = b[3] - b[1];
    const bw = b[2] - b[0];
    if (bh < 0.55 * medH && bw < 1.2 * medH) {
      const [cx, cy] = centerOf(b);
      if (cx < mx || cx > pageW - mx || cy < my || cy > pageH - my) {
        if (lines[i].char_confidence < 0.5 && lines[i].text.trim().length <= 3) {
          drop.add(i);
        }
      }
    }
  }

  for (let i = 0; i < boxes.length; i++) {
    if (drop.has(i) || !small[i]) continue;
    const inner = boxes[i];
    const ia = areaOf(inner);
    const txt = lines[i].text.trim();
    for (let j = 0; j < boxes.length; j++) {
      if (i === j || drop.has(j) || ia >= areaOf(boxes[j])) continue;
      const outer = boxes[j];
      const ov = overlapArea(inner, outer);
      if (ia <= 0 || ov <= 0) continue;

      let nested = false;
      if (ov / ia >= 0.5) {
        const bh = Math.max(1, outer[3] - outer[1]) * 0.45;
        const top = overlapArea(inner, [outer[0], outer[1], outer[2], outer[1] + bh]);
        const bot = overlapArea(inner, [outer[0], outer[3] - bh, outer[2], outer[3]]);
        nested = top / ov >= 0.5 || bot / ov >= 0.5;
      }
      if (!nested) {
        const yo =
          Math.max(0, Math.min(inner[3], outer[3]) - Math.max(inner[1], outer[1])) /
          Math.max(1, Math.min(inner[3] - inner[1], outer[3] - outer[1]));
        nested = yo >= 0.55 && ov / ia >= 0.35 && ia <= areaOf(outer) * 0.45 && txt.length <= 3;
      }
      if (nested) {
        drop.add(i);
        break;
      }
    }
  }

  return lines.filter((_, i) => !drop.has(i));
}

export function formatBlockMarkdown(b: RawBlock, text: string): string {
  if (!text) return '';
  if (HEADING_LABELS.has(b.label)) return `## ${text}`;
  return text;
}
