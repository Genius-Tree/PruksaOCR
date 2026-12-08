/**
 * Pure TypeScript RGBA image & geometry utilities (zero OpenCV/WASM bloat).
 * Matches OpenCV BGR/RGB channel conventions used by PruksaOCR ONNX models.
 */

export interface RgbaImage {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

const IMAGENET_MEAN: [number, number, number] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [number, number, number] = [0.229, 0.224, 0.225];

/**
 * Resize RGBA image using bilinear interpolation (or area-like box averaging when downscaling > 2x).
 */
export function resizeRgba(src: RgbaImage, dstW: number, dstH: number): RgbaImage {
  const sw = src.width;
  const sh = src.height;
  const dw = Math.max(1, Math.round(dstW));
  const dh = Math.max(1, Math.round(dstH));
  if (sw === dw && sh === dh) {
    return { data: new Uint8ClampedArray(src.data), width: sw, height: sh };
  }
  const out = new Uint8ClampedArray(dw * dh * 4);
  const sdata = src.data;
  const scaleX = sw / dw;
  const scaleY = sh / dh;

  // Area averaging for clean downscaling (preserves thin Thai diacritics & decimal dots)
  if (scaleX >= 1.6 || scaleY >= 1.6) {
    for (let y = 0; y < dh; y++) {
      const sy0 = y * scaleY;
      const sy1 = Math.min(sh, (y + 1) * scaleY);
      const iy0 = Math.floor(sy0);
      const iy1 = Math.min(sh - 1, Math.ceil(sy1) - 1);
      for (let x = 0; x < dw; x++) {
        const sx0 = x * scaleX;
        const sx1 = Math.min(sw, (x + 1) * scaleX);
        const ix0 = Math.floor(sx0);
        const ix1 = Math.min(sw - 1, Math.ceil(sx1) - 1);
        let r = 0, g = 0, b = 0, wSum = 0;
        for (let sy = iy0; sy <= iy1; sy++) {
          const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
          const rowOff = sy * sw;
          for (let sx = ix0; sx <= ix1; sx++) {
            const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
            const wt = wx * wy;
            const idx = (rowOff + sx) * 4;
            r += sdata[idx] * wt;
            g += sdata[idx + 1] * wt;
            b += sdata[idx + 2] * wt;
            wSum += wt;
          }
        }
        const di = (y * dw + x) * 4;
        const inv = wSum > 0 ? 1 / wSum : 1;
        out[di] = Math.round(r * inv);
        out[di + 1] = Math.round(g * inv);
        out[di + 2] = Math.round(b * inv);
        out[di + 3] = 255;
      }
    }
    return { data: out, width: dw, height: dh };
  }

  // Bilinear interpolation (aligned to pixel centers, matches cv2.INTER_LINEAR)
  for (let y = 0; y < dh; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
    const dy = Math.max(0, Math.min(1, fy - y0));
    const wy0 = 1 - dy;
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
      const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
      const dx = Math.max(0, Math.min(1, fx - x0));
      const wx0 = 1 - dx;

      const i00 = (row0 + x0) * 4;
      const i10 = (row0 + x1) * 4;
      const i01 = (row1 + x0) * 4;
      const i11 = (row1 + x1) * 4;

      const w00 = wx0 * wy0;
      const w10 = dx * wy0;
      const w01 = wx0 * dy;
      const w11 = dx * dy;

      const di = (y * dw + x) * 4;
      out[di] = Math.round(sdata[i00] * w00 + sdata[i10] * w10 + sdata[i01] * w01 + sdata[i11] * w11);
      out[di + 1] = Math.round(sdata[i00 + 1] * w00 + sdata[i10 + 1] * w10 + sdata[i01 + 1] * w01 + sdata[i11 + 1] * w11);
      out[di + 2] = Math.round(sdata[i00 + 2] * w00 + sdata[i10 + 2] * w10 + sdata[i01 + 2] * w01 + sdata[i11 + 2] * w11);
      out[di + 3] = 255;
    }
  }
  return { data: out, width: dw, height: dh };
}

/**
 * Rotate counter-clockwise by 0 / 90 / 180 / 270 degrees (matches `orient.rotate()` in Python).
 */
export function rotateRgba(src: RgbaImage, angleCcw: number): RgbaImage {
  const a = ((angleCcw % 360) + 360) % 360;
  if (a === 0) return src;
  const sw = src.width;
  const sh = src.height;
  const s = src.data;

  if (a === 180) {
    const out = new Uint8ClampedArray(s.length);
    const total = sw * sh;
    for (let i = 0; i < total; i++) {
      const si = i * 4;
      const di = (total - 1 - i) * 4;
      out[di] = s[si];
      out[di + 1] = s[si + 1];
      out[di + 2] = s[si + 2];
      out[di + 3] = 255;
    }
    return { data: out, width: sw, height: sh };
  }

  // 90 CCW: dst(x', y') = src(sw - 1 - y', x') => dw = sh, dh = sw
  // 270 CCW (= 90 CW): dst(x', y') = src(y', sh - 1 - x') => dw = sh, dh = sw
  const dw = sh;
  const dh = sw;
  const out = new Uint8ClampedArray(dw * dh * 4);
  if (a === 90) {
    for (let y = 0; y < dh; y++) {
      const sx = sw - 1 - y;
      for (let x = 0; x < dw; x++) {
        const si = (x * sw + sx) * 4;
        const di = (y * dw + x) * 4;
        out[di] = s[si];
        out[di + 1] = s[si + 1];
        out[di + 2] = s[si + 2];
        out[di + 3] = 255;
      }
    }
  } else {
    for (let y = 0; y < dh; y++) {
      const sx = y;
      for (let x = 0; x < dw; x++) {
        const sy = sh - 1 - x;
        const si = (sy * sw + sx) * 4;
        const di = (y * dw + x) * 4;
        out[di] = s[si];
        out[di + 1] = s[si + 1];
        out[di + 2] = s[si + 2];
        out[di + 3] = 255;
      }
    }
  }
  return { data: out, width: dw, height: dh };
}

export function cropRectRgba(src: RgbaImage, x0: number, y0: number, w: number, h: number): RgbaImage {
  const ix0 = Math.max(0, Math.min(src.width - 1, Math.floor(x0)));
  const iy0 = Math.max(0, Math.min(src.height - 1, Math.floor(y0)));
  const cw = Math.max(1, Math.min(src.width - ix0, Math.floor(w)));
  const ch = Math.max(1, Math.min(src.height - iy0, Math.floor(h)));
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const srcOff = ((iy0 + y) * src.width + ix0) * 4;
    const dstOff = y * cw * 4;
    out.set(src.data.subarray(srcOff, srcOff + cw * 4), dstOff);
  }
  return { data: out, width: cw, height: ch };
}

/**
 * Convert RGBA image into CHW Float32Array matching exact model preprocessing:
 * - `det.onnx`: channelOrder='bgr', norm='imagenet'
 * - `rec.onnx`: channelOrder='bgr', norm='half'  ((x/255 - 0.5)/0.5)
 * - `doc_ori.onnx` / `textline_ori.onnx`: channelOrder='rgb', norm='imagenet'
 * - `layout_v4.onnx`: channelOrder='rgb', norm='unit' (x/255)
 */
export function rgbaToChwFloat(
  img: RgbaImage,
  channelOrder: 'rgb' | 'bgr',
  norm: 'imagenet' | 'half' | 'unit',
): Float32Array {
  const { width, height, data } = img;
  const hw = width * height;
  const out = new Float32Array(3 * hw);
  const c0Idx = channelOrder === 'rgb' ? 0 : 2;
  const c1Idx = 1;
  const c2Idx = channelOrder === 'rgb' ? 2 : 0;

  if (norm === 'imagenet') {
    const m0 = IMAGENET_MEAN[0], m1 = IMAGENET_MEAN[1], m2 = IMAGENET_MEAN[2];
    const s0 = 1 / (255 * IMAGENET_STD[0]);
    const s1 = 1 / (255 * IMAGENET_STD[1]);
    const s2 = 1 / (255 * IMAGENET_STD[2]);
    const o0 = m0 / IMAGENET_STD[0];
    const o1 = m1 / IMAGENET_STD[1];
    const o2 = m2 / IMAGENET_STD[2];
    for (let i = 0; i < hw; i++) {
      const p = i * 4;
      out[i] = data[p + c0Idx] * s0 - o0;
      out[hw + i] = data[p + c1Idx] * s1 - o1;
      out[2 * hw + i] = data[p + c2Idx] * s2 - o2;
    }
  } else if (norm === 'half') {
    const scale = 2 / 255;
    for (let i = 0; i < hw; i++) {
      const p = i * 4;
      out[i] = data[p + c0Idx] * scale - 1;
      out[hw + i] = data[p + c1Idx] * scale - 1;
      out[2 * hw + i] = data[p + c2Idx] * scale - 1;
    }
  } else {
    const inv = 1 / 255;
    for (let i = 0; i < hw; i++) {
      const p = i * 4;
      out[i] = data[p + c0Idx] * inv;
      out[hw + i] = data[p + c1Idx] * inv;
      out[2 * hw + i] = data[p + c2Idx] * inv;
    }
  }
  return out;
}

/**
 * Solve 8x8 linear system A * x = b via Gaussian elimination with partial pivoting
 * to compute exact inverse perspective homography (dst -> src).
 */
function solve8x8(A: number[][], b: number[]): number[] {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivot = r;
      }
    }
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-12) continue;
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

function getPerspectiveMatrix(
  srcPts: [number, number][],
  dstPts: [number, number][],
): number[] {
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [sx, sy] = srcPts[i];
    const [dx, dy] = dstPts[i];
    A.push([sx, sy, 1, 0, 0, 0, -dx * sx, -dx * sy]);
    b.push(dx);
    A.push([0, 0, 0, sx, sy, 1, -dy * sx, -dy * sy]);
    b.push(dy);
  }
  const h = solve8x8(A, b);
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

/**
 * Perspective-warp a 4-point quad (clockwise from top-left) to an upright RGBA crop.
 * Matches `det.crop_quad()` in Python, including 90° CCW rotation when h / w >= 1.5.
 */
export function cropQuad(img: RgbaImage, quad: [number, number][]): RgbaImage {
  const [p0, p1, p2, p3] = quad;
  const dist = (a: [number, number], b: [number, number]) =>
    Math.hypot(a[0] - b[0], a[1] - b[1]);
  const w = Math.max(1, Math.floor(Math.max(dist(p0, p1), dist(p2, p3))));
  const h = Math.max(1, Math.floor(Math.max(dist(p0, p3), dist(p1, p2))));

  // Inverse mapping: dst rect -> src quad
  const dstRect: [number, number][] = [
    [0, 0],
    [w, 0],
    [w, h],
    [0, h],
  ];
  const H = getPerspectiveMatrix(dstRect, [p0, p1, p2, p3]);
  const sw = img.width;
  const sh = img.height;
  const sdata = img.data;
  const out = new Uint8ClampedArray(w * h * 4);

  for (let y = 0; y < h; y++) {
    const hy0 = H[1] * y + H[2];
    const hy1 = H[4] * y + H[5];
    const hy2 = H[7] * y + H[8];
    for (let x = 0; x < w; x++) {
      const denom = H[6] * x + hy2;
      const sx = (H[0] * x + hy0) / denom;
      const sy = (H[3] * x + hy1) / denom;

      // BORDER_REPLICATE clamping + bilinear sampling
      const cx = Math.max(0, Math.min(sw - 1, sx));
      const cy = Math.max(0, Math.min(sh - 1, sy));
      const x0 = Math.floor(cx);
      const y0 = Math.floor(cy);
      const x1 = Math.min(sw - 1, x0 + 1);
      const y1 = Math.min(sh - 1, y0 + 1);
      const dx = cx - x0;
      const dy = cy - y0;
      const wx0 = 1 - dx;
      const wy0 = 1 - dy;

      const i00 = (y0 * sw + x0) * 4;
      const i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4;
      const i11 = (y1 * sw + x1) * 4;

      const w00 = wx0 * wy0;
      const w10 = dx * wy0;
      const w01 = wx0 * dy;
      const w11 = dx * dy;

      const di = (y * w + x) * 4;
      out[di] = Math.round(sdata[i00] * w00 + sdata[i10] * w10 + sdata[i01] * w01 + sdata[i11] * w11);
      out[di + 1] = Math.round(sdata[i00 + 1] * w00 + sdata[i10 + 1] * w10 + sdata[i01 + 1] * w01 + sdata[i11 + 1] * w11);
      out[di + 2] = Math.round(sdata[i00 + 2] * w00 + sdata[i10 + 2] * w10 + sdata[i01 + 2] * w01 + sdata[i11 + 2] * w11);
      out[di + 3] = 255;
    }
  }

  let crop: RgbaImage = { data: out, width: w, height: h };
  if (h / Math.max(w, 1) >= 1.5) {
    crop = rotateRgba(crop, 90);
  }
  return crop;
}

/**
 * Pad tiny isolated single-symbol crops (e.g. centered dashes '-', footnote '*') up to page median line height
 * using border background color so resizing to H=48 does not stretch a 2px dash into a solid black block.
 */
export function padSmallCrops(
  crops: RgbaImage[],
  bboxes: [number, number, number, number][],
): RgbaImage[] {
  if (crops.length < 3 || crops.length !== bboxes.length) return crops;
  const hs = bboxes.map((b) => Math.max(1, b[3] - b[1])).sort((a, b) => a - b);
  const medH = hs[Math.floor(hs.length / 2)];
  if (medH < 12) return crops;

  const targetH = Math.round(medH);
  const padX = Math.max(2, Math.round(0.2 * medH));

  return crops.map((crop, idx) => {
    const b = bboxes[idx];
    const bh = b[3] - b[1];
    const bw = b[2] - b[0];
    if (
      crop.width > 0 &&
      crop.height > 0 &&
      bh < 0.65 * medH &&
      bw < 0.85 * medH &&
      crop.height < targetH
    ) {
      // Estimate local background from 80th percentile of outer border pixels
      const rs: number[] = [];
      const gs: number[] = [];
      const bs: number[] = [];
      const pushPx = (x: number, y: number) => {
        const p = (y * crop.width + x) * 4;
        rs.push(crop.data[p]);
        gs.push(crop.data[p + 1]);
        bs.push(crop.data[p + 2]);
      };
      for (let x = 0; x < crop.width; x++) {
        pushPx(x, 0);
        pushPx(x, crop.height - 1);
      }
      for (let y = 0; y < crop.height; y++) {
        pushPx(0, y);
        pushPx(crop.width - 1, y);
      }
      rs.sort((a, b) => a - b);
      gs.sort((a, b) => a - b);
      bs.sort((a, b) => a - b);
      const q = Math.min(rs.length - 1, Math.floor(rs.length * 0.8));
      const bgR = rs[q] ?? 255;
      const bgG = gs[q] ?? 255;
      const bgB = bs[q] ?? 255;

      const padY = targetH - crop.height;
      const pt = Math.floor(padY / 2);
      const nw = crop.width + padX * 2;
      const nh = targetH;
      const out = new Uint8ClampedArray(nw * nh * 4);
      for (let i = 0; i < nw * nh; i++) {
        const p = i * 4;
        out[p] = bgR;
        out[p + 1] = bgG;
        out[p + 2] = bgB;
        out[p + 3] = 255;
      }
      for (let y = 0; y < crop.height; y++) {
        const srcRow = y * crop.width * 4;
        const dstRow = ((y + pt) * nw + padX) * 4;
        out.set(crop.data.subarray(srcRow, srcRow + crop.width * 4), dstRow);
      }
      return { data: out, width: nw, height: nh };
    }
    return crop;
  });
}
