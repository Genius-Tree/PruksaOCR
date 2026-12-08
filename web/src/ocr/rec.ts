import * as ort from 'onnxruntime-web';
import { resizeRgba, rgbaToChwFloat, rotateRgba, type RgbaImage } from './image';
import type { CTCAnalyzer, RawLineAudit } from './audit';
import type { LineFlipMode } from './types';

const REC_H = 48;
const REC_MAX_W = 3200;
const REC_BUCKET = 16;
const REC_BUDGET = 2_000_000;

export interface RecLineResult {
  text: string;
  prodConf: number;
  charConf: number;
  rawAudit: RawLineAudit | null;
  flipped180: boolean;
}

interface SingleRunRes {
  text: string;
  prodConf: number;
  charConf: number;
  rawAudit: RawLineAudit | null;
}

function prepRecCrop(crop: RgbaImage): { chw: Float32Array; w: number } {
  const w = Math.min(REC_MAX_W, Math.max(8, Math.ceil((REC_H * crop.width) / Math.max(crop.height, 1))));
  const resized = resizeRgba(crop, w, REC_H);
  // CRITICAL: rec.onnx expects BGR + ((x/255 - 0.5)/0.5)
  const chw = rgbaToChwFloat(resized, 'bgr', 'half');
  return { chw, w };
}

function decodeGreedy(
  probs: Float32Array,
  T: number,
  V: number,
  chars: string[],
): { text: string; prodConf: number; charConf: number } {
  const txt: string[] = [];
  const confs: number[] = [];
  let prev = 0;

  for (let t = 0; t < T; t++) {
    const off = t * V;
    let bestC = 0;
    let bestP = probs[off];
    for (let c = 1; c < V; c++) {
      const v = probs[off + c];
      if (v > bestP) {
        bestP = v;
        bestC = c;
      }
    }
    if (bestC !== prev && bestC !== 0) {
      txt.push(chars[bestC] ?? '');
      confs.push(bestP);
    }
    prev = bestC;
  }

  if (confs.length === 0) {
    return { text: '', prodConf: 0, charConf: 0 };
  }
  let prod = 1;
  let logSum = 0;
  for (const q of confs) {
    prod *= q;
    logSum += Math.log(Math.max(1e-12, Math.min(1, q)));
  }
  return {
    text: txt.join(''),
    prodConf: prod,
    charConf: Math.exp(logSum / confs.length),
  };
}

async function runRecBatch(
  session: ort.InferenceSession,
  crops: RgbaImage[],
  chars: string[],
  analyzer: CTCAnalyzer | null,
): Promise<SingleRunRes[]> {
  const prepped = crops.map(prepRecCrop);
  const groups = new Map<number, number[]>();
  for (let i = 0; i < prepped.length; i++) {
    const bucketW = Math.ceil(prepped[i].w / REC_BUCKET) * REC_BUCKET;
    const arr = groups.get(bucketW);
    if (arr) arr.push(i);
    else groups.set(bucketW, [i]);
  }

  const out: SingleRunRes[] = new Array(crops.length);
  const inputName = session.inputNames[0];

  for (const [W, idxs] of groups.entries()) {
    const step = Math.max(1, Math.min(24, Math.floor(REC_BUDGET / (REC_H * W))));
    for (let s = 0; s < idxs.length; s += step) {
      const part = idxs.slice(s, s + step);
      const n = part.length;
      const batch = new Float32Array(n * 3 * REC_H * W);
      const hw = REC_H * W;
      for (let b = 0; b < n; b++) {
        const k = part[b];
        const src = prepped[k].chw;
        const sw = prepped[k].w;
        const srcHW = REC_H * sw;
        const baseDst = b * 3 * hw;
        for (let c = 0; c < 3; c++) {
          const cSrc = c * srcHW;
          const cDst = baseDst + c * hw;
          for (let y = 0; y < REC_H; y++) {
            batch.set(src.subarray(cSrc + y * sw, cSrc + (y + 1) * sw), cDst + y * W);
          }
        }
      }

      const tensor = new ort.Tensor('float32', batch, [n, 3, REC_H, W]);
      try {
        const outMap = await session.run({ [inputName]: tensor });
        const outTensor = outMap[session.outputNames[0]];
        const raw = outTensor.data as Float32Array;
        const totalT = outTensor.dims[1];
        const V = outTensor.dims[2];
        const stride = totalT * V;

        for (let b = 0; b < n; b++) {
          const k = part[b];
          const T = Math.max(1, Math.min(totalT, Math.ceil((prepped[k].w / W) * totalT)));
          const slice = raw.subarray(b * stride, b * stride + T * V);
          const { text, prodConf, charConf } = decodeGreedy(slice, T, V, chars);
          const rawAudit = analyzer ? analyzer.analyze(slice, T, V, text) : null;
          out[k] = { text, prodConf, charConf, rawAudit };
        }
        outTensor.dispose();
      } finally {
        tensor.dispose();
      }
    }
  }

  return out;
}

/**
 * Recognize text lines with exact SVTR_LCNet bucketed batching + optional 180° re-read (`auto` / `always` / `off`).
 */
export async function recognizeLines(
  session: ort.InferenceSession,
  crops: RgbaImage[],
  chars: string[],
  analyzer: CTCAnalyzer | null,
  flipMode: LineFlipMode = 'auto',
  flipMargin = 0.05,
): Promise<RecLineResult[]> {
  if (crops.length === 0) return [];

  if (flipMode === 'off') {
    const res = await runRecBatch(session, crops, chars, analyzer);
    return res.map((r) => ({ ...r, flipped180: false }));
  }

  if (flipMode === 'auto') {
    const upright = await runRecBatch(session, crops, chars, analyzer);
    const needFlip: number[] = [];
    for (let i = 0; i < upright.length; i++) {
      const r = upright[i];
      if (!r.text || r.charConf < 0.92 || (r.rawAudit !== null && r.rawAudit.min_char_conf < 0.72)) {
        needFlip.push(i);
      }
    }
    const out: RecLineResult[] = upright.map((r) => ({ ...r, flipped180: false }));
    if (needFlip.length === 0) return out;

    const flippedCrops = needFlip.map((i) => rotateRgba(crops[i], 180));
    const flippedRes = await runRecBatch(session, flippedCrops, chars, analyzer);
    for (let j = 0; j < needFlip.length; j++) {
      const idx = needFlip[j];
      const a = upright[idx];
      const b = flippedRes[j];
      const useB =
        Boolean(b.text) &&
        (!a.text ||
          Math.log(Math.max(b.charConf, 1e-12)) > Math.log(Math.max(a.charConf, 1e-12)) + flipMargin);
      if (useB) {
        out[idx] = { ...b, flipped180: true };
      }
    }
    return out;
  }

  // flipMode === 'always'
  const allCrops = crops.concat(crops.map((c) => rotateRgba(c, 180)));
  const res = await runRecBatch(session, allCrops, chars, analyzer);
  const n = crops.length;
  const out: RecLineResult[] = [];
  for (let i = 0; i < n; i++) {
    const a = res[i];
    const b = res[n + i];
    const useB =
      Boolean(b.text) &&
      (!a.text ||
        Math.log(Math.max(b.charConf, 1e-12)) > Math.log(Math.max(a.charConf, 1e-12)) + flipMargin);
    out.push(useB ? { ...b, flipped180: true } : { ...a, flipped180: false });
  }
  return out;
}
