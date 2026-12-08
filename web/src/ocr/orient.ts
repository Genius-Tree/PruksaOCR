import * as ort from 'onnxruntime-web';
import {
  cropRectRgba,
  resizeRgba,
  rgbaToChwFloat,
  rotateRgba,
  type RgbaImage,
} from './image';

const ANGLES = [0, 90, 180, 270] as const;

function downscaleMax(img: RgbaImage, maxSide: number): RgbaImage {
  const m = Math.max(img.width, img.height);
  if (m <= maxSide) return img;
  const s = maxSide / m;
  return resizeRgba(img, Math.max(1, Math.floor(img.width * s)), Math.max(1, Math.floor(img.height * s)));
}

async function classifyPageSingle(
  session: ort.InferenceSession,
  img: RgbaImage,
): Promise<{ angle: number; score: number }> {
  const s = 256 / Math.min(img.width, img.height);
  const resized = resizeRgba(img, Math.round(img.width * s), Math.round(img.height * s));
  const cx = Math.floor((resized.width - 224) / 2);
  const cy = Math.floor((resized.height - 224) / 2);
  const crop = cropRectRgba(resized, cx, cy, 224, 224);
  // doc_ori.onnx expects RGB + ImageNet mean/std
  const chw = rgbaToChwFloat(crop, 'rgb', 'imagenet');
  const tensor = new ort.Tensor('float32', chw, [1, 3, 224, 224]);
  try {
    const outMap = await session.run({ [session.inputNames[0]]: tensor });
    const out = outMap[session.outputNames[0]];
    const probs = out.data as Float32Array;
    let bestK = 0;
    let bestV = probs[0];
    for (let k = 1; k < 4; k++) {
      if (probs[k] > bestV) {
        bestV = probs[k];
        bestK = k;
      }
    }
    out.dispose();
    return { angle: ANGLES[bestK], score: bestV };
  } finally {
    tensor.dispose();
  }
}

/**
 * Predict counter-clockwise page rotation (0/90/180/270°) matching `PageOrientation` in `orient.py`,
 * including the tiny-snippet guard (`short < 160` or slender strip `< 220` with AR >= 4).
 */
export async function detectPageOrientation(
  session: ort.InferenceSession,
  img: RgbaImage,
  singlePassMin = 0.92,
  minConf = 0.85,
  margin = 0.05,
): Promise<number> {
  const shortSide = Math.min(img.width, img.height);
  const longSide = Math.max(img.width, img.height);
  if (shortSide < 160 || (shortSide < 220 && longSide / Math.max(shortSide, 1) >= 4.0)) {
    return 0;
  }

  const probe = downscaleMax(img, 1280);
  const first = await classifyPageSingle(session, probe);
  if (first.score >= singlePassMin) return first.angle;

  const uprightScores = async (src: RgbaImage): Promise<Record<number, number>> => {
    const out: Record<number, number> = {};
    for (const a of ANGLES) {
      const r = await classifyPageSingle(session, rotateRgba(src, a));
      out[a] = r.angle === 0 ? r.score : 0;
    }
    return out;
  };

  let scores = await uprightScores(probe);
  const side = scores[90] >= scores[270] ? 90 : 270;
  let stage1 = 0;
  if (scores[side] >= minConf && scores[side] >= Math.max(scores[0], scores[180]) + margin) {
    stage1 = side;
    scores = await uprightScores(rotateRgba(probe, side));
  }
  const flip = scores[180] >= scores[0] + margin && scores[180] >= minConf ? 180 : 0;
  return (stage1 + flip) % 360;
}

/**
 * Classify text line crops as upright (false) or 180° upside-down (true),
 * matching `LineOrientation` (`textline_ori.onnx`, 160x80 RGB ImageNet norm).
 */
export async function detectLineOrientations(
  session: ort.InferenceSession,
  crops: RgbaImage[],
  batchSize = 32,
): Promise<boolean[]> {
  if (crops.length === 0) return [];
  const outFlags: boolean[] = [];
  const planeSize = 3 * 80 * 160;
  const inputName = session.inputNames[0];

  for (let i = 0; i < crops.length; i += batchSize) {
    const part = crops.slice(i, i + batchSize);
    const batchData = new Float32Array(part.length * planeSize);
    for (let b = 0; b < part.length; b++) {
      const resized = resizeRgba(part[b], 160, 80);
      const chw = rgbaToChwFloat(resized, 'rgb', 'imagenet');
      batchData.set(chw, b * planeSize);
    }
    const tensor = new ort.Tensor('float32', batchData, [part.length, 3, 80, 160]);
    try {
      const resMap = await session.run({ [inputName]: tensor });
      const resTensor = resMap[session.outputNames[0]];
      const probs = resTensor.data as Float32Array;
      for (let b = 0; b < part.length; b++) {
        outFlags.push(probs[b * 2 + 1] > probs[b * 2]);
      }
      resTensor.dispose();
    } finally {
      tensor.dispose();
    }
  }
  return outFlags;
}
