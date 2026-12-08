import type { ModelCacheStatus, ModelId } from './types';

const CACHE_NAME = 'pruksaocr-models-v1';

export interface ModelSpec {
  id: ModelId;
  label: string;
  url: string;
  expectedBytes: number;
  optional?: boolean;
}

export const MODEL_SPECS: Record<ModelId, ModelSpec> = {
  'rec_charset.json': {
    id: 'rec_charset.json',
    label: 'Thai Grapheme Charset',
    url: 'https://huggingface.co/Remtir/AksonOCR-Lite/resolve/main/rec_charset.json',
    expectedBytes: 27_824,
  },
  'rec.onnx': {
    id: 'rec.onnx',
    label: 'Thai Text Recognizer (SVTR_LCNet)',
    url: 'https://huggingface.co/Remtir/AksonOCR-Lite/resolve/main/rec.onnx',
    expectedBytes: 4_504_579,
  },
  'det.onnx': {
    id: 'det.onnx',
    label: 'Text Line Detector (PP-OCRv6 DBNet)',
    url: 'https://huggingface.co/Remtir/AksonOCR-Lite/resolve/main/det.onnx',
    expectedBytes: 62_034_644,
  },
  'doc_ori.onnx': {
    id: 'doc_ori.onnx',
    label: 'Page Orientation (0/90/180/270°)',
    url: 'https://huggingface.co/Remtir/AksonOCR-Lite/resolve/main/doc_ori.onnx',
    expectedBytes: 6_788_069,
  },
  'textline_ori.onnx': {
    id: 'textline_ori.onnx',
    label: 'Line Orientation (0/180°)',
    url: 'https://huggingface.co/Remtir/AksonOCR-Lite/resolve/main/textline_ori.onnx',
    expectedBytes: 6_777_816,
  },
  'layout_v4.onnx': {
    id: 'layout_v4.onnx',
    label: 'PP-DocLayoutV4 (D²RO Multi-Column)',
    url: 'https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/main/inference.onnx',
    expectedBytes: 136_864_450,
    optional: true,
  },
};

export const CORE_MODELS: ModelId[] = [
  'rec_charset.json',
  'rec.onnx',
  'textline_ori.onnx',
  'doc_ori.onnx',
  'det.onnx',
];

async function openModelCache(): Promise<Cache | null> {
  if (typeof caches === 'undefined') return null;
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

export async function getModelCacheStatus(): Promise<ModelCacheStatus[]> {
  const cache = await openModelCache();
  const list = Object.values(MODEL_SPECS);
  const statuses: ModelCacheStatus[] = [];
  for (const spec of list) {
    let cached = false;
    if (cache) {
      try {
        const hit = await cache.match(spec.url);
        cached = Boolean(hit);
      } catch {
        cached = false;
      }
    }
    statuses.push({
      id: spec.id,
      label: spec.label,
      bytes: spec.expectedBytes,
      cached,
      optional: spec.optional,
    });
  }
  return statuses;
}

export async function clearModelCache(): Promise<void> {
  if (typeof caches !== 'undefined') {
    await caches.delete(CACHE_NAME);
  }
}

/**
 * Fetch model bytes from Cache API if cached, else stream directly from Hugging Face Hub CDN
 * with byte-level progress reporting and persist in Cache API for future offline runs.
 */
export async function fetchModelBytes(
  id: ModelId,
  onProgress?: (loaded: number, total: number) => void,
): Promise<Uint8Array> {
  const spec = MODEL_SPECS[id];
  const cache = await openModelCache();

  if (cache) {
    try {
      const hit = await cache.match(spec.url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        if (buf.byteLength > 0) {
          onProgress?.(buf.byteLength, buf.byteLength);
          return new Uint8Array(buf);
        }
      }
    } catch {
      // Cache read failed; fall through to network fetch
    }
  }

  const resp = await fetch(spec.url, { mode: 'cors', credentials: 'omit' });
  if (!resp.ok) {
    throw new Error(`ดาวน์โหลดโมเดล ${spec.id} ไม่สำเร็จ (HTTP ${resp.status})`);
  }

  const headerLen = Number(resp.headers.get('content-length') || 0);
  const total = headerLen > 0 ? headerLen : spec.expectedBytes;

  let bytes: Uint8Array;
  if (resp.body) {
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    let lastEmit = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastEmit >= 80 || loaded >= total) {
          onProgress?.(loaded, Math.max(total, loaded));
          lastEmit = now;
        }
      }
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
    onProgress?.(loaded, loaded);
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
    onProgress?.(bytes.byteLength, bytes.byteLength);
  }

  if (cache) {
    try {
      const storeResp = new Response(bytes.slice().buffer, {
        status: 200,
        headers: {
          'Content-Type': id.endsWith('.json')
            ? 'application/json; charset=utf-8'
            : 'application/octet-stream',
          'Content-Length': String(bytes.byteLength),
        },
      });
      await cache.put(spec.url, storeResp);
    } catch {
      // Storage quota exceeded or private browsing — keep in memory only
    }
  }

  return bytes;
}
