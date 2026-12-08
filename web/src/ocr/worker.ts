import * as ort from 'onnxruntime-web';
import {
  clearModelCache,
  CORE_MODELS,
  fetchModelBytes,
  getModelCacheStatus,
  MODEL_SPECS,
} from './modelCache';
import { cropQuad, enhanceMobilePhoto, padSmallCrops, rotateRgba, type RgbaImage } from './image';
import { detectTextLines, type Quad } from './det';
import { detectLineOrientations, detectPageOrientation } from './orient';
import { recognizeLines } from './rec';
import {
  auditThaiIdAndDates,
  CTCAnalyzer,
  detectGlareOcclusion,
  materializeLineAudit,
} from './audit';
import { auditSlipAndQr } from './qrAudit';
import {
  assignLinesToBlocks,
  detectLayoutV4,
  fillMissingOrder,
  filterBadLines,
  formatBlockMarkdown,
  promoteTextRichFigures,
  rowMajorGeneric,
  sortBlockLines,
  xyCutBlocks,
  type RawBlock,
} from './layoutV4';
import type {
  AuditSpan,
  AuditSummary,
  ExecutionBackend,
  ModelId,
  OcrBlock,
  OcrLine,
  OcrOptions,
  OcrPageResult,
  WorkerEvent,
  WorkerRequest,
} from './types';

// Configure self-hosted WASM path relative to app base (works on GitHub Pages `/PruksaOCR/` and local dev `/`)
const baseUrl = import.meta.env.BASE_URL || '/';
ort.env.wasm.wasmPaths = `${baseUrl}ort/`;
// Single-thread WASM SIMD works on GitHub Pages without COOP/COEP headers & avoids CORP conflicts with HF CDN
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.logLevel = 'error';

interface LoadedModel {
  session: ort.InferenceSession;
  backend: ExecutionBackend;
}

const sessions = new Map<ModelId, LoadedModel>();
let charset: string[] | null = null;
let analyzer: CTCAnalyzer | null = null;
let webgpuChecked = false;
let webgpuSupported = false;

function post(msg: WorkerEvent, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, transfer);
  } else {
    (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg);
  }
}

async function checkWebGpuSupport(): Promise<boolean> {
  if (webgpuChecked) return webgpuSupported;
  webgpuChecked = true;
  try {
    const nav = navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown | null> };
    };
    if (nav.gpu && typeof nav.gpu.requestAdapter === 'function') {
      const adapter = await nav.gpu.requestAdapter();
      webgpuSupported = Boolean(adapter);
    }
  } catch {
    webgpuSupported = false;
  }
  return webgpuSupported;
}

async function createSessionSafe(
  id: ModelId,
  bytes: Uint8Array,
  preferred: ExecutionBackend,
): Promise<LoadedModel> {
  // Small dynamic-width models (rec, ori) are consistently faster & more reliable on WASM SIMD;
  // allow WebGPU only when explicitly requested and adapter exists, falling back cleanly to WASM.
  const tryWebGpu = preferred === 'webgpu' && (await checkWebGpuSupport()) && (id === 'det.onnx' || id === 'layout_v4.onnx');

  if (tryWebGpu) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu', 'wasm'],
        graphOptimizationLevel: 'all',
      });
      return { session, backend: 'webgpu' };
    } catch {
      // Fall back cleanly to WASM SIMD
    }
  }

  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { session, backend: 'wasm' };
}

async function ensureModels(
  ids: ModelId[],
  backend: ExecutionBackend,
): Promise<ExecutionBackend> {
  const missing: ModelId[] = [];
  for (const id of ids) {
    if (id === 'rec_charset.json') {
      if (!charset) missing.push(id);
    } else {
      const cur = sessions.get(id);
      if (!cur || (backend === 'webgpu' && cur.backend !== 'webgpu' && (id === 'det.onnx' || id === 'layout_v4.onnx'))) {
        missing.push(id);
      }
    }
  }

  if (missing.length > 0) {
    const totalExpected = missing.reduce((s, id) => s + MODEL_SPECS[id].expectedBytes, 0);
    let completedBytes = 0;

    for (const id of missing) {
      const spec = MODEL_SPECS[id];
      const bytes = await fetchModelBytes(id, (loaded, total) => {
        const frac = Math.min(1, (completedBytes + loaded) / Math.max(1, totalExpected));
        post({
          type: 'download-progress',
          model: id,
          label: spec.label,
          loaded,
          total,
          overallFraction: frac,
        });
      });
      completedBytes += spec.expectedBytes;

      if (id === 'rec_charset.json') {
        const decoded = new TextDecoder('utf-8').decode(bytes);
        const parsed = JSON.parse(decoded) as { chars: string[] };
        charset = parsed.chars;
        analyzer = new CTCAnalyzer(charset);
      } else {
        const prev = sessions.get(id);
        if (prev) {
          try {
            await prev.session.release();
          } catch {
            // ignore release error
          }
        }
        const loaded = await createSessionSafe(id, bytes, backend);
        sessions.set(id, loaded);
      }
    }
  }

  const models = await getModelCacheStatus();
  post({ type: 'cache-status', models, webgpuAvailable: await checkWebGpuSupport() });

  const detLoaded = sessions.get('det.onnx');
  return detLoaded?.backend ?? 'wasm';
}

function quadBbox(q: Quad): [number, number, number, number] {
  return [
    Math.min(q[0][0], q[1][0], q[2][0], q[3][0]),
    Math.min(q[0][1], q[1][1], q[2][1], q[3][1]),
    Math.max(q[0][0], q[1][0], q[2][0], q[3][0]),
    Math.max(q[0][1], q[1][1], q[2][1], q[3][1]),
  ];
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

const SEV_RANK: Record<string, number> = { high: 0, medium: 1, low: 2 };

interface InternalLine extends OcrLine {
  _flipped: boolean;
}

async function runOcrJob(
  jobId: number,
  inputImg: RgbaImage,
  options: OcrOptions,
): Promise<{ result: OcrPageResult; rotatedImg: RgbaImage | null }> {
  const timings: Record<string, number> = {};
  let t0 = performance.now();
  const tick = (name: string) => {
    const now = performance.now();
    timings[name] = Math.round((now - t0) * 10) / 10;
    t0 = now;
  };

  const needed: ModelId[] = [...CORE_MODELS];
  if (options.readingOrder === 'layout') {
    needed.push('layout_v4.onnx');
  }

  post({ type: 'stage', jobId, stage: 'models', detail: 'เตรียมโมเดล ONNX (แคชใน Browser)...' });
  const backendUsed = await ensureModels(needed, options.backend);
  tick('load_models_ms');

  const docOriSess = sessions.get('doc_ori.onnx')!.session;
  const detSess = sessions.get('det.onnx')!.session;
  const lineOriSess = sessions.get('textline_ori.onnx')!.session;
  const recSess = sessions.get('rec.onnx')!.session;
  const layoutSess = options.readingOrder === 'layout' ? sessions.get('layout_v4.onnx')?.session : undefined;

  let img = inputImg;
  let angle = 0;

  if (options.mobileEnhance) {
    post({ type: 'stage', jobId, stage: 'enhance', detail: 'ปรับแสงและความคมชัดภาพถ่ายมือถือ...' });
    img = enhanceMobilePhoto(img);
    tick('enhance_ms');
  }

  if (options.autoRotate) {
    post({ type: 'stage', jobId, stage: 'rotate', detail: 'ตรวจทิศทางหน้าเอกสาร (0/90/180/270°)...' });
    angle = await detectPageOrientation(docOriSess, img);
    if (angle !== 0) {
      img = rotateRgba(img, angle);
    }
    tick('rotate_ms');
  }

  const runDetRec = async (
    pageImg: RgbaImage,
  ): Promise<{ blocks: RawBlock[]; lines: InternalLine[]; emptyDrops: [number, number, number, number][] }> => {
    let rawBlocks: RawBlock[] = [];
    if (layoutSess) {
      post({ type: 'stage', jobId, stage: 'layout', detail: 'วิเคราะห์โครงสร้างหน้าด้วย PP-DocLayoutV4 (D²RO)...' });
      rawBlocks = await detectLayoutV4(layoutSess, pageImg);
      tick('layout_ms');
    }

    post({ type: 'stage', jobId, stage: 'det', detail: 'ตรวจจับกรอบบรรทัดข้อความ (PP-OCRv6 DBNet)...' });
    const quads = await detectTextLines(detSess, pageImg);
    tick('det_ms');

    if (quads.length === 0) {
      return { blocks: rawBlocks, lines: [], emptyDrops: [] };
    }

    post({
      type: 'stage',
      jobId,
      stage: 'ocr',
      detail: `อ่านข้อความ ${quads.length} บรรทัดด้วย SVTR_LCNet + CTC...`,
    });
    const bboxes = quads.map(quadBbox);
    const horizHs = bboxes
      .filter((b) => b[2] - b[0] >= b[3] - b[1] && b[3] - b[1] > 0)
      .map((b) => b[3] - b[1])
      .sort((a, b) => a - b);
    const medLineH = horizHs.length >= 3 ? horizHs[Math.floor(horizHs.length / 2)] : null;
    let crops = quads.map((q, idx) => {
      const b = bboxes[idx];
      const bw = Math.max(1, b[2] - b[0]);
      const bh = Math.max(1, b[3] - b[1]);
      const allowRot90 = medLineH === null || bh > 1.65 * medLineH || bh / bw >= 2.6;
      return cropQuad(pageImg, q, allowRot90);
    });
    crops = padSmallCrops(crops, bboxes);

    const oriFlags = await detectLineOrientations(lineOriSess, crops);
    for (let i = 0; i < crops.length; i++) {
      if (oriFlags[i]) {
        crops[i] = rotateRgba(crops[i], 180);
      }
    }

    const recResults = await recognizeLines(
      recSess,
      crops,
      charset!,
      options.audit ? analyzer : null,
      options.lineFlip,
    );
    tick('ocr_ms');

    const lines: InternalLine[] = [];
    const emptyDrops: [number, number, number, number][] = [];

    for (let i = 0; i < quads.length; i++) {
      const r = recResults[i];
      const bbox = bboxes[i];
      const poly: [number, number][] = quads[i].map(([x, y]) => [round1(x), round1(y)]);
      if (!r.text) {
        if (options.audit) emptyDrops.push(bbox);
        continue;
      }
      const lineIdx = lines.length;
      const flipped = Boolean(oriFlags[i] !== r.flipped180);
      const lineAudit =
        options.audit && r.rawAudit
          ? materializeLineAudit(r.rawAudit, poly, lineIdx, flipped)
          : null;
      lines.push({
        id: lineIdx,
        text: r.text,
        confidence: round4(r.prodConf),
        char_confidence: round4(r.charConf),
        bbox: [round1(bbox[0]), round1(bbox[1]), round1(bbox[2]), round1(bbox[3])],
        poly,
        audit: lineAudit,
        _flipped: flipped,
      });
    }

    return { blocks: rawBlocks, lines, emptyDrops };
  };

  let { blocks: rawBlocks, lines, emptyDrops } = await runDetRec(img);

  // Self-verifying 180° page-flip consensus guard (exact match to pipeline.py)
  if (options.autoRotate) {
    const subLines = lines.filter((l) => l.text.trim().length >= 4);
    if (subLines.length >= 4) {
      const flippedRatio = subLines.filter((l) => l._flipped).length / subLines.length;
      if (flippedRatio >= 0.7) {
        post({ type: 'stage', jobId, stage: 'rotate', detail: 'พบหน้ากลับหัว 180° — กำลังหมุนและอ่านใหม่...' });
        img = rotateRgba(img, 180);
        angle = (angle + 180) % 360;
        const rerun = await runDetRec(img);
        rawBlocks = rerun.blocks;
        lines = rerun.lines;
        emptyDrops = rerun.emptyDrops;
      }
    }
  }

  // Filter nested mark speckles & edge noise
  const filteredLines = filterBadLines(lines, img.width, img.height) as InternalLine[];
  // Re-index line ids cleanly after filtering
  filteredLines.forEach((l, idx) => {
    l.id = idx;
    if (l.audit) {
      for (const sp of l.audit.spans) sp.line_id = idx;
    }
  });

  // Reading order & block assembly
  let orderedBlocks: RawBlock[];
  let orderedLineIds: number[] = [];

  if (options.readingOrder === 'layout' && rawBlocks.length > 0) {
    const orphans = assignLinesToBlocks(filteredLines, rawBlocks);
    if (orphans.length > 0) {
      rawBlocks.push(...orphans);
      fillMissingOrder(rawBlocks);
    }
    promoteTextRichFigures(rawBlocks, filteredLines, img.width * img.height);
    orderedBlocks = rawBlocks.slice().sort((a, b) => (a.order ?? 1e9) - (b.order ?? 1e9));
    for (const b of orderedBlocks) {
      b.lineIds = sortBlockLines(b.lineIds, filteredLines, b.label !== 'table');
      orderedLineIds.push(...b.lineIds);
    }
  } else if (options.readingOrder === 'xycut') {
    // Build lightweight line blocks and apply column-aware recursive XY-Cut
    const lineBlocks: RawBlock[] = filteredLines.map((l, idx) => ({
      label: 'text',
      score: l.char_confidence,
      bbox: l.bbox,
      order: null,
      lineIds: [idx],
    }));
    const cut = xyCutBlocks(lineBlocks, 4, Math.max(16, img.width * 0.018));
    orderedLineIds = cut.flatMap((b) => b.lineIds);
    orderedBlocks =
      orderedLineIds.length > 0
        ? [
            {
              label: 'text',
              score: 1.0,
              bbox: [0, 0, img.width, img.height],
              order: 1,
              lineIds: orderedLineIds,
            },
          ]
        : [];
  } else {
    // Rows mode: snowball-proof horizontal row-major across full page (best for tables/slips/ledgers)
    orderedLineIds = sortBlockLines(
      filteredLines.map((_, idx) => idx),
      filteredLines,
      false,
    );
    orderedBlocks =
      orderedLineIds.length > 0
        ? [
            {
              label: 'text',
              score: 1.0,
              bbox: [0, 0, img.width, img.height],
              order: 1,
              lineIds: orderedLineIds,
            },
          ]
        : [];
  }

  // Build final reading-ordered lines array and blocks
  const remap = new Map<number, number>();
  const finalLines: OcrLine[] = [];
  for (const oldIdx of orderedLineIds) {
    const l = filteredLines[oldIdx];
    const newId = finalLines.length;
    remap.set(oldIdx, newId);
    const clonedAudit = l.audit
      ? {
          ...l.audit,
          spans: l.audit.spans.map((sp) => ({ ...sp, line_id: newId })),
        }
      : null;
    finalLines.push({
      id: newId,
      text: l.text,
      confidence: l.confidence,
      char_confidence: l.char_confidence,
      bbox: l.bbox,
      poly: l.poly,
      audit: clonedAudit,
    });
  }
  // Ensure any remaining unassigned line is still preserved
  for (let i = 0; i < filteredLines.length; i++) {
    if (!remap.has(i)) {
      const l = filteredLines[i];
      const newId = finalLines.length;
      remap.set(i, newId);
      finalLines.push({
        id: newId,
        text: l.text,
        confidence: l.confidence,
        char_confidence: l.char_confidence,
        bbox: l.bbox,
        poly: l.poly,
        audit: l.audit
          ? { ...l.audit, spans: l.audit.spans.map((sp) => ({ ...sp, line_id: newId })) }
          : null,
      });
    }
  }

  const outBlocks: OcrBlock[] = [];
  const mdParts: string[] = [];

  for (let k = 0; k < orderedBlocks.length; k++) {
    const b = orderedBlocks[k];
    const mappedIds = b.lineIds.map((oldId) => remap.get(oldId)!).filter((v) => v !== undefined);
    const blockText = mappedIds.map((id) => finalLines[id].text).filter(Boolean).join('\n');
    const mdPart = formatBlockMarkdown(b, blockText);
    if (mdPart) mdParts.push(mdPart);
    outBlocks.push({
      id: k,
      label: b.label,
      score: round4(b.score),
      bbox: [round1(b.bbox[0]), round1(b.bbox[1]), round1(b.bbox[2]), round1(b.bbox[3])],
      order: b.order,
      text: blockText,
      line_ids: mappedIds,
    });
  }

  // Row-joined plain text for clean copy-paste (joins segments on the same visual row with spaces)
  const plainText = buildReadableText(finalLines, options.readingOrder, img.width);
  const markdown = mdParts.length > 0 ? mdParts.join('\n\n') : plainText;
  tick('merge_ms');

  // Zero-Halu Audit aggregation
  let auditIssues: AuditSpan[] = [];
  let qrCodes: OcrPageResult['qr_codes'] = [];
  let auditSummary: AuditSummary = {
    total_lines: finalLines.length,
    numeric_lines: 0,
    flagged_lines: 0,
    flagged_numeric_lines: 0,
    review_rate_pct: 0,
    numeric_review_rate_pct: 0,
    total_issues: 0,
    high_severity_issues: 0,
    issues_by_kind: {},
    suggested_fixes: 0,
    qr_codes_decoded: 0,
    qr_codes_crc_verified: 0,
  };

  if (options.audit) {
    post({
      type: 'stage',
      jobId,
      stage: 'audit',
      detail: 'ตรวจ Zero-Halu Audit (CTC Margins, Mod-11, BE/CE, Glare, BOT Mini-QR CRC16)...',
    });

    const lineToBlock = new Map<number, number>();
    for (const b of outBlocks) {
      for (const lid of b.line_ids) lineToBlock.set(lid, b.id);
    }

    for (const l of finalLines) {
      const a = l.audit;
      if (!a) continue;
      const bid = lineToBlock.get(l.id) ?? null;
      for (const sp of a.spans) sp.block_id = bid;
      if (a.needs_review) {
        if (a.spans.length > 0) {
          auditIssues.push(...a.spans);
        } else {
          auditIssues.push({
            kind: 'low_line_confidence',
            severity: 'medium',
            bbox: [...l.bbox],
            text: l.text,
            message: a.reasons.join('; ') || `risk=${a.risk_score.toFixed(2)}`,
            candidates: [],
            line_id: l.id,
            block_id: bid,
          });
        }
      }
    }

    // Empty recognition drops not covered by any kept line
    for (const ed of emptyDrops) {
      const cx = 0.5 * (ed[0] + ed[2]);
      const cy = 0.5 * (ed[1] + ed[3]);
      const covered = finalLines.some(
        (l) => cx >= l.bbox[0] - 2 && cx <= l.bbox[2] + 2 && cy >= l.bbox[1] - 2 && cy <= l.bbox[3] + 2,
      );
      if (!covered) {
        auditIssues.push({
          kind: 'empty_recognition',
          severity: 'high',
          bbox: [round1(ed[0]), round1(ed[1]), round1(ed[2]), round1(ed[3])],
          text: '',
          message: 'ตรวจพบกล่องข้อความแต่อ่านค่าไม่ได้ — อาจมีตัวเลขหรือข้อความตกหล่น',
          candidates: [],
        });
      }
    }

    // Glare occlusion
    const glareIssues = detectGlareOcclusion(img, finalLines);
    auditIssues.push(...glareIssues);

    // Bilingual BE/CE date cross-check
    const dateIssues = auditThaiIdAndDates(finalLines);
    auditIssues.push(...dateIssues);

    // BOT Slip Mini-QR & PromptPay EMVCo CRC-16 cross-verification
    const qrRes = auditSlipAndQr(img, finalLines);
    qrCodes = qrRes.qrs;
    auditIssues.push(...qrRes.issues);

    auditIssues.sort((a, b) => {
      const sr = (SEV_RANK[a.severity] ?? 9) - (SEV_RANK[b.severity] ?? 9);
      if (sr !== 0) return sr;
      return a.bbox[1] !== b.bbox[1] ? a.bbox[1] - b.bbox[1] : a.bbox[0] - b.bbox[0];
    });

    const nLines = finalLines.length;
    const nNum = finalLines.filter((l) => l.audit?.has_numeric).length;
    const nFlag = finalLines.filter((l) => l.audit?.needs_review).length;
    const nFlagNum = finalLines.filter((l) => l.audit?.needs_review && l.audit?.has_numeric).length;
    const issuesByKind: Record<string, number> = {};
    for (const sp of auditIssues) {
      issuesByKind[sp.kind] = (issuesByKind[sp.kind] ?? 0) + 1;
    }

    auditSummary = {
      total_lines: nLines,
      numeric_lines: nNum,
      flagged_lines: nFlag,
      flagged_numeric_lines: nFlagNum,
      review_rate_pct: nLines > 0 ? Math.round((10000 * nFlag) / nLines) / 100 : 0,
      numeric_review_rate_pct: nNum > 0 ? Math.round((10000 * nFlagNum) / nNum) / 100 : 0,
      total_issues: auditIssues.length,
      high_severity_issues: auditIssues.filter((s) => s.severity === 'high').length,
      issues_by_kind: issuesByKind,
      suggested_fixes: finalLines.filter((l) => Boolean(l.audit?.suggested_fix)).length,
      qr_codes_decoded: qrCodes.length,
      qr_codes_crc_verified: qrCodes.filter((q) => q.parsed?.crc_valid).length,
    };
    tick('audit_ms');
  }

  return {
    result: {
      width: img.width,
      height: img.height,
      rotation: angle,
      backendUsed,
      readingOrderUsed: options.readingOrder,
      markdown,
      plainText,
      lines: finalLines,
      blocks: outBlocks,
      audit_issues: auditIssues,
      audit_summary: auditSummary,
      qr_codes: qrCodes,
      timings,
    },
    rotatedImg: angle !== 0 ? img : null,
  };
}

/**
 * In 'rows' mode, join horizontally adjacent segments on the same visual row with `  `,
 * while keeping distant low-confidence background noise (e.g. portrait photo height ruler
 * far across an ID card) separated with ` | ` instead of fusing directly onto Thai sentences.
 */
function buildReadableText(lines: OcrLine[], mode: string, pageWidth: number): string {
  if (lines.length === 0) return '';
  if (mode !== 'rows') {
    return lines.map((l) => l.text).join('\n');
  }
  const ordered = rowMajorGeneric(lines, (l) => l.bbox, 0.35);
  const outRows: string[] = [];
  let curRow: OcrLine[] = [ordered[0]];

  const formatRow = (row: OcrLine[]): string => {
    let acc = row[0].text;
    for (let k = 1; k < row.length; k++) {
      const gap = row[k].bbox[0] - row[k - 1].bbox[2];
      const sep = gap > Math.max(80, pageWidth * 0.12) ? '   |   ' : '  ';
      acc += sep + row[k].text;
    }
    return acc;
  };

  for (let i = 1; i < ordered.length; i++) {
    const prev = curRow[curRow.length - 1];
    const cur = ordered[i];
    const bh = Math.max(1, cur.bbox[3] - cur.bbox[1]);
    const ph = Math.max(1, prev.bbox[3] - prev.bbox[1]);
    const ov = Math.min(cur.bbox[3], prev.bbox[3]) - Math.max(cur.bbox[1], prev.bbox[1]);
    const sameRow = ov >= 0.45 * Math.min(bh, ph) && cur.bbox[0] >= prev.bbox[2] - 0.3 * Math.min(bh, ph);
    if (sameRow) {
      curRow.push(cur);
    } else {
      outRows.push(formatRow(curRow));
      curRow = [cur];
    }
  }
  outRows.push(formatRow(curRow));
  return outRows.join('\n');
}

// Serialize jobs so ONNX Runtime Web sessions never execute concurrently
let jobQueue = Promise.resolve();

self.addEventListener('message', (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  jobQueue = jobQueue.then(async () => {
    try {
      if (msg.type === 'status') {
        const models = await getModelCacheStatus();
        post({ type: 'cache-status', models, webgpuAvailable: await checkWebGpuSupport() });
      } else if (msg.type === 'clear-cache') {
        for (const loaded of sessions.values()) {
          try {
            await loaded.session.release();
          } catch {
            // ignore
          }
        }
        sessions.clear();
        charset = null;
        analyzer = null;
        await clearModelCache();
        const models = await getModelCacheStatus();
        post({ type: 'cache-status', models, webgpuAvailable: await checkWebGpuSupport() });
      } else if (msg.type === 'preload') {
        const ids: ModelId[] = [...CORE_MODELS];
        if (msg.includeLayout) ids.push('layout_v4.onnx');
        await ensureModels(ids, msg.backend);
      } else if (msg.type === 'ocr') {
        const rgba = new Uint8ClampedArray(msg.rgbaBuffer);
        const { result, rotatedImg } = await runOcrJob(
          msg.jobId,
          { data: rgba, width: msg.width, height: msg.height },
          msg.options,
        );
        if (rotatedImg) {
          const copy = new Uint8ClampedArray(rotatedImg.data);
          const buf = copy.buffer as ArrayBuffer;
          post({ type: 'result', jobId: msg.jobId, result, rotatedRgba: buf }, [buf]);
        } else {
          post({ type: 'result', jobId: msg.jobId, result });
        }
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      post({
        type: 'error',
        jobId: msg.type === 'ocr' ? msg.jobId : undefined,
        message,
      });
    }
  });
});
