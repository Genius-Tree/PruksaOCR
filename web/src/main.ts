import { hitTestLine, renderDocumentCanvas, type OverlayMode } from './canvasOverlay';
import { loadPdfFromFile, renderPdfPageToImageData, type LoadedPdf } from './pdf';
import type {
  ExecutionBackend,
  LineFlipMode,
  ModelCacheStatus,
  OcrOptions,
  OcrPageResult,
  ReadingOrderMode,
  WorkerEvent,
  WorkerRequest,
} from './ocr/types';

// ------------------------------------------------------------------ DOM Refs
const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

const themeToggleBtn = $<HTMLButtonElement>('theme-toggle');
const dropZone = $<HTMLDivElement>('drop-zone');
const fileInput = $<HTMLInputElement>('file-input');
const readingOrderSelect = $<HTMLSelectElement>('reading-order-select');
const backendSelect = $<HTMLSelectElement>('backend-select');
const optAudit = $<HTMLInputElement>('opt-audit');
const optMobileEnhance = $<HTMLInputElement>('opt-mobile-enhance');
const optRotate = $<HTMLInputElement>('opt-rotate');
const optFlip = $<HTMLInputElement>('opt-flip');
const rerunBtn = $<HTMLButtonElement>('rerun-btn');
const cacheBtn = $<HTMLButtonElement>('cache-btn');
const cacheBadge = $<HTMLSpanElement>('cache-badge');

const progressPanel = $<HTMLDivElement>('progress-panel');
const progressLabel = $<HTMLSpanElement>('progress-label');
const progressMeta = $<HTMLSpanElement>('progress-meta');
const progressBar = $<HTMLProgressElement>('progress-bar');
const errorBanner = $<HTMLDivElement>('error-banner');
const liveAnnouncer = $<HTMLDivElement>('live-announcer');

const docMeta = $<HTMLSpanElement>('doc-meta');
const pdfNav = $<HTMLDivElement>('pdf-nav');
const pdfPrevBtn = $<HTMLButtonElement>('pdf-prev');
const pdfNextBtn = $<HTMLButtonElement>('pdf-next');
const pdfPageInfo = $<HTMLSpanElement>('pdf-page-info');
const overlaySelect = $<HTMLSelectElement>('overlay-select');
const emptyState = $<HTMLDivElement>('empty-state');
const canvasWrap = $<HTMLDivElement>('canvas-wrap');
const docCanvas = $<HTMLCanvasElement>('doc-canvas');

const inspectorBar = $<HTMLDivElement>('inspector-bar');
const inspectorTitle = $<HTMLElement>('inspector-title');
const inspectorBody = $<HTMLDivElement>('inspector-body');
const inspectorClose = $<HTMLButtonElement>('inspector-close');

const copyBtn = $<HTMLButtonElement>('copy-btn');
const downloadBtn = $<HTMLButtonElement>('download-btn');
const timingStrip = $<HTMLDivElement>('timing-strip');
const inlineAuditBanner = $<HTMLDivElement>('inline-audit-banner');
const textToolbar = $<HTMLDivElement>('text-toolbar');
const modeAuditTextBtn = $<HTMLButtonElement>('mode-audit-text');
const modePlainBtn = $<HTMLButtonElement>('mode-plain');
const modeMdBtn = $<HTMLButtonElement>('mode-md');
const outputAnnotated = $<HTMLDivElement>('output-annotated');
const outputText = $<HTMLPreElement>('output-text');
const outputJson = $<HTMLPreElement>('output-json');

const auditTabCount = $<HTMLSpanElement>('audit-tab-count');
const linesTabCount = $<HTMLSpanElement>('lines-tab-count');
const auditEmpty = $<HTMLDivElement>('audit-empty');
const auditContent = $<HTMLDivElement>('audit-content');
const auditKpiGrid = $<HTMLDivElement>('audit-kpi-grid');
const qrSection = $<HTMLDivElement>('qr-section');
const qrList = $<HTMLDivElement>('qr-list');
const issueList = $<HTMLDivElement>('issue-list');

const linesFilterRow = $<HTMLDivElement>('lines-filter-row');
const linesSearch = $<HTMLInputElement>('lines-search');
const linesOnlyFlagged = $<HTMLInputElement>('lines-only-flagged');
const linesList = $<HTMLDivElement>('lines-list');

const cacheDialog = $<HTMLDialogElement>('cache-dialog');
const cacheCloseBtn = $<HTMLButtonElement>('cache-close-btn');
const cacheModelList = $<HTMLUListElement>('cache-model-list');
const preloadCoreBtn = $<HTMLButtonElement>('preload-core-btn');
const clearCacheBtn = $<HTMLButtonElement>('clear-cache-btn');

// ------------------------------------------------------------------ App State
const worker = new Worker(new URL('./ocr/worker.ts', import.meta.url), { type: 'module' });

let activeJobId = 0;
let isBusy = false;
let currentFileName = 'document';
let rawInputImage: ImageData | null = null;
let displayImage: ImageData | null = null;
let currentResult: OcrPageResult | null = null;
let selectedLineId: number | null = null;
let hoveredLineId: number | null = null;
let activeTabId: 'tab-text' | 'tab-audit' | 'tab-lines' | 'tab-json' = 'tab-text';
let textDisplayMode: 'annotated' | 'plain' | 'md' = 'annotated';
let loadedPdf: LoadedPdf | null = null;
let currentPdfPage = 1;
let cachedModels: ModelCacheStatus[] = [];

// ------------------------------------------------------------------ Theme Toggle (2-state system/override)
function getSystemScheme(): 'light' | 'dark' {
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function applySchemeMeta(value: string | null): void {
  const meta = document.querySelector('meta[name="color-scheme"]') as HTMLMetaElement | null;
  if (value === 'light' || value === 'dark') {
    if (meta) meta.content = value;
    document.documentElement.dataset.theme = value;
  } else {
    if (meta) meta.content = 'light dark';
    delete document.documentElement.dataset.theme;
  }
}

try {
  const initSaved = localStorage.getItem('color-scheme');
  if (initSaved === 'light' || initSaved === 'dark') applySchemeMeta(initSaved);
} catch {
  // ignore storage restriction
}

themeToggleBtn.addEventListener('click', () => {
  let stored: string | null = null;
  try {
    stored = localStorage.getItem('color-scheme');
  } catch {
    stored = document.documentElement.dataset.theme ?? null;
  }
  const sys = getSystemScheme();
  const current = stored === 'light' || stored === 'dark' ? stored : sys;
  const target: 'light' | 'dark' = current === 'dark' ? 'light' : 'dark';
  try {
    if (target === sys) localStorage.removeItem('color-scheme');
    else localStorage.setItem('color-scheme', target);
  } catch {
    // ignore
  }
  applySchemeMeta(target === sys ? null : target);
});

window.addEventListener('storage', (ev) => {
  if (ev.key === 'color-scheme') applySchemeMeta(ev.newValue);
});

// ------------------------------------------------------------------ Accessible Tabs
const tabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
const tabPanels = Array.from(document.querySelectorAll<HTMLElement>('[role="tabpanel"]'));

function selectTab(tabId: typeof activeTabId, moveFocus = false): void {
  activeTabId = tabId;
  for (const btn of tabButtons) {
    const selected = btn.id === tabId;
    btn.setAttribute('aria-selected', String(selected));
    btn.tabIndex = selected ? 0 : -1;
    if (selected && moveFocus) btn.focus();
  }
  for (const panel of tabPanels) {
    const match = panel.getAttribute('aria-labelledby') === tabId;
    if (match) {
      panel.removeAttribute('hidden');
      panel.tabIndex = 0;
    } else {
      panel.setAttribute('hidden', 'until-found');
      panel.removeAttribute('tabindex');
    }
  }
}

for (const btn of tabButtons) {
  btn.addEventListener('click', () => selectTab(btn.id as typeof activeTabId));
  btn.addEventListener('keydown', (e) => {
    const idx = tabButtons.indexOf(btn);
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      selectTab(tabButtons[(idx + 1) % tabButtons.length].id as typeof activeTabId, true);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      selectTab(tabButtons[(idx - 1 + tabButtons.length) % tabButtons.length].id as typeof activeTabId, true);
    } else if (e.key === 'Home') {
      e.preventDefault();
      selectTab(tabButtons[0].id as typeof activeTabId, true);
    } else if (e.key === 'End') {
      e.preventDefault();
      selectTab(tabButtons[tabButtons.length - 1].id as typeof activeTabId, true);
    }
  });
}

// Sync find-in-page match inside hidden="until-found" tab panels
for (const panel of tabPanels) {
  panel.addEventListener('beforematch', () => {
    const id = panel.getAttribute('aria-labelledby');
    if (id) selectTab(id as typeof activeTabId);
  });
}

// ------------------------------------------------------------------ Helpers
function postWorker(msg: WorkerRequest, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) worker.postMessage(msg, transfer);
  else worker.postMessage(msg);
}

function formatMB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function announce(msg: string): void {
  liveAnnouncer.textContent = msg;
}

function showError(msg: string | null): void {
  if (!msg) {
    errorBanner.hidden = true;
    errorBanner.textContent = '';
  } else {
    errorBanner.hidden = false;
    errorBanner.textContent = msg;
  }
}

function setProgress(label: string, meta: string, valuePct: number | null): void {
  progressPanel.hidden = false;
  progressLabel.textContent = label;
  progressMeta.textContent = meta;
  if (valuePct === null) {
    progressBar.removeAttribute('value');
  } else {
    progressBar.value = Math.max(0, Math.min(100, Math.round(valuePct)));
  }
}

function hideProgress(): void {
  progressPanel.hidden = true;
}

function currentOptions(): OcrOptions {
  const readingOrder = readingOrderSelect.value as ReadingOrderMode;
  const backend = backendSelect.value as ExecutionBackend;
  const lineFlip: LineFlipMode = optFlip.checked ? 'auto' : 'off';
  return {
    readingOrder,
    autoRotate: optRotate.checked,
    lineFlip,
    audit: optAudit.checked,
    mobileEnhance: optMobileEnhance.checked,
    backend,
  };
}

function setBusy(busy: boolean): void {
  isBusy = busy;
  rerunBtn.disabled = busy || !rawInputImage;
  pdfPrevBtn.disabled = busy || !loadedPdf || currentPdfPage <= 1;
  pdfNextBtn.disabled = busy || !loadedPdf || currentPdfPage >= (loadedPdf?.numPages ?? 1);
  preloadCoreBtn.disabled = busy;
  clearCacheBtn.disabled = busy;
}

// ------------------------------------------------------------------ Worker Events
worker.addEventListener('message', (ev: MessageEvent<WorkerEvent>) => {
  const msg = ev.data;

  if (msg.type === 'cache-status') {
    cachedModels = msg.models;
    const core = msg.models.filter((m) => !m.optional);
    const coreCached = core.filter((m) => m.cached).length;
    cacheBadge.textContent =
      coreCached === core.length ? 'พร้อมใช้งานออฟไลน์ ✓' : `${coreCached}/${core.length} ไฟล์`;

    // Enable/disable WebGPU option based on browser capability
    const gpuOpt = backendSelect.querySelector<HTMLOptionElement>('option[value="webgpu"]');
    if (gpuOpt) {
      gpuOpt.disabled = !msg.webgpuAvailable;
      gpuOpt.textContent = msg.webgpuAvailable
        ? 'WebGPU (ใช้ GPU บนเครื่อง)'
        : 'WebGPU (ไม่รองรับใน Browser นี้)';
      if (!msg.webgpuAvailable && backendSelect.value === 'webgpu') {
        backendSelect.value = 'wasm';
      }
    }
    renderCacheDialogList();
    if (isBusy && activeJobId === 0) {
      setBusy(false);
      hideProgress();
    }
    return;
  }

  if (msg.type === 'download-progress') {
    const pct = Math.round(msg.overallFraction * 100);
    setProgress(
      `กำลังดาวน์โหลด ${msg.label} (${msg.model})`,
      `${formatMB(msg.loaded)} / ${formatMB(msg.total)} • รวม ${pct}%`,
      pct,
    );
    return;
  }

  if (msg.type === 'stage') {
    if (msg.jobId !== activeJobId) return;
    setProgress(msg.detail, msg.stage.toUpperCase(), null);
    return;
  }

  if (msg.type === 'result') {
    if (msg.jobId !== activeJobId) return;
    setBusy(false);
    hideProgress();
    showError(null);

    currentResult = msg.result;
    if (msg.rotatedRgba && rawInputImage) {
      displayImage = new ImageData(
        new Uint8ClampedArray(msg.rotatedRgba),
        msg.result.width,
        msg.result.height,
      );
    } else {
      displayImage = rawInputImage;
    }

    selectedLineId = null;
    hoveredLineId = null;
    inspectorBar.hidden = true;
    renderAllOutputs();
    announce(
      `อ่านเอกสารสำเร็จ พบ ${msg.result.lines.length} บรรทัด` +
        (msg.result.audit_summary.total_issues > 0
          ? ` มีจุดแจ้งเตือน ${msg.result.audit_summary.total_issues} จุด`
          : ''),
    );
    return;
  }

  if (msg.type === 'error') {
    if (msg.jobId !== undefined && msg.jobId !== activeJobId) return;
    setBusy(false);
    hideProgress();
    showError(`เกิดข้อผิดพลาด: ${msg.message}`);
    announce(`เกิดข้อผิดพลาด ${msg.message}`);
  }
});

// ------------------------------------------------------------------ Run OCR
function triggerOcr(): void {
  if (!rawInputImage) return;
  showError(null);
  activeJobId += 1;
  setBusy(true);
  setProgress('กำลังเริ่มประมวลผล OCR ใน Web Worker...', 'INIT', null);

  // Copy RGBA buffer so rawInputImage stays intact for re-runs with different options
  const copy = new Uint8ClampedArray(rawInputImage.data);
  postWorker(
    {
      type: 'ocr',
      jobId: activeJobId,
      width: rawInputImage.width,
      height: rawInputImage.height,
      rgbaBuffer: copy.buffer,
      options: currentOptions(),
    },
    [copy.buffer],
  );
}

async function loadImageBlob(blob: Blob, name: string): Promise<void> {
  showError(null);
  if (loadedPdf) {
    await loadedPdf.destroy();
    loadedPdf = null;
  }
  pdfNav.hidden = true;
  currentFileName = name;

  const bitmap = await createImageBitmap(blob);
  // Downscale huge mobile camera photos (>1800px) with native GPU high-quality resampling
  // for 2-3x faster mobile WebAssembly execution while preserving full OCR detail.
  const MAX_SIDE = 1800;
  const maxDim = Math.max(bitmap.width, bitmap.height);
  const scale = maxDim > MAX_SIDE ? MAX_SIDE / maxDim : 1;
  const targetW = Math.max(1, Math.round(bitmap.width * scale));
  const targetH = Math.max(1, Math.round(bitmap.height * scale));

  const canvas = document.createElement('canvas');
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('ไม่สามารถสร้าง Canvas 2D context ได้');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, targetW, targetH);
  bitmap.close();

  rawInputImage = ctx.getImageData(0, 0, canvas.width, canvas.height);
  displayImage = rawInputImage;
  currentResult = null;
  selectedLineId = null;
  inspectorBar.hidden = true;

  emptyState.hidden = true;
  canvasWrap.hidden = false;
  docMeta.hidden = false;
  docMeta.textContent = `${name} • ${rawInputImage.width}×${rawInputImage.height}px`;
  redrawCanvas();
  triggerOcr();
}

async function renderCurrentPdfPage(): Promise<void> {
  if (!loadedPdf) return;
  setProgress(`กำลังเรนเดอร์ PDF หน้า ${currentPdfPage}/${loadedPdf.numPages}...`, 'PDF', null);
  const { imageData } = await renderPdfPageToImageData(loadedPdf.doc, currentPdfPage, 150);
  rawInputImage = imageData;
  displayImage = imageData;
  currentResult = null;
  selectedLineId = null;
  inspectorBar.hidden = true;

  emptyState.hidden = true;
  canvasWrap.hidden = false;
  docMeta.hidden = false;
  docMeta.textContent = `${currentFileName} (หน้า ${currentPdfPage}/${loadedPdf.numPages}) • ${imageData.width}×${imageData.height}px`;
  pdfPageInfo.textContent = `${currentPdfPage} / ${loadedPdf.numPages}`;
  pdfNav.hidden = loadedPdf.numPages <= 1;
  redrawCanvas();
  triggerOcr();
}

async function handleFile(file: File): Promise<void> {
  try {
    showError(null);
    if (file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf')) {
      if (loadedPdf) await loadedPdf.destroy();
      currentFileName = file.name.replace(/\.pdf$/i, '');
      setProgress('กำลังเปิดไฟล์ PDF ใน Browser...', 'PDF', null);
      loadedPdf = await loadPdfFromFile(file);
      currentPdfPage = 1;
      await renderCurrentPdfPage();
    } else if (file.type.startsWith('image/')) {
      await loadImageBlob(file, file.name);
    } else {
      showError('รองรับเฉพาะไฟล์ภาพ (PNG, JPG, WebP) หรือ PDF เท่านั้น');
    }
  } catch (err) {
    hideProgress();
    setBusy(false);
    showError(err instanceof Error ? err.message : String(err));
  }
}

async function loadBuiltInSample(key: string): Promise<void> {
  const sampleMap: Record<string, { file: string; label: string; recommendedMode?: ReadingOrderMode }> = {
    invoice: { file: 'invoice.png', label: 'sample_invoice.png', recommendedMode: 'rows' },
    slip_qr: { file: 'slip_qr.png', label: 'sample_slip_bot_qr.png', recommendedMode: 'rows' },
    multicolumn: { file: 'multicolumn.png', label: 'sample_2col_report.png', recommendedMode: 'xycut' },
  };
  const spec = sampleMap[key];
  if (!spec) return;
  try {
    if (spec.recommendedMode && readingOrderSelect.value !== 'layout') {
      readingOrderSelect.value = spec.recommendedMode;
    }
    const url = `${import.meta.env.BASE_URL}samples/${spec.file}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`โหลดภาพตัวอย่างไม่สำเร็จ (${resp.status})`);
    const blob = await resp.blob();
    await loadImageBlob(blob, spec.label);
  } catch (err) {
    showError(err instanceof Error ? err.message : String(err));
  }
}

// ------------------------------------------------------------------ Rendering Outputs
function redrawCanvas(): void {
  if (!displayImage) return;
  renderDocumentCanvas(docCanvas, {
    image: displayImage,
    result: currentResult,
    overlayMode: overlaySelect.value as OverlayMode,
    selectedLineId,
    hoveredLineId,
  });
}

function renderAllOutputs(): void {
  redrawCanvas();
  if (!currentResult) return;
  const r = currentResult;

  copyBtn.disabled = false;
  downloadBtn.disabled = false;

  // Timings strip
  const totalMs = Object.entries(r.timings)
    .filter(([k]) => k !== 'load_models_ms')
    .reduce((s, [, v]) => s + v, 0);
  const parts: string[] = [
    `Engine: ${r.backendUsed.toUpperCase()}`,
    `Order: ${r.readingOrderUsed}`,
    `Total: ${(totalMs / 1000).toFixed(2)}s`,
  ];
  if (r.timings.det_ms !== undefined) parts.push(`det ${Math.round(r.timings.det_ms)}ms`);
  if (r.timings.ocr_ms !== undefined) parts.push(`rec ${Math.round(r.timings.ocr_ms)}ms`);
  if (r.timings.layout_ms !== undefined) parts.push(`layout ${Math.round(r.timings.layout_ms)}ms`);
  if (r.timings.audit_ms !== undefined) parts.push(`audit ${Math.round(r.timings.audit_ms)}ms`);
  if (r.rotation !== 0) parts.push(`rotated ${r.rotation}°`);
  timingStrip.hidden = false;
  timingStrip.textContent = parts.join('  •  ');

  // Panel 1: Text / Markdown
  textToolbar.hidden = false;
  renderTextOutput();

  // Panel 2: Audit
  const s = r.audit_summary;
  auditTabCount.hidden = false;
  auditTabCount.textContent = String(s.total_issues);
  auditTabCount.classList.toggle('has-issues', s.total_issues > 0);
  renderAuditPanel();

  // Panel 3: Lines
  linesTabCount.hidden = false;
  linesTabCount.textContent = String(r.lines.length);
  linesFilterRow.hidden = false;
  renderLinesPanel();

  // Panel 4: JSON
  outputJson.textContent = JSON.stringify(r, null, 2);
}

function renderTextOutput(): void {
  if (!currentResult) return;
  const r = currentResult;
  const s = r.audit_summary;

  // Inline Zero-Halu Audit status banner right on the Text tab
  if (optAudit.checked && r.lines.length > 0) {
    inlineAuditBanner.hidden = false;
    inlineAuditBanner.innerHTML = '';
    const msg = document.createElement('span');
    if (s.flagged_lines > 0 || s.total_issues > 0) {
      inlineAuditBanner.classList.remove('banner-ok');
      const extraHints: string[] = [];
      if (s.issues_by_kind.glare_occlusion) extraHints.push('แสงสะท้อน');
      if (s.issues_by_kind.date_be_ce_mismatch) extraHints.push('วันที่ พ.ศ./ค.ศ. ไม่ตรง');
      if (s.issues_by_kind.format_anomaly) extraHints.push('รูปแบบตัวเลขผิดปกติ');
      const hintStr = extraHints.length > 0 ? ` (${extraHints.join(', ')})` : '';
      msg.textContent = `⚠ Zero-Halu Audit พบ ${s.flagged_lines}/${s.total_lines} บรรทัดที่ภาพเบลอ/ไม่มั่นใจ${hintStr} — แตะบรรทัดสีส้ม/แดงเพื่อตรวจกับภาพ`;
      const jumpBtn = document.createElement('button');
      jumpBtn.type = 'button';
      jumpBtn.className = 'btn btn-sm';
      jumpBtn.textContent = `ดูรายงาน Audit (${s.total_issues})`;
      jumpBtn.addEventListener('click', () => selectTab('tab-audit', true));
      inlineAuditBanner.append(msg, jumpBtn);
    } else {
      inlineAuditBanner.classList.add('banner-ok');
      msg.textContent =
        s.qr_codes_crc_verified > 0
          ? `✓ Zero-Halu Audit ผ่านครบทุกบรรทัด • Thai QR CRC-16 ยืนยันแล้ว (${s.qr_codes_crc_verified})`
          : '✓ Zero-Halu Audit ผ่านครบทุกบรรทัด (ความมั่นใจสูง ไม่พบความผิดปกติ)';
      inlineAuditBanner.append(msg);
    }
  } else {
    inlineAuditBanner.hidden = true;
  }

  const txt = textDisplayMode === 'md' ? r.markdown : r.plainText;
  outputText.textContent = txt || '(ไม่พบข้อความในหน้านี้)';

  if (textDisplayMode === 'annotated') {
    outputText.hidden = true;
    outputAnnotated.hidden = false;
    renderAnnotatedLines(r);
  } else {
    outputAnnotated.hidden = true;
    outputText.hidden = false;
  }
}

function renderAnnotatedLines(r: OcrPageResult): void {
  outputAnnotated.innerHTML = '';
  if (r.lines.length === 0) {
    outputAnnotated.innerHTML = '<div class="panel-empty">(ไม่พบข้อความในหน้านี้)</div>';
    return;
  }

  // Group into visual rows when in 'rows' mode; keep single lines in 'xycut' / 'layout'
  const rows: typeof r.lines[] = [];
  if (r.readingOrderUsed === 'rows') {
    for (const line of r.lines) {
      const lastRow = rows[rows.length - 1];
      if (lastRow) {
        const prev = lastRow[lastRow.length - 1];
        const bh = Math.max(1, line.bbox[3] - line.bbox[1]);
        const ph = Math.max(1, prev.bbox[3] - prev.bbox[1]);
        const ov = Math.min(line.bbox[3], prev.bbox[3]) - Math.max(line.bbox[1], prev.bbox[1]);
        const sameRow = ov >= 0.45 * Math.min(bh, ph) && line.bbox[0] >= prev.bbox[2] - 0.3 * Math.min(bh, ph);
        if (sameRow) {
          lastRow.push(line);
          continue;
        }
      }
      rows.push([line]);
    }
  } else {
    for (const line of r.lines) rows.push([line]);
  }

  for (const row of rows) {
    const rowDiv = document.createElement('div');
    rowDiv.className = 'ann-row';
    for (let k = 0; k < row.length; k++) {
      const line = row[k];
      if (k > 0) {
        const gap = line.bbox[0] - row[k - 1].bbox[2];
        if (gap > Math.max(80, r.width * 0.12)) {
          const sep = document.createElement('span');
          sep.className = 'ann-sep';
          sep.textContent = '|';
          sep.setAttribute('aria-hidden', 'true');
          rowDiv.append(sep);
        }
      }
      const btn = document.createElement('button');
      btn.type = 'button';
      const a = line.audit;
      const isHigh = Boolean(a?.needs_review && (a.risk_score >= 0.65 || a.spans.some((s) => s.severity === 'high')));
      const isMed = Boolean(a?.needs_review && !isHigh);
      btn.className =
        'ann-seg' +
        (line.id === selectedLineId ? ' selected' : '') +
        (isHigh ? ' risk-high' : isMed ? ' risk-med' : '');

      const spanTxt = document.createElement('span');
      spanTxt.textContent = line.text;
      btn.append(spanTxt);

      if (isHigh || isMed) {
        const tag = document.createElement('span');
        tag.className = `ann-tag ${isHigh ? 'high' : 'med'}`;
        tag.textContent = `${Math.round(line.char_confidence * 100)}%`;
        btn.append(tag);
      }

      btn.addEventListener('click', () => focusLine(line.id));
      rowDiv.append(btn);
    }
    outputAnnotated.append(rowDiv);
  }
}

function renderAuditPanel(): void {
  if (!currentResult) return;
  const r = currentResult;
  const s = r.audit_summary;

  if (!optAudit.checked) {
    auditEmpty.hidden = false;
    auditContent.hidden = true;
    return;
  }

  auditEmpty.hidden = true;
  auditContent.hidden = false;

  // KPI cards
  auditKpiGrid.innerHTML = '';
  const kpis: { label: string; value: string; cls: string }[] = [
    { label: 'บรรทัดทั้งหมด', value: String(s.total_lines), cls: '' },
    { label: 'บรรทัดตัวเลข', value: String(s.numeric_lines), cls: '' },
    {
      label: 'ต้องตรวจทาน',
      value: `${s.flagged_lines} (${s.review_rate_pct}%)`,
      cls: s.flagged_lines === 0 ? 'ok' : 'warn',
    },
    {
      label: 'ความเสี่ยงสูง',
      value: String(s.high_severity_issues),
      cls: s.high_severity_issues === 0 ? 'ok' : 'danger',
    },
  ];
  if (s.qr_codes_decoded > 0) {
    kpis.push({
      label: 'Thai QR CRC16',
      value: `${s.qr_codes_crc_verified}/${s.qr_codes_decoded} ✓`,
      cls: s.qr_codes_crc_verified === s.qr_codes_decoded ? 'ok' : 'danger',
    });
  }
  for (const k of kpis) {
    const card = document.createElement('div');
    card.className = 'kpi-card';
    const val = document.createElement('div');
    val.className = `kpi-val ${k.cls}`;
    val.textContent = k.value;
    const lbl = document.createElement('div');
    lbl.className = 'kpi-label';
    lbl.textContent = k.label;
    card.append(val, lbl);
    auditKpiGrid.append(card);
  }

  // QR Verification cards
  qrList.innerHTML = '';
  if (r.qr_codes.length > 0) {
    qrSection.hidden = false;
    for (const qr of r.qr_codes) {
      const div = document.createElement('div');
      div.className = `audit-card ${qr.parsed?.crc_valid ? 'qr-ok' : 'sev-high'}`;
      const top = document.createElement('div');
      top.className = 'card-top';
      const title = document.createElement('strong');
      title.textContent =
        qr.parsed?.standard === 'bot_slip_verify'
          ? `BOT Slip-Verify Mini-QR (${qr.parsed.bank_name})`
          : qr.parsed?.standard === 'promptpay_payment'
            ? 'PromptPay EMVCo QR'
            : 'QR Code ทั่วไป';
      const badge = document.createElement('span');
      badge.className = `badge ${qr.parsed?.crc_valid ? 'badge-ok' : 'badge-high'}`;
      badge.textContent = qr.parsed
        ? qr.parsed.crc_valid
          ? 'CRC-16 VERIFIED ✓'
          : 'CRC-16 INVALID'
        : 'RAW QR';
      top.append(title, badge);
      div.append(top);

      if (qr.parsed?.trans_ref) {
        const refEl = document.createElement('div');
        refEl.className = 'mono';
        refEl.textContent = `transRef: ${qr.parsed.trans_ref}`;
        div.append(refEl);
      }
      if (qr.parsed?.amount !== undefined && qr.parsed?.amount !== null) {
        const amtEl = document.createElement('div');
        amtEl.className = 'mono';
        amtEl.textContent = `จำนวนเงินใน QR: ${qr.parsed.amount.toLocaleString('en-US', { minimumFractionDigits: 2 })} ${qr.parsed.currency || 'THB'}`;
        div.append(amtEl);
      }
      qrList.append(div);
    }
  } else {
    qrSection.hidden = true;
  }

  // Issues list
  issueList.innerHTML = '';
  if (r.audit_issues.length === 0) {
    const ok = document.createElement('div');
    ok.className = 'audit-card qr-ok';
    ok.innerHTML =
      '<strong>✓ ไม่พบความผิดปกติหรือจุดเสี่ยงในหน้านี้</strong><span style="color:var(--muted);font-size:0.84rem">ทุกตัวเลข จุดทศนิยม/ลูกน้ำ และรหัสตรวจทานผ่านเกณฑ์ Zero-Halu Audit</span>';
    issueList.append(ok);
  } else {
    for (const sp of r.audit_issues) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `audit-card sev-${sp.severity}`;

      const top = document.createElement('div');
      top.className = 'card-top';
      const kind = document.createElement('span');
      kind.className = `badge badge-${sp.severity}`;
      kind.textContent = `${sp.severity.toUpperCase()} • ${sp.kind}`;
      const coords = document.createElement('span');
      coords.className = 'mono';
      coords.style.color = 'var(--muted)';
      coords.textContent = `bbox [${sp.bbox.map((v) => Math.round(v)).join(', ')}]`;
      top.append(kind, coords);

      const msgEl = document.createElement('div');
      msgEl.style.fontSize = '0.86rem';
      msgEl.textContent = sp.message;

      btn.append(top, msgEl);

      if (sp.suggested_fix) {
        const fix = document.createElement('div');
        fix.className = 'fix-chip';
        fix.textContent = `คำแนะนำปลอดภัย (Advisory): ${sp.suggested_fix}`;
        btn.append(fix);
      }

      btn.addEventListener('click', () => {
        if (sp.line_id !== null && sp.line_id !== undefined) {
          focusLine(sp.line_id);
        }
      });
      issueList.append(btn);
    }
  }
}

function renderLinesPanel(): void {
  if (!currentResult) return;
  const q = linesSearch.value.trim().toLowerCase();
  const onlyFlag = linesOnlyFlagged.checked;

  linesList.innerHTML = '';
  const items = currentResult.lines.filter((l) => {
    if (onlyFlag && !l.audit?.needs_review) return false;
    if (q && !l.text.toLowerCase().includes(q)) return false;
    return true;
  });

  if (items.length === 0) {
    linesList.innerHTML = '<div class="panel-empty">ไม่พบบรรทัดที่ตรงกับตัวกรอง</div>';
    return;
  }

  for (const l of items) {
    const btn = document.createElement('button');
    btn.type = 'button';
    const isHigh = Boolean(l.audit?.needs_review && (l.audit.risk_score >= 0.65 || l.audit.spans.some((s) => s.severity === 'high')));
    btn.className =
      'line-item' +
      (l.id === selectedLineId ? ' selected' : '') +
      (isHigh ? ' flagged-high' : l.audit?.needs_review ? ' flagged' : '');

    const textEl = document.createElement('div');
    textEl.className = 'line-text';
    textEl.textContent = l.text;

    const meta = document.createElement('div');
    meta.className = 'line-meta';
    const left = document.createElement('span');
    left.textContent = `#${l.id + 1} • conf ${(l.char_confidence * 100).toFixed(1)}%` +
      (l.audit ? ` • risk ${l.audit.risk_score.toFixed(2)}` : '');
    const right = document.createElement('span');
    right.textContent = `[${l.bbox.map((v) => Math.round(v)).join(', ')}]`;
    meta.append(left, right);

    btn.append(textEl, meta);
    btn.addEventListener('click', () => focusLine(l.id));
    linesList.append(btn);
  }
}

function focusLine(lineId: number): void {
  if (!currentResult) return;
  const line = currentResult.lines.find((l) => l.id === lineId);
  if (!line) return;
  selectedLineId = lineId;
  redrawCanvas();
  renderLinesPanel();
  if (textDisplayMode === 'annotated' && currentResult) {
    renderAnnotatedLines(currentResult);
  }

  inspectorBar.hidden = false;
  inspectorTitle.textContent = `บรรทัด #${line.id + 1} • Confidence ${(line.char_confidence * 100).toFixed(1)}%`;
  inspectorBody.innerHTML = '';

  const txtDiv = document.createElement('div');
  txtDiv.style.fontWeight = '600';
  txtDiv.style.fontSize = '0.94rem';
  txtDiv.textContent = line.text;
  inspectorBody.append(txtDiv);

  const metaDiv = document.createElement('div');
  metaDiv.className = 'mono';
  metaDiv.style.color = 'var(--muted)';
  const a = line.audit;
  metaDiv.textContent =
    `bbox: [${line.bbox.join(', ')}]` +
    (a
      ? `  •  risk: ${a.risk_score.toFixed(2)}  •  min_margin: ${a.min_margin.toFixed(2)}` +
        (a.has_numeric ? `  •  dot/comma_margin: ${a.min_dotcomma_margin.toFixed(2)}` : '')
      : '');
  inspectorBody.append(metaDiv);

  if (a && a.spans.length > 0) {
    for (const sp of a.spans) {
      const p = document.createElement('div');
      p.style.color = sp.severity === 'high' ? 'var(--danger)' : 'var(--warn)';
      p.textContent = `• ${sp.message}`;
      inspectorBody.append(p);
    }
  }
  if (a?.suggested_fix) {
    const fix = document.createElement('div');
    fix.className = 'fix-chip';
    fix.textContent = `คำแนะนำ (ไม่แก้ทับอัตโนมัติ): ${a.suggested_fix}`;
    inspectorBody.append(fix);
  }
}

function renderCacheDialogList(): void {
  cacheModelList.innerHTML = '';
  for (const m of cachedModels) {
    const li = document.createElement('li');
    li.className = 'cache-row';
    const left = document.createElement('div');
    const title = document.createElement('div');
    title.style.fontWeight = '600';
    title.textContent = `${m.label}${m.optional ? ' (เสริม)' : ''}`;
    const sub = document.createElement('div');
    sub.className = 'mono';
    sub.style.color = 'var(--muted)';
    sub.textContent = `${m.id} • ${formatMB(m.bytes)}`;
    left.append(title, sub);

    const badge = document.createElement('span');
    badge.className = `badge ${m.cached ? 'badge-ok' : 'badge-low'}`;
    badge.textContent = m.cached ? 'แคชแล้ว ✓' : 'ยังไม่โหลด';
    li.append(left, badge);
    cacheModelList.append(li);
  }
}

// ------------------------------------------------------------------ Event Listeners
fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  if (f) void handleFile(f);
  fileInput.value = '';
});

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const f = e.dataTransfer?.files?.[0];
  if (f) void handleFile(f);
});

window.addEventListener('paste', (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const f = item.getAsFile();
      if (f) {
        void handleFile(f);
        break;
      }
    }
  }
});

for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-sample]')) {
  btn.addEventListener('click', () => {
    const key = btn.dataset.sample;
    if (key) void loadBuiltInSample(key);
  });
}

rerunBtn.addEventListener('click', () => triggerOcr());

pdfPrevBtn.addEventListener('click', () => {
  if (loadedPdf && currentPdfPage > 1 && !isBusy) {
    currentPdfPage -= 1;
    void renderCurrentPdfPage();
  }
});
pdfNextBtn.addEventListener('click', () => {
  if (loadedPdf && currentPdfPage < loadedPdf.numPages && !isBusy) {
    currentPdfPage += 1;
    void renderCurrentPdfPage();
  }
});

overlaySelect.addEventListener('change', () => redrawCanvas());

docCanvas.addEventListener('mousemove', (e) => {
  const hit = hitTestLine(docCanvas, e.clientX, e.clientY, currentResult);
  if (hit !== hoveredLineId) {
    hoveredLineId = hit;
    redrawCanvas();
  }
});
docCanvas.addEventListener('mouseleave', () => {
  if (hoveredLineId !== null) {
    hoveredLineId = null;
    redrawCanvas();
  }
});
docCanvas.addEventListener('click', (e) => {
  const hit = hitTestLine(docCanvas, e.clientX, e.clientY, currentResult);
  if (hit !== null) {
    focusLine(hit);
  }
});

inspectorClose.addEventListener('click', () => {
  selectedLineId = null;
  inspectorBar.hidden = true;
  redrawCanvas();
  renderLinesPanel();
});

modeAuditTextBtn.addEventListener('click', () => {
  textDisplayMode = 'annotated';
  modeAuditTextBtn.classList.add('active');
  modePlainBtn.classList.remove('active');
  modeMdBtn.classList.remove('active');
  renderTextOutput();
});
modePlainBtn.addEventListener('click', () => {
  textDisplayMode = 'plain';
  modeAuditTextBtn.classList.remove('active');
  modePlainBtn.classList.add('active');
  modeMdBtn.classList.remove('active');
  renderTextOutput();
});
modeMdBtn.addEventListener('click', () => {
  textDisplayMode = 'md';
  modeAuditTextBtn.classList.remove('active');
  modePlainBtn.classList.remove('active');
  modeMdBtn.classList.add('active');
  renderTextOutput();
});

linesSearch.addEventListener('input', () => renderLinesPanel());
linesOnlyFlagged.addEventListener('change', () => renderLinesPanel());

copyBtn.addEventListener('click', async () => {
  if (!currentResult) return;
  const content =
    activeTabId === 'tab-json'
      ? JSON.stringify(currentResult, null, 2)
      : textDisplayMode === 'md'
        ? currentResult.markdown
        : currentResult.plainText;
  try {
    await navigator.clipboard.writeText(content);
    const old = copyBtn.textContent;
    copyBtn.textContent = 'คัดลอกแล้ว ✓';
    setTimeout(() => {
      copyBtn.textContent = old;
    }, 1500);
  } catch {
    showError('ไม่สามารถคัดลอกลงคลิปบอร์ดได้');
  }
});

downloadBtn.addEventListener('click', () => {
  if (!currentResult) return;
  const isJson = activeTabId === 'tab-json';
  const content = isJson
    ? JSON.stringify(currentResult, null, 2)
    : textDisplayMode === 'md'
      ? currentResult.markdown
      : currentResult.plainText;
  const ext = isJson ? 'json' : textDisplayMode === 'md' ? 'md' : 'txt';
  const mime = isJson ? 'application/json;charset=utf-8' : 'text/plain;charset=utf-8';
  const blob = new Blob([content], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${currentFileName.replace(/\.[^.]+$/, '')}_pruksaocr.${ext}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

// Model Cache Native <dialog>
cacheBtn.addEventListener('click', () => {
  postWorker({ type: 'status' });
  cacheDialog.showModal();
});
cacheCloseBtn.addEventListener('click', () => cacheDialog.close());
cacheDialog.addEventListener('click', (e) => {
  if (e.target === cacheDialog) cacheDialog.close();
});

preloadCoreBtn.addEventListener('click', () => {
  if (isBusy) return;
  activeJobId = 0;
  setBusy(true);
  cacheDialog.close();
  postWorker({
    type: 'preload',
    includeLayout: readingOrderSelect.value === 'layout',
    backend: backendSelect.value as ExecutionBackend,
  });
});

clearCacheBtn.addEventListener('click', () => {
  if (isBusy) return;
  postWorker({ type: 'clear-cache' });
});

// Query initial model cache status without downloading any weights (on-demand loading!)
postWorker({ type: 'status' });
