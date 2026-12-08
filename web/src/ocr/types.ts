export type ModelId =
  | 'rec_charset.json'
  | 'rec.onnx'
  | 'det.onnx'
  | 'doc_ori.onnx'
  | 'textline_ori.onnx'
  | 'layout_v4.onnx';

export type ReadingOrderMode = 'rows' | 'xycut' | 'layout';
export type LineFlipMode = 'auto' | 'always' | 'off';
export type ExecutionBackend = 'wasm' | 'webgpu';

export interface OcrOptions {
  readingOrder: ReadingOrderMode;
  autoRotate: boolean;
  lineFlip: LineFlipMode;
  audit: boolean;
  mobileEnhance: boolean;
  backend: ExecutionBackend;
}

export interface AuditSpan {
  kind: string;
  severity: 'high' | 'medium' | 'low';
  bbox: [number, number, number, number];
  text: string;
  message: string;
  candidates: [string, number][];
  suggested_fix?: string | null;
  line_id?: number | null;
  block_id?: number | null;
}

export interface LineAudit {
  risk_score: number;
  needs_review: boolean;
  has_numeric: boolean;
  min_char_conf: number;
  min_margin: number;
  min_num_conf: number;
  min_num_margin: number;
  min_dotcomma_margin: number;
  max_blank_num_alt: number;
  max_blank_dotcomma_alt: number;
  reasons: string[];
  suggested_fix: string | null;
  spans: AuditSpan[];
}

export interface OcrLine {
  id: number;
  text: string;
  confidence: number;
  char_confidence: number;
  bbox: [number, number, number, number];
  poly: [number, number][];
  audit?: LineAudit | null;
}

export interface OcrBlock {
  id: number;
  label: string;
  score: number;
  bbox: [number, number, number, number];
  order: number | null;
  text: string;
  line_ids: number[];
}

export interface ParsedThaiQr {
  standard: 'bot_slip_verify' | 'promptpay_payment';
  crc_valid: boolean;
  bank_code?: string;
  bank_name?: string;
  trans_ref?: string;
  embedded_date?: [number, number, number] | null;
  amount?: number | null;
  currency?: string;
  mobile?: string | null;
  tax_id?: string | null;
  biller_id?: string | null;
  ref1?: string | null;
  ref2?: string | null;
  raw: string;
}

export interface QrResult {
  payload: string;
  bbox: [number, number, number, number];
  parsed: ParsedThaiQr | null;
}

export interface AuditSummary {
  total_lines: number;
  numeric_lines: number;
  flagged_lines: number;
  flagged_numeric_lines: number;
  review_rate_pct: number;
  numeric_review_rate_pct: number;
  total_issues: number;
  high_severity_issues: number;
  issues_by_kind: Record<string, number>;
  suggested_fixes: number;
  qr_codes_decoded: number;
  qr_codes_crc_verified: number;
}

export interface OcrPageResult {
  width: number;
  height: number;
  rotation: number;
  backendUsed: ExecutionBackend;
  readingOrderUsed: ReadingOrderMode;
  markdown: string;
  plainText: string;
  lines: OcrLine[];
  blocks: OcrBlock[];
  audit_issues: AuditSpan[];
  audit_summary: AuditSummary;
  qr_codes: QrResult[];
  timings: Record<string, number>;
}

export interface ModelCacheStatus {
  id: ModelId;
  label: string;
  bytes: number;
  cached: boolean;
  optional?: boolean;
}

export type WorkerRequest =
  | { type: 'status' }
  | { type: 'clear-cache' }
  | { type: 'preload'; includeLayout: boolean; backend: ExecutionBackend }
  | {
      type: 'ocr';
      jobId: number;
      width: number;
      height: number;
      rgbaBuffer: ArrayBuffer;
      options: OcrOptions;
    };

export type WorkerEvent =
  | { type: 'cache-status'; models: ModelCacheStatus[]; webgpuAvailable: boolean }
  | {
      type: 'download-progress';
      model: ModelId;
      label: string;
      loaded: number;
      total: number;
      overallFraction: number;
    }
  | { type: 'stage'; jobId: number; stage: string; detail: string }
  | { type: 'result'; jobId: number; result: OcrPageResult; rotatedRgba?: ArrayBuffer }
  | { type: 'error'; jobId?: number; message: string };
