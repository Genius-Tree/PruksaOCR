import type { AuditSpan, LineAudit, OcrLine } from './types';
import { resizeRgba, type RgbaImage } from './image';

const ARABIC_DIGITS = new Set('0123456789'.split(''));
const THAI_DIGITS = new Set('๐๑๒๓๔๕๖๗๘๙'.split(''));
const ALL_DIGITS = new Set([...ARABIC_DIGITS, ...THAI_DIGITS]);
const DOT_COMMA = new Set(['.', ',']);
const NUM_STREAM_CHARS = new Set([...ALL_DIGITS, '.', ',', '-', '%', '/', '฿']);
const DASH_CHARS = new Set(['-', '–', '—']);

const THAI_TO_ARABIC_MAP: Record<string, string> = {
  '๐': '0', '๑': '1', '๒': '2', '๓': '3', '๔': '4',
  '๕': '5', '๖': '6', '๗': '7', '๘': '8', '๙': '9',
};

const DIGIT_SPAN_RE = /[0-9๐-๙][0-9๐-๙.,]*[0-9๐-๙]|[0-9๐-๙]/g;
const DOUBLE_DOT_COMMA_RE = /[.,]{2,}/;
const DATE_OR_SECTION_RE = /^(?:\d{1,2}\.\d{1,2}\.(?:\d{2}|\d{4})|\d{1,2}(?:\.\d{1,2}){2,4})$/;
const THAI_DATE_OR_SECTION_RE = /^(?:[๐-๙]{1,2}\.[๐-๙]{1,2}\.(?:[๐-๙]{2}|[๐-๙]{4})|[๐-๙]{1,2}(?:\.[๐-๙]{1,2}){2,4})$/;

const THAI_ID_FMT_RE =
  /(?<![0-9๐-๙])([0-9๐-๙])[ -]([0-9๐-๙]{4})[ -]([0-9๐-๙]{5})[ -]([0-9๐-๙]{2})[ -]([0-9๐-๙])(?![0-9๐-๙])/g;
const THAI_ID_LABELED_RE =
  /(?:ประจำตัวประชาชน|ผู้เสียภาษี|tax\s*id|identification\s*number)[^0-9๐-๙]{0,14}([0-9๐-๙]{13})(?![0-9๐-๙])/gi;

const THAI_MONTH_MAP: Record<string, number> = {
  'ม.ค.': 1, 'มกราคม': 1, 'ก.พ.': 2, 'กุมภาพันธ์': 2, 'มี.ค.': 3, 'มีนาคม': 3,
  'เม.ย.': 4, 'เมษายน': 4, 'พ.ค.': 5, 'พฤษภาคม': 5, 'มิ.ย.': 6, 'มิถุนายน': 6,
  'ก.ค.': 7, 'กรกฎาคม': 7, 'ส.ค.': 8, 'สิงหาคม': 8, 'ก.ย.': 9, 'กันยายน': 9,
  'ต.ค.': 10, 'ตุลาคม': 10, 'พ.ย.': 11, 'พฤศจิกายน': 11, 'ธ.ค.': 12, 'ธันวาคม': 12,
};

const ENG_MONTH_MAP: Record<string, number> = {
  jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6,
  jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12,
};

const THAI_BE_DATE_RE =
  /([0-9๐-๙]{1,2})\s*(ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\.|มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)\s*([0-9๐-๙]{4})/g;
const ENG_CE_DATE_RE = /\b(\d{1,2})\s+([A-Za-z]{2,5})\.?\s+(\d{2,4})\b/g;

export function normThai(s: string): string {
  return (s || '').normalize('NFC').replace(/\u0e4d\u0e32/g, '\u0e33').replace(/\s+/g, ' ').trim();
}

export function thaiToArabic(s: string): string {
  return s.replace(/[๐-๙]/g, (ch) => THAI_TO_ARABIC_MAP[ch] ?? ch);
}

export function hasDigits(s: string): boolean {
  for (const ch of s) {
    if (ALL_DIGITS.has(ch)) return true;
  }
  return false;
}

/**
 * Official Thai 13-digit National ID / Tax ID Mod-11 check digit validator.
 */
export function validateThai13DigitId(digits: string): boolean {
  const d = thaiToArabic(digits);
  if (d.length !== 13 || !/^\d{13}$/.test(d)) return false;
  let total = 0;
  for (let i = 0; i < 12; i++) {
    total += Number(d[i]) * (13 - i);
  }
  const check = (11 - (total % 11)) % 10;
  return check === Number(d[12]);
}

export interface SyntaxFinding {
  code: string;
  severity: 'high' | 'medium';
  token: string;
}

/**
 * Layer 3: Deterministic Thai/English numeric syntax & Mod-11 ID checksum auditor.
 */
export function checkNumericSyntax(text: string): SyntaxFinding[] {
  const findings: SyntaxFinding[] = [];
  const t = normThai(text);
  if (!hasDigits(t)) return findings;

  for (const m of t.matchAll(THAI_ID_FMT_RE)) {
    const rawTok = m[0];
    const d13 = `${m[1]}${m[2]}${m[3]}${m[4]}${m[5]}`;
    if (!validateThai13DigitId(d13)) {
      findings.push({ code: 'invalid_thai_id_checksum', severity: 'high', token: rawTok });
    }
  }
  for (const m of t.matchAll(THAI_ID_LABELED_RE)) {
    const d13 = m[1];
    if (!validateThai13DigitId(d13)) {
      findings.push({ code: 'invalid_thai_id_checksum', severity: 'high', token: d13 });
    }
  }

  for (const m of t.matchAll(DIGIT_SPAN_RE)) {
    const tok = m[0];
    let hasAr = false;
    let hasTh = false;
    for (const ch of tok) {
      if (ARABIC_DIGITS.has(ch)) hasAr = true;
      else if (THAI_DIGITS.has(ch)) hasTh = true;
    }
    if (hasAr && hasTh) {
      findings.push({ code: 'mixed_thai_arabic_digits', severity: 'high', token: tok });
    }
    if (DOUBLE_DOT_COMMA_RE.test(tok)) {
      findings.push({ code: 'double_punct', severity: 'high', token: tok });
      continue;
    }
    if (tok.includes(',')) {
      let intPart = tok;
      if (tok.includes('.')) {
        const parts = tok.split('.');
        if (parts.length > 2) {
          findings.push({ code: 'mixed_multi_dot_comma', severity: 'high', token: tok });
          continue;
        }
        intPart = parts[0];
        if (parts[1].includes(',')) {
          findings.push({ code: 'comma_in_decimal', severity: 'high', token: tok });
          continue;
        }
      }
      const groups = intPart.split(',');
      if (groups[0].length === 0 || groups[0].length > 3) {
        findings.push({ code: 'bad_leading_comma_group', severity: 'high', token: tok });
      } else if (groups.slice(1).some((g) => g.length !== 3)) {
        findings.push({ code: 'bad_comma_group', severity: 'high', token: tok });
      }
    } else {
      const dotCount = (tok.match(/\./g) || []).length;
      if (dotCount >= 2 && !DATE_OR_SECTION_RE.test(tok) && !THAI_DATE_OR_SECTION_RE.test(tok)) {
        findings.push({ code: 'multi_dot_amount', severity: 'high', token: tok });
      } else if (dotCount === 1) {
        const [intPart, fracPart] = tok.split('.');
        if (intPart.length <= 3 && fracPart.length === 3 && intPart !== '0' && intPart !== '๐') {
          findings.push({ code: 'possible_comma_as_dot', severity: 'medium', token: tok });
        }
      }
    }
  }
  return findings;
}

export interface RawAuditSpan {
  kind: string;
  severity: 'high' | 'medium' | 'low';
  u0: number;
  u1: number;
  text: string;
  message: string;
  candidates: [string, number][];
  suggested_fix?: string | null;
}

export interface RawLineAudit {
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
  raw_spans: RawAuditSpan[];
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

/**
 * Layer 1 & 2: Exact port of `CTCAnalyzer` from `aksonocr_lite/audit.py`.
 * Analyzes (T, V) CTC probability array for numeric/dot-comma margin ambiguity,
 * blank-frame runner-up drops, and safe advisory '.' <-> ',' suggested fixes.
 */
export class CTCAnalyzer {
  private readonly chars: string[];
  private readonly riskThreshold: number;
  private readonly numMarginFlag: number;
  private readonly dotcommaMarginFlag: number;
  private readonly blankDcFlag: number;
  private readonly blankNumFlag: number;

  private readonly isNum: Uint8Array;
  private readonly isDigit: Uint8Array;
  private readonly isDotComma: Uint8Array;
  private readonly numOrDcIdx: number[] = [];
  private readonly dcIdx: number[] = [];
  private readonly dashIdx: number[] = [];
  private readonly isDash: Uint8Array;
  private readonly dotIdx: number;
  private readonly commaIdx: number;

  constructor(
    chars: string[],
    opts: {
      riskThreshold?: number;
      numMarginFlag?: number;
      dotcommaMarginFlag?: number;
      blankDcFlag?: number;
      blankNumFlag?: number;
    } = {},
  ) {
    this.chars = chars;
    this.riskThreshold = opts.riskThreshold ?? 0.25;
    this.numMarginFlag = opts.numMarginFlag ?? 0.65;
    this.dotcommaMarginFlag = opts.dotcommaMarginFlag ?? 0.75;
    this.blankDcFlag = opts.blankDcFlag ?? 0.04;
    this.blankNumFlag = opts.blankNumFlag ?? 0.1;

    const V = chars.length;
    this.isNum = new Uint8Array(V);
    this.isDigit = new Uint8Array(V);
    this.isDotComma = new Uint8Array(V);
    this.isDash = new Uint8Array(V);

    for (let i = 0; i < V; i++) {
      const c = chars[i];
      if (!c) continue;
      let allNum = true;
      let allDig = true;
      for (const ch of c) {
        if (!NUM_STREAM_CHARS.has(ch)) allNum = false;
        if (!ALL_DIGITS.has(ch)) allDig = false;
      }
      if (allNum) this.isNum[i] = 1;
      if (allDig) this.isDigit[i] = 1;
      if (DOT_COMMA.has(c)) {
        this.isDotComma[i] = 1;
        this.dcIdx.push(i);
      }
      if (allDig || DOT_COMMA.has(c)) {
        this.numOrDcIdx.push(i);
      }
      if (DASH_CHARS.has(c)) {
        this.isDash[i] = 1;
        this.dashIdx.push(i);
      }
    }
    this.dotIdx = chars.indexOf('.');
    this.commaIdx = chars.indexOf(',');
  }

  private top3At(probs: Float32Array, off: number, V: number): [string, number][] {
    let i1 = 0, i2 = 0, i3 = 0;
    let v1 = -1, v2 = -1, v3 = -1;
    for (let c = 0; c < V; c++) {
      const v = probs[off + c];
      if (v > v1) {
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = v; i1 = c;
      } else if (v > v2) {
        v3 = v2; i3 = i2;
        v2 = v; i2 = c;
      } else if (v > v3) {
        v3 = v; i3 = c;
      }
    }
    const label = (idx: number) => (idx === 0 ? '<blank>' : this.chars[idx] ?? '');
    return [
      [label(i1), round4(v1)],
      [label(i2), round4(v2)],
      [label(i3), round4(v3)],
    ];
  }

  private proposeSafeFix(
    probs: Float32Array,
    T: number,
    V: number,
    ids: Int32Array,
    top1: Float32Array,
    text: string,
    syntaxFindings: SyntaxFinding[],
  ): string | null {
    if (syntaxFindings.length === 0 || this.dotIdx < 0 || this.commaIdx < 0) return null;

    const seq: { ch: string; tb: number }[] = [];
    const blankDots: { pos: number; vDot: number }[] = [];
    let t = 0;
    let prev = 0;

    while (t < T) {
      const c = ids[t];
      if (c === 0) {
        const vDot = probs[t * V + this.dotIdx];
        if (vDot >= 0.02) blankDots.push({ pos: seq.length, vDot });
        prev = 0;
        t++;
        continue;
      }
      if (c !== prev) {
        let t2 = t;
        while (t2 + 1 < T && ids[t2 + 1] === c) t2++;
        let tb = t;
        let bestV = top1[t];
        for (let k = t + 1; k <= t2; k++) {
          if (top1[k] > bestV) {
            bestV = top1[k];
            tb = k;
          }
        }
        seq.push({ ch: this.chars[c] ?? '', tb });
        prev = c;
        t = t2 + 1;
        continue;
      }
      t++;
    }

    if (seq.map((s) => s.ch).join('') !== text) return null;

    const swappable: { idx: number; repl: string; altP: number }[] = [];
    for (let idx = 0; idx < seq.length; idx++) {
      const { ch, tb } = seq[idx];
      if (ch === '.' && probs[tb * V + this.commaIdx] >= 0.015) {
        swappable.push({ idx, repl: ',', altP: probs[tb * V + this.commaIdx] });
      } else if (ch === ',' && probs[tb * V + this.dotIdx] >= 0.015) {
        swappable.push({ idx, repl: '.', altP: probs[tb * V + this.dotIdx] });
      }
    }

    let bestCand: { score: number; text: string } | null = null;
    for (const sw of swappable) {
      const cand = seq.map((s, i) => (i === sw.idx ? sw.repl : s.ch)).join('');
      if (checkNumericSyntax(cand).length === 0) {
        if (!bestCand || sw.altP > bestCand.score) {
          bestCand = { score: sw.altP, text: cand };
        }
      }
    }
    if (!bestCand && swappable.length >= 2 && swappable.length <= 6) {
      for (let a = 0; a < swappable.length; a++) {
        for (let b = a + 1; b < swappable.length; b++) {
          const s1 = swappable[a];
          const s2 = swappable[b];
          const cand = seq
            .map((s, i) => (i === s1.idx ? s1.repl : i === s2.idx ? s2.repl : s.ch))
            .join('');
          if (checkNumericSyntax(cand).length === 0) {
            const sc = s1.altP * s2.altP;
            if (!bestCand || sc > bestCand.score) {
              bestCand = { score: sc, text: cand };
            }
          }
        }
      }
    }
    if (bestCand) return bestCand.text;

    if (syntaxFindings.some((f) => f.code === 'bad_comma_group')) {
      blankDots.sort((a, b) => b.vDot - a.vDot);
      for (const bd of blankDots) {
        const cand =
          seq.slice(0, bd.pos).map((s) => s.ch).join('') +
          '.' +
          seq.slice(bd.pos).map((s) => s.ch).join('');
        if (checkNumericSyntax(cand).length === 0) return cand;
      }
    }
    return null;
  }

  analyze(probs: Float32Array, T: number, V: number, text: string): RawLineAudit {
    if (!text) {
      return {
        risk_score: 1.0,
        needs_review: true,
        has_numeric: false,
        min_char_conf: 0,
        min_margin: 0,
        min_num_conf: 0,
        min_num_margin: 0,
        min_dotcomma_margin: 0,
        max_blank_num_alt: 0,
        max_blank_dotcomma_alt: 0,
        reasons: ['empty_recognition'],
        suggested_fix: null,
        raw_spans: [
          {
            kind: 'empty_recognition',
            severity: 'high',
            u0: 0,
            u1: 1,
            text: '',
            message: 'ตรวจพบกล่องข้อความแต่อ่านไม่ออก — อาจมีตัวเลขหรือข้อความหาย',
            candidates: [],
          },
        ],
      };
    }

    const ids = new Int32Array(T);
    const top1 = new Float32Array(T);
    const top2 = new Float32Array(T);
    const top2Ids = new Int32Array(T);

    for (let t = 0; t < T; t++) {
      const off = t * V;
      let i1 = 0, i2 = 0;
      let v1 = -1, v2 = -1;
      for (let c = 0; c < V; c++) {
        const v = probs[off + c];
        if (v > v1) {
          v2 = v1; i2 = i1;
          v1 = v; i1 = c;
        } else if (v > v2) {
          v2 = v; i2 = c;
        }
      }
      ids[t] = i1;
      top1[t] = v1;
      top2[t] = v2;
      top2Ids[t] = i2;
    }

    const confs: number[] = [];
    const emittedMargins: number[] = [];
    const numConfs: number[] = [];
    const numMargins: number[] = [];
    const dcMargins: number[] = [];

    let maxBlankAny = 0;
    let maxBlankNum = 0;
    let maxBlankDc = 0;
    const rawSpans: RawAuditSpan[] = [];

    let t = 0;
    let prev = 0;

    while (t < T) {
      const c = ids[t];
      if (c === 0) {
        const prevC = t > 0 ? ids[t - 1] : 0;
        const nextC = t + 1 < T ? ids[t + 1] : 0;
        const off = t * V;

        let bestDcV = 0;
        let bestDcI = -1;
        for (const dcI of this.dcIdx) {
          if (dcI !== prevC && dcI !== nextC) {
            const v = probs[off + dcI];
            if (v > bestDcV) {
              bestDcV = v;
              bestDcI = dcI;
            }
          }
        }
        if (bestDcV > maxBlankDc) maxBlankDc = bestDcV;
        if (bestDcV >= this.blankDcFlag && bestDcI >= 0) {
          rawSpans.push({
            kind: 'blank_dotcomma_drop',
            severity: bestDcV >= 0.12 ? 'high' : 'medium',
            u0: t / Math.max(T, 1),
            u1: (t + 1) / Math.max(T, 1),
            text: '',
            message: `อาจตกหล่น '${this.chars[bestDcI]}' (blank p=${probs[off].toFixed(2)}, alt p=${bestDcV.toFixed(2)})`,
            candidates: [
              ['<blank>', round4(probs[off])],
              [this.chars[bestDcI], round4(bestDcV)],
            ],
          });
        }

        let bestNumV = 0;
        let bestNumI = -1;
        for (const idx of this.numOrDcIdx) {
          const v = probs[off + idx];
          if (v > bestNumV) {
            bestNumV = v;
            bestNumI = idx;
          }
        }
        if (bestNumI >= 0 && bestNumI !== prevC && bestNumI !== nextC) {
          if (bestNumV > maxBlankNum) maxBlankNum = bestNumV;
          if (!this.isDotComma[bestNumI] && bestNumV >= this.blankNumFlag) {
            rawSpans.push({
              kind: 'blank_num_drop',
              severity: bestNumV >= 0.25 ? 'high' : 'medium',
              u0: t / Math.max(T, 1),
              u1: (t + 1) / Math.max(T, 1),
              text: '',
              message: `อาจตกหล่นตัวเลข '${this.chars[bestNumI]}' (alt p=${bestNumV.toFixed(2)})`,
              candidates: [
                ['<blank>', round4(probs[off])],
                [this.chars[bestNumI], round4(bestNumV)],
              ],
            });
          }
        }

        const altAny = top2[t];
        const t2i = top2Ids[t];
        if (altAny > maxBlankAny && t2i !== 0 && t2i !== prevC && t2i !== nextC) {
          maxBlankAny = altAny;
        }

        prev = 0;
        t++;
        continue;
      }

      if (c !== prev) {
        let t2 = t;
        while (t2 + 1 < T && ids[t2 + 1] === c) t2++;
        let tb = t;
        let qPeak = top1[t];
        for (let k = t + 1; k <= t2; k++) {
          if (top1[k] > qPeak) {
            qPeak = top1[k];
            tb = k;
          }
        }
        const qFirst = top1[t];
        let mPeak = top1[tb] - top2[tb];
        const ch = this.chars[c] ?? '';

        if (this.isDash[c] && this.dashIdx.length > 1) {
          const off = tb * V;
          let dashSum = 0;
          for (const di of this.dashIdx) dashSum += probs[off + di];
          let otherMax = 0;
          for (let ci = 0; ci < V; ci++) {
            if (!this.isDash[ci] && probs[off + ci] > otherMax) otherMax = probs[off + ci];
          }
          mPeak = Math.max(mPeak, dashSum - otherMax);
        }

        confs.push(qFirst);
        emittedMargins.push(mPeak);

        const isNm = Boolean(this.isNum[c]);
        const isDc = Boolean(this.isDotComma[c]);
        if (isNm) {
          numConfs.push(qPeak);
          numMargins.push(mPeak);
        }
        if (isDc) {
          dcMargins.push(mPeak);
        }

        if ((isDc && mPeak < this.dotcommaMarginFlag) || (isNm && mPeak < this.numMarginFlag)) {
          const cands = this.top3At(probs, tb * V, V);
          const sev: 'high' | 'medium' = mPeak < 0.35 ? 'high' : 'medium';
          const altStr = cands.length > 1 ? ` vs '${cands[1][0]}' (${cands[1][1].toFixed(2)})` : '';
          rawSpans.push({
            kind: isDc ? 'low_dotcomma_margin' : 'low_num_margin',
            severity: sev,
            u0: t / Math.max(T, 1),
            u1: (t2 + 1) / Math.max(T, 1),
            text: ch,
            message: `ไม่มั่นใจ '${ch}' (p=${qPeak.toFixed(2)}${altStr}, margin=${mPeak.toFixed(2)})`,
            candidates: cands,
          });
        } else if (!isNm && qPeak < 0.65) {
          const cands = this.top3At(probs, tb * V, V);
          rawSpans.push({
            kind: 'low_char_conf',
            severity: qPeak < 0.45 ? 'medium' : 'low',
            u0: t / Math.max(T, 1),
            u1: (t2 + 1) / Math.max(T, 1),
            text: ch,
            message: `ความมั่นใจต่ำ '${ch}' (p=${qPeak.toFixed(2)})`,
            candidates: cands,
          });
        }

        prev = c;
        t = t2 + 1;
        continue;
      }
      t++;
    }

    const minChar = confs.length > 0 ? Math.min(...confs) : 0;
    const minMarg = emittedMargins.length > 0 ? Math.min(...emittedMargins) : 0;
    const minNumC = numConfs.length > 0 ? Math.min(...numConfs) : 1;
    const minNumM = numMargins.length > 0 ? Math.min(...numMargins) : 1;
    const minDcM = dcMargins.length > 0 ? Math.min(...dcMargins) : 1;

    const syntaxFindings = checkNumericSyntax(text);
    const hasNum = hasDigits(text);
    const hasHighFmt = syntaxFindings.some((f) => f.severity === 'high');
    const hasMedFmt = syntaxFindings.some((f) => f.severity === 'medium');

    let risk: number;
    let needsRev: boolean;
    if (hasNum) {
      risk = Math.max(
        1 - minNumM,
        1 - minDcM,
        maxBlankNum,
        1.5 * maxBlankDc,
        0.5 * (1 - minChar),
        hasHighFmt ? 0.85 : hasMedFmt ? 0.7 : 0,
      );
      needsRev = risk >= this.riskThreshold || hasHighFmt;
    } else {
      risk = Math.max(0.75 * (1 - minMarg), 1 - minChar, 0.45 * maxBlankAny);
      needsRev = risk >= Math.max(this.riskThreshold, 0.38);
    }

    const reasons: string[] = [];
    if (hasNum && minDcM < this.dotcommaMarginFlag) reasons.push(`low_dotcomma_margin:${minDcM.toFixed(2)}`);
    if (hasNum && minNumM < this.numMarginFlag) reasons.push(`low_num_margin:${minNumM.toFixed(2)}`);
    if (hasNum && maxBlankDc >= this.blankDcFlag) reasons.push(`blank_dotcomma_drop:${maxBlankDc.toFixed(2)}`);
    if (hasNum && maxBlankNum >= this.blankNumFlag) reasons.push(`blank_num_drop:${maxBlankNum.toFixed(2)}`);

    const suggestedFix =
      syntaxFindings.length > 0
        ? this.proposeSafeFix(probs, T, V, ids, top1, text, syntaxFindings)
        : null;

    for (const f of syntaxFindings) {
      reasons.push(`${f.code}:${f.token}`);
      rawSpans.push({
        kind: 'format_anomaly',
        severity: f.severity,
        u0: 0,
        u1: 1,
        text: f.token,
        message:
          `รูปแบบตัวเลขผิดปกติ (${f.code}): '${f.token}'` +
          (suggestedFix ? ` → แนะนำ '${suggestedFix}'` : ''),
        candidates: suggestedFix
          ? [
              [f.token, round4(minNumC)],
              [suggestedFix, 0],
            ]
          : [],
        suggested_fix: suggestedFix,
      });
    }

    if (hasNum && needsRev && reasons.length === 0) {
      reasons.push(minChar < 0.7 ? `low_text_conf:${minChar.toFixed(2)}` : `low_margin:${Math.min(minNumM, minDcM).toFixed(2)}`);
    } else if (!hasNum && needsRev) {
      if (minChar < 0.7) reasons.push(`low_text_conf:${minChar.toFixed(2)}`);
      else if (minMarg < 0.65) reasons.push(`low_text_margin:${minMarg.toFixed(2)}`);
      else reasons.push(`blank_text_alt:${maxBlankAny.toFixed(2)}`);
    }

    return {
      risk_score: round4(risk),
      needs_review: needsRev,
      has_numeric: hasNum,
      min_char_conf: round4(minChar),
      min_margin: round4(minMarg),
      min_num_conf: round4(minNumC),
      min_num_margin: round4(minNumM),
      min_dotcomma_margin: round4(minDcM),
      max_blank_num_alt: round4(maxBlankNum),
      max_blank_dotcomma_alt: round4(maxBlankDc),
      reasons,
      suggested_fix: suggestedFix,
      raw_spans: rawSpans,
    };
  }
}

export function projectXSpanToQuad(
  poly: [number, number][],
  u0In: number,
  u1In: number,
  flipped180 = false,
): [number, number, number, number] {
  let u0 = Math.max(0, Math.min(1, u0In));
  let u1 = Math.max(u0, Math.min(1, u1In));
  if (flipped180) {
    const nu0 = 1 - u1;
    const nu1 = 1 - u0;
    u0 = nu0;
    u1 = nu1;
  }
  if (u1 - u0 < 0.01) {
    const mid = 0.5 * (u0 + u1);
    u0 = Math.max(0, mid - 0.01);
    u1 = Math.min(1, mid + 0.01);
  }
  const [tl, tr, br, bl] = poly;
  const c0: [number, number] = [tl[0] + u0 * (tr[0] - tl[0]), tl[1] + u0 * (tr[1] - tl[1])];
  const c1: [number, number] = [tl[0] + u1 * (tr[0] - tl[0]), tl[1] + u1 * (tr[1] - tl[1])];
  const c2: [number, number] = [bl[0] + u1 * (br[0] - bl[0]), bl[1] + u1 * (br[1] - bl[1])];
  const c3: [number, number] = [bl[0] + u0 * (br[0] - bl[0]), bl[1] + u0 * (br[1] - bl[1])];
  return [
    round1(Math.min(c0[0], c1[0], c2[0], c3[0])),
    round1(Math.min(c0[1], c1[1], c2[1], c3[1])),
    round1(Math.max(c0[0], c1[0], c2[0], c3[0])),
    round1(Math.max(c0[1], c1[1], c2[1], c3[1])),
  ];
}

export function materializeLineAudit(
  raw: RawLineAudit,
  poly: [number, number][],
  lineId: number,
  flipped180 = false,
  riskThreshold = 0.25,
): LineAudit {
  const spans: AuditSpan[] = raw.raw_spans.map((sp) => ({
    kind: sp.kind,
    severity: sp.severity,
    bbox: projectXSpanToQuad(poly, sp.u0, sp.u1, flipped180),
    text: sp.text,
    message: sp.message,
    candidates: sp.candidates,
    suggested_fix: sp.suggested_fix ?? null,
    line_id: lineId,
  }));
  const needsRev =
    raw.needs_review ||
    (raw.has_numeric && raw.risk_score >= riskThreshold) ||
    (!raw.has_numeric && raw.risk_score >= Math.max(riskThreshold, 0.38));

  return {
    risk_score: raw.risk_score,
    needs_review: needsRev,
    has_numeric: raw.has_numeric,
    min_char_conf: raw.min_char_conf,
    min_margin: raw.min_margin,
    min_num_conf: raw.min_num_conf,
    min_num_margin: raw.min_num_margin,
    min_dotcomma_margin: raw.min_dotcomma_margin,
    max_blank_num_alt: raw.max_blank_num_alt,
    max_blank_dotcomma_alt: raw.max_blank_dotcomma_alt,
    reasons: raw.reasons.slice(),
    suggested_fix: raw.suggested_fix,
    spans,
  };
}

/**
 * Cross-check Thai Buddhist-Era (พ.ศ.) vs English Common-Era (ค.ศ.) date pairs on bilingual cards/docs.
 */
export function auditThaiIdAndDates(lines: OcrLine[]): AuditSpan[] {
  const beDates: { idx: number; d: number; mo: number; yr: number; raw: string }[] = [];
  const ceDates: { idx: number; d: number; mo: number; yr: number; raw: string }[] = [];

  for (let i = 0; i < lines.length; i++) {
    const t = normThai(lines[i].text);
    for (const m of t.matchAll(THAI_BE_DATE_RE)) {
      const d = Number(thaiToArabic(m[1]));
      const mo = THAI_MONTH_MAP[m[2]];
      const yr = Number(thaiToArabic(m[3]));
      if (d >= 1 && d <= 31 && mo && yr >= 2450 && yr <= 2650) {
        beDates.push({ idx: i, d, mo, yr, raw: m[0] });
      }
    }
    for (const m of t.matchAll(ENG_CE_DATE_RE)) {
      const d = Number(m[1]);
      const mtok = m[2].toLowerCase();
      let mo = ENG_MONTH_MAP[mtok.slice(0, 3)];
      if (!mo) {
        for (const [k, v] of Object.entries(ENG_MONTH_MAP)) {
          if (mtok.includes(k)) {
            mo = v;
            break;
          }
        }
      }
      const yr = Number(m[3]);
      if (d >= 1 && d <= 31 && mo) {
        ceDates.push({ idx: i, d, mo, yr, raw: m[0] });
      }
    }
  }

  if (beDates.length === 0 || ceDates.length === 0) return [];
  const issues: AuditSpan[] = [];

  for (const ce of ceDates) {
    const cands = beDates.filter((b) => b.d === ce.d && b.mo === ce.mo);
    if (cands.length === 0) continue;
    const cb = lines[ce.idx].bbox;
    const ccx = 0.5 * (cb[0] + cb[2]);
    const ccy = 0.5 * (cb[1] + cb[3]);
    let bestBe = cands[0];
    let bestDist = Infinity;
    for (const b of cands) {
      const bb = lines[b.idx].bbox;
      const dist = (0.5 * (bb[0] + bb[2]) - ccx) ** 2 + (0.5 * (bb[1] + bb[3]) - ccy) ** 2;
      if (dist < bestDist) {
        bestDist = dist;
        bestBe = b;
      }
    }
    const expectedCe = bestBe.yr - 543;
    if (ce.yr !== expectedCe && ce.yr !== expectedCe % 100) {
      issues.push({
        kind: 'date_be_ce_mismatch',
        severity: 'high',
        bbox: [...lines[ce.idx].bbox],
        text: lines[ce.idx].text,
        message: `วันที่ พ.ศ./ค.ศ. ไม่ตรงกัน: '${ce.raw}' ขัดแย้งกับ '${bestBe.raw}' (ค.ศ. ที่ถูกต้องคือ ${expectedCe})`,
        candidates: [[lines[ce.idx].text, round4(lines[ce.idx].char_confidence)]],
        line_id: lines[ce.idx].id,
      });
    }
  }
  return issues;
}

/**
 * Pure TypeScript specular glare detector matching `mobile.detect_glare_occlusion()`.
 * 0% false positives on normal white scanned/digital paper (fast-exits if > 55% bright white).
 */
export function detectGlareOcclusion(img: RgbaImage, lines: OcrLine[]): AuditSpan[] {
  if (lines.length === 0) return [];
  const maxSide = 900;
  const scale = Math.min(1, maxSide / Math.max(img.width, img.height, 1));
  const work =
    scale < 0.999
      ? resizeRgba(img, Math.max(1, Math.round(img.width * scale)), Math.max(1, Math.round(img.height * scale)))
      : img;

  const W = work.width;
  const H = work.height;
  const total = W * H;
  const S = new Uint8Array(total);
  const V = new Uint8Array(total);
  const bright = new Uint8Array(total);
  let brightCount = 0;
  const d = work.data;

  for (let i = 0; i < total; i++) {
    const p = i * 4;
    const r = d[p], g = d[p + 1], b = d[p + 2];
    const max = r > g ? (r > b ? r : b) : g > b ? g : b;
    const min = r < g ? (r < b ? r : b) : g < b ? g : b;
    const sat = max === 0 ? 0 : Math.round(((max - min) * 255) / max);
    S[i] = sat;
    V[i] = max;
    if (max >= 245 && sat <= 20) {
      bright[i] = 1;
      brightCount++;
    }
  }

  // Fast exit on white paper documents
  if (brightCount / Math.max(total, 1) > 0.55) return [];

  // Connected components on bright hotspots
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  const glareMask = new Uint8Array(total);
  const haloR = Math.max(8, Math.round(0.018 * Math.min(H, W)));
  let anyGlare = false;

  for (let i = 0; i < total; i++) {
    if (bright[i] === 0 || visited[i] === 1) continue;
    let head = 0, tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    const comp: number[] = [];
    let minX = W, maxX = 0, minY = H, maxY = 0;

    while (head < tail) {
      const idx = queue[head++];
      comp.push(idx);
      const cy = Math.floor(idx / W);
      const cx = idx - cy * W;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= W) continue;
          const nIdx = ny * W + nx;
          if (bright[nIdx] === 1 && visited[nIdx] === 0) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
      }
    }

    if (comp.length < 35 || comp.length > 0.35 * total) continue;

    // Sample local halo ring around bounding box
    const x0 = Math.max(0, minX - haloR);
    const y0 = Math.max(0, minY - haloR);
    const x1 = Math.min(W - 1, maxX + haloR);
    const y1 = Math.min(H - 1, maxY + haloR);
    const haloS: number[] = [];
    const haloV: number[] = [];
    const step = Math.max(1, Math.floor((x1 - x0 + y1 - y0) / 80));
    for (let y = y0; y <= y1; y += step) {
      for (let x = x0; x <= x1; x += step) {
        const idx = y * W + x;
        if (bright[idx] === 0) {
          haloS.push(S[idx]);
          haloV.push(V[idx]);
        }
      }
    }
    if (haloS.length < 16) continue;
    haloS.sort((a, b) => a - b);
    haloV.sort((a, b) => a - b);
    const medS = haloS[Math.floor(haloS.length / 2)];
    const medV = haloV[Math.floor(haloV.length / 2)];

    if (medS >= 22 || medV <= 228) {
      anyGlare = true;
      for (const idx of comp) glareMask[idx] = 1;
    }
  }

  if (!anyGlare) return [];
  const issues: AuditSpan[] = [];

  for (const line of lines) {
    const [bx0, by0, bx1, by1] = line.bbox;
    const lh = Math.max(4, by1 - by0);
    const ex0 = Math.max(0, Math.round((bx0 - 0.5 * lh) * scale));
    const ey0 = Math.max(0, Math.round(by0 * scale));
    const ex1 = Math.min(W, Math.round((bx1 + 0.5 * lh) * scale));
    const ey1 = Math.min(H, Math.round(by1 * scale));
    if (ex1 <= ex0 || ey1 <= ey0) continue;

    let gPx = 0;
    for (let y = ey0; y < ey1; y++) {
      const rowOff = y * W;
      for (let x = ex0; x < ex1; x++) {
        if (glareMask[rowOff + x] === 1) gPx++;
      }
    }
    const areaL = Math.max(1, (ex1 - ex0) * (ey1 - ey0));
    if (gPx >= 12 && gPx / areaL >= 0.04) {
      if (line.audit) {
        line.audit.needs_review = true;
        line.audit.risk_score = round4(Math.max(line.audit.risk_score, 0.85));
        if (!line.audit.reasons.includes('glare_occlusion')) {
          line.audit.reasons.push('glare_occlusion');
        }
      }
      issues.push({
        kind: 'glare_occlusion',
        severity: 'high',
        bbox: [...line.bbox],
        text: line.text,
        message: `แสงสะท้อน/แฟลชบังข้อความ ${Math.round((100 * gPx) / areaL)}% — กรุณาตรวจจากเอกสารจริง`,
        candidates: [],
        line_id: line.id,
      });
    }
  }
  return issues;
}
