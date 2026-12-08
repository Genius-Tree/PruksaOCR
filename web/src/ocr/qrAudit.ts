import jsQR from 'jsqr';
import { cropRectRgba, resizeRgba, type RgbaImage } from './image';
import { normThai, thaiToArabic } from './audit';
import type { AuditSpan, OcrLine, ParsedThaiQr, QrResult } from './types';

const BOT_BANK_CODES: Record<string, { name: string; aliases: string[] }> = {
  '002': { name: 'Bangkok Bank', aliases: ['กรุงเทพ', 'bangkok bank', 'bbl', 'บัวหลวง'] },
  '004': { name: 'Kasikornbank', aliases: ['กสิกร', 'kasikorn', 'kbank', 'k+', 'k plus', 'k-plus'] },
  '006': { name: 'Krungthai Bank', aliases: ['กรุงไทย', 'krungthai', 'ktb', 'next'] },
  '011': { name: 'TMBThanachart', aliases: ['ทหารไทย', 'ธนชาต', 'ttb', 'tmb', 'thanachart'] },
  '014': { name: 'Siam Commercial Bank', aliases: ['ไทยพาณิชย์', 'scb', 'siam commercial'] },
  '022': { name: 'CIMB Thai', aliases: ['ซีไอเอ็มบี', 'cimb'] },
  '024': { name: 'UOB Thailand', aliases: ['ยูโอบี', 'uob'] },
  '025': { name: 'Bank of Ayudhya', aliases: ['กรุงศรี', 'krungsri', 'ayudhya', 'bay', 'kma'] },
  '030': { name: 'Government Savings Bank', aliases: ['ออมสิน', 'gsb', 'mymo'] },
  '033': { name: 'GH Bank', aliases: ['อาคารสงเคราะห์', 'ธอส', 'ghb', 'gh bank'] },
  '034': { name: 'BAAC', aliases: ['ธ.ก.ส', 'ธกส', 'เพื่อการเกษตร', 'baac', 'a-mobile'] },
  '066': { name: 'Islamic Bank', aliases: ['อิสลาม', 'ibank'] },
  '067': { name: 'TISCO', aliases: ['ทิสโก้', 'tisco'] },
  '069': { name: 'Kiatnakin Phatra', aliases: ['เกียรตินาคิน', 'kkp', 'kiatnakin'] },
  '073': { name: 'Land and Houses Bank', aliases: ['แลนด์ แอนด์ เฮ้าส์', 'lh bank', 'lhb'] },
};

const REF_TOKEN_RE = /[A-Za-z0-9][A-Za-z0-9_-]{9,39}/g;
const AMOUNT_RE = /(?:฿|\$)?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})|[0-9]+\.[0-9]{2})/;

/**
 * Standard EMVCo / BOT CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF, xorout=0x0000).
 */
export function crc16CcittFalse(str: string): string {
  let crc = 0xffff;
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code > 0x7f) return '';
    crc ^= code << 8;
    for (let bit = 0; bit < 8; bit++) {
      if (crc & 0x8000) crc = ((crc << 1) ^ 0x1021) & 0xffff;
      else crc = (crc << 1) & 0xffff;
    }
  }
  return crc.toString(16).toUpperCase().padStart(4, '0');
}

export function verifyEmvcoCrc(payload: string, crcTag = '63'): boolean {
  if (!payload || payload.length < 8) return false;
  if (payload.slice(-8, -4) !== `${crcTag}04`) return false;
  const expected = payload.slice(-4).toUpperCase();
  if (!/^[0-9A-F]{4}$/.test(expected)) return false;
  return crc16CcittFalse(payload.slice(0, -4)) === expected;
}

export function parseEmvcoTlv(payload: string): Record<string, string> | null {
  const out: Record<string, string> = {};
  let i = 0;
  const n = payload.length;
  while (i + 4 <= n) {
    const tag = payload.slice(i, i + 2);
    const lenS = payload.slice(i + 2, i + 4);
    if (!/^\d{2}$/.test(tag) || !/^\d{2}$/.test(lenS)) return null;
    const ln = Number(lenS);
    i += 4;
    if (i + ln > n) return null;
    out[tag] = payload.slice(i, i + ln);
    i += ln;
  }
  return i === n ? out : null;
}

function extractEmbeddedYyyymmdd(ref: string): [number, number, number] | null {
  if (ref.length >= 8 && /^\d{8}/.test(ref)) {
    const y = Number(ref.slice(0, 4));
    const m = Number(ref.slice(4, 6));
    const d = Number(ref.slice(6, 8));
    if (y >= 2018 && y <= 2035 && m >= 1 && m <= 12 && d >= 1 && d <= 31) {
      return [y, m, d];
    }
  }
  return null;
}

export function parseThaiQrPayload(payload: string): ParsedThaiQr | null {
  const raw = (payload || '').trim();
  if (raw.length < 20) return null;
  const tags = parseEmvcoTlv(raw);
  if (!tags) return null;

  // Standard 1: BOT Slip-Verify Mini-QR
  if (tags['00'] && tags['91'] && (tags['51'] || '').toUpperCase() === 'TH') {
    const sub = parseEmvcoTlv(tags['00']);
    if (sub && sub['00'] === '000001' && sub['01'] && sub['02']) {
      const bankCode = sub['01'].trim();
      const transRef = sub['02'].trim();
      const bankName = BOT_BANK_CODES[bankCode]?.name ?? `BOT-${bankCode}`;
      return {
        standard: 'bot_slip_verify',
        crc_valid: verifyEmvcoCrc(raw, '91'),
        bank_code: bankCode,
        bank_name: bankName,
        trans_ref: transRef,
        embedded_date: extractEmbeddedYyyymmdd(transRef),
        raw,
      };
    }
  }

  // Standard 2: EMVCo Thai PromptPay Credit Transfer (Tag 29) or Bill Payment (Tag 30)
  if (tags['00'] === '01' && tags['63'] && (tags['53'] === '764' || tags['29'] || tags['30'])) {
    const sub29 = tags['29'] ? parseEmvcoTlv(tags['29']) || {} : {};
    const sub30 = tags['30'] ? parseEmvcoTlv(tags['30']) || {} : {};
    const aid29 = (sub29['00'] || '').toUpperCase();
    const aid30 = (sub30['00'] || '').toUpperCase();
    const isThaiPp =
      tags['53'] === '764' ||
      aid29.includes('A000000677010111') ||
      aid30.includes('A000000677010112');
    if (!isThaiPp) return null;

    let amount: number | null = null;
    if (tags['54']) {
      const parsed = Number(tags['54']);
      if (Number.isFinite(parsed)) amount = parsed;
    }
    let mobile: string | null = null;
    if (sub29['01']) {
      const mRaw = sub29['01'].trim();
      if (mRaw.startsWith('0066') && mRaw.length >= 12) mobile = '0' + mRaw.slice(4);
      else if (/^\d+$/.test(mRaw)) mobile = mRaw;
    }
    let taxId: string | null = sub29['02']?.trim() || null;
    const billerId: string | null = sub30['01']?.trim() || null;
    if (!taxId && billerId && billerId.length >= 13 && /^\d{13}/.test(billerId)) {
      taxId = billerId.slice(0, 13);
    }
    const sub62 = tags['62'] ? parseEmvcoTlv(tags['62']) || {} : {};
    const ref1 = sub30['02']?.trim() || sub62['05']?.trim() || sub62['01']?.trim() || null;
    const ref2 = sub30['03']?.trim() || null;

    return {
      standard: 'promptpay_payment',
      crc_valid: verifyEmvcoCrc(raw, '63'),
      amount,
      currency: tags['53'] === '764' ? 'THB' : tags['53'] || '',
      mobile,
      tax_id: taxId,
      biller_id: billerId,
      ref1,
      ref2,
      raw,
    };
  }

  return null;
}

function scanQrInRegion(
  img: RgbaImage,
  ox = 0,
  oy = 0,
  scale = 1,
): QrResult | null {
  const res = jsQR(img.data, img.width, img.height, { inversionAttempts: 'attemptBoth' });
  if (!res || !res.data.trim()) return null;
  const loc = res.location;
  const xs = [loc.topLeftCorner.x, loc.topRightCorner.x, loc.bottomRightCorner.x, loc.bottomLeftCorner.x];
  const ys = [loc.topLeftCorner.y, loc.topRightCorner.y, loc.bottomRightCorner.y, loc.bottomLeftCorner.y];
  const inv = 1 / scale;
  const payload = res.data.trim();
  return {
    payload,
    bbox: [
      Math.round((ox + Math.min(...xs) * inv) * 10) / 10,
      Math.round((oy + Math.min(...ys) * inv) * 10) / 10,
      Math.round((ox + Math.max(...xs) * inv) * 10) / 10,
      Math.round((oy + Math.max(...ys) * inv) * 10) / 10,
    ],
    parsed: parseThaiQrPayload(payload),
  };
}

function decodeQrsMultiRegion(img: RgbaImage): QrResult[] {
  const found: QrResult[] = [];
  const seen = new Set<string>();
  const add = (r: QrResult | null) => {
    if (r && !seen.has(r.payload)) {
      seen.add(r.payload);
      found.push(r);
    }
  };

  // 1. Full image (downscaled if huge for speed)
  const maxDim = Math.max(img.width, img.height);
  const fullScale = maxDim > 1100 ? 1100 / maxDim : 1;
  const fullWork =
    fullScale < 1
      ? resizeRgba(img, Math.round(img.width * fullScale), Math.round(img.height * fullScale))
      : img;
  add(scanQrInRegion(fullWork, 0, 0, fullScale));

  // 2. If not found, probe common Thai slip QR zones (bottom-right, bottom-left, center-bottom)
  if (found.length === 0 && img.width >= 200 && img.height >= 200) {
    const W = img.width;
    const H = img.height;
    const regions: [number, number, number, number][] = [
      [Math.floor(W * 0.45), Math.floor(H * 0.48), Math.ceil(W * 0.55), Math.ceil(H * 0.52)],
      [0, Math.floor(H * 0.48), Math.ceil(W * 0.55), Math.ceil(H * 0.52)],
      [Math.floor(W * 0.2), Math.floor(H * 0.55), Math.ceil(W * 0.6), Math.ceil(H * 0.45)],
    ];
    for (const [rx, ry, rw, rh] of regions) {
      const sub = cropRectRgba(img, rx, ry, rw, rh);
      add(scanQrInRegion(sub, rx, ry, 1));
      if (found.length > 0) break;
    }
  }
  return found;
}

function similarity(a: string, b: string): number {
  const s1 = a.toUpperCase();
  const s2 = b.toUpperCase();
  if (s1 === s2) return 1;
  const maxL = Math.max(s1.length, s2.length);
  if (maxL === 0) return 1;
  // Levenshtein distance
  const prev = new Int32Array(s2.length + 1);
  const curr = new Int32Array(s2.length + 1);
  for (let j = 0; j <= s2.length; j++) prev[j] = j;
  for (let i = 1; i <= s1.length; i++) {
    curr[0] = i;
    for (let j = 1; j <= s2.length; j++) {
      const cost = s1[i - 1] === s2[j - 1] ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    prev.set(curr);
  }
  return 1 - prev[s2.length] / maxL;
}

/**
 * Decode BOT Slip-Verify Mini-QR & PromptPay EMVCo QR codes and cross-verify against OCR text.
 * Never mutates OCR text — only emits transparent AuditSpans on genuine mismatches.
 */
export function auditSlipAndQr(
  img: RgbaImage,
  lines: OcrLine[],
): { issues: AuditSpan[]; qrs: QrResult[] } {
  const qrs = decodeQrsMultiRegion(img);
  const issues: AuditSpan[] = [];
  if (qrs.length === 0) return { issues, qrs };

  const allText = lines.map((l) => normThai(l.text)).join('\n');
  const allArabic = thaiToArabic(allText);

  for (const qr of qrs) {
    const p = qr.parsed;
    if (!p) continue;
    if (!p.crc_valid) {
      issues.push({
        kind: 'qr_crc_invalid',
        severity: 'high',
        bbox: [...qr.bbox],
        text: qr.payload.slice(0, 48),
        message: 'CRC-16 ของ Thai QR ไม่ผ่านการตรวจสอบ — QR อาจเสียหายหรือถูกแก้ไข',
        candidates: [],
      });
      continue;
    }

    if (p.standard === 'bot_slip_verify' && p.trans_ref) {
      const refClean = p.trans_ref.replace(/\s+/g, '');
      const exactMatch = allText.replace(/\s+/g, '').toUpperCase().includes(refClean.toUpperCase());
      if (!exactMatch) {
        // Find closest OCR ref token to show exact diff
        let bestTok = '';
        let bestSim = 0;
        let bestLine: OcrLine | null = null;
        for (const l of lines) {
          for (const m of normThai(l.text).matchAll(REF_TOKEN_RE)) {
            const sim = similarity(m[0], refClean);
            if (sim > bestSim) {
              bestSim = sim;
              bestTok = m[0];
              bestLine = l;
            }
          }
        }
        if (bestLine && bestSim >= 0.55) {
          issues.push({
            kind: 'slip_qr_ref_mismatch',
            severity: 'high',
            bbox: [...bestLine.bbox],
            text: bestTok,
            message: `รหัสอ้างอิง OCR '${bestTok}' ไม่ตรงกับ BOT Mini-QR '${refClean}' (ธนาคาร ${p.bank_name})`,
            candidates: [
              [bestTok, bestLine.char_confidence],
              [refClean, 1.0],
            ],
            suggested_fix: refClean,
            line_id: bestLine.id,
          });
        }
      }
    }

    if (p.standard === 'promptpay_payment' && p.amount !== null && p.amount !== undefined && p.amount > 0) {
      // Check if any OCR amount matches the CRC16-verified PromptPay amount
      let foundMatch = false;
      let closestLine: OcrLine | null = null;
      let closestNumStr = '';
      let closestDiff = Infinity;

      for (const l of lines) {
        const m = thaiToArabic(normThai(l.text)).match(AMOUNT_RE);
        if (!m) continue;
        const val = Number(m[1].replace(/,/g, ''));
        if (!Number.isFinite(val)) continue;
        const diff = Math.abs(val - p.amount);
        if (diff <= 0.01) {
          foundMatch = true;
          break;
        }
        if (diff < closestDiff) {
          closestDiff = diff;
          closestLine = l;
          closestNumStr = m[1];
        }
      }
      if (!foundMatch && closestLine) {
        const expStr = p.amount.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        issues.push({
          kind: 'slip_qr_amount_mismatch',
          severity: 'high',
          bbox: [...closestLine.bbox],
          text: closestNumStr,
          message: `ยอดเงิน OCR '${closestNumStr}' ไม่ตรงกับ PromptPay QR (CRC16 ยืนยัน ${expStr} บาท)`,
          candidates: [
            [closestNumStr, closestLine.char_confidence],
            [expStr, 1.0],
          ],
          suggested_fix: expStr,
          line_id: closestLine.id,
        });
      }
    }
  }

  void allArabic;
  return { issues, qrs };
}
