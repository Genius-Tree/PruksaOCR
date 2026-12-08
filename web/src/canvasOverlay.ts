import type { OcrLine, OcrPageResult } from './ocr/types';

export type OverlayMode = 'all' | 'issues' | 'blocks' | 'none';

export interface CanvasRenderState {
  image: ImageData;
  result: OcrPageResult | null;
  overlayMode: OverlayMode;
  selectedLineId: number | null;
  hoveredLineId: number | null;
}

function lineRiskTier(line: OcrLine): 'ok' | 'medium' | 'high' {
  const a = line.audit;
  if (!a || !a.needs_review) return 'ok';
  if (a.risk_score >= 0.65 || a.spans.some((s) => s.severity === 'high')) return 'high';
  return 'medium';
}

/**
 * Draw document bitmap + color-coded grounded bounding boxes & Thai QR overlays on `<canvas>`.
 */
export function renderDocumentCanvas(
  canvas: HTMLCanvasElement,
  state: CanvasRenderState,
): void {
  const { image, result, overlayMode, selectedLineId, hoveredLineId } = state;
  if (canvas.width !== image.width || canvas.height !== image.height) {
    canvas.width = image.width;
    canvas.height = image.height;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.putImageData(image, 0, 0);
  if (!result || overlayMode === 'none') return;

  const scaleStroke = Math.max(1.5, Math.min(4, Math.max(image.width, image.height) / 550));

  // Optional layout block frames
  if (overlayMode === 'blocks') {
    ctx.save();
    for (const blk of result.blocks) {
      const [x0, y0, x1, y1] = blk.bbox;
      ctx.strokeStyle = 'rgba(79, 70, 229, 0.75)';
      ctx.fillStyle = 'rgba(79, 70, 229, 0.06)';
      ctx.lineWidth = scaleStroke * 1.1;
      ctx.setLineDash([8, 5]);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

      // Block order badge
      ctx.setLineDash([]);
      const badgeText = `#${blk.order ?? blk.id + 1} ${blk.label}`;
      ctx.font = `600 ${Math.round(11 * scaleStroke * 0.7)}px ui-monospace, monospace`;
      const tw = ctx.measureText(badgeText).width + 10;
      const th = Math.round(16 * scaleStroke * 0.75);
      ctx.fillStyle = 'rgba(79, 70, 229, 0.9)';
      ctx.fillRect(x0, Math.max(0, y0 - th), tw, th);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(badgeText, x0 + 5, Math.max(th - 4, y0 - 4));
    }
    ctx.restore();
  }

  // Draw OCR text lines
  for (const line of result.lines) {
    const tier = lineRiskTier(line);
    const isSelected = line.id === selectedLineId;
    const isHovered = line.id === hoveredLineId;

    if (overlayMode === 'issues' && tier === 'ok' && !isSelected) continue;

    let stroke = 'rgba(16, 185, 129, 0.85)';
    let fill = 'rgba(16, 185, 129, 0.09)';
    if (tier === 'medium') {
      stroke = 'rgba(245, 158, 11, 0.95)';
      fill = 'rgba(245, 158, 11, 0.17)';
    } else if (tier === 'high') {
      stroke = 'rgba(239, 68, 68, 0.95)';
      fill = 'rgba(239, 68, 68, 0.19)';
    }

    if (isSelected) {
      fill = tier === 'high' ? 'rgba(239, 68, 68, 0.30)' : 'rgba(5, 150, 105, 0.28)';
    } else if (isHovered) {
      fill = tier === 'high' ? 'rgba(239, 68, 68, 0.24)' : 'rgba(5, 150, 105, 0.20)';
    }

    ctx.save();
    ctx.beginPath();
    if (line.poly && line.poly.length === 4) {
      ctx.moveTo(line.poly[0][0], line.poly[0][1]);
      ctx.lineTo(line.poly[1][0], line.poly[1][1]);
      ctx.lineTo(line.poly[2][0], line.poly[2][1]);
      ctx.lineTo(line.poly[3][0], line.poly[3][1]);
      ctx.closePath();
    } else {
      const [x0, y0, x1, y1] = line.bbox;
      ctx.rect(x0, y0, x1 - x0, y1 - y0);
    }
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = isSelected ? scaleStroke * 2.1 : isHovered ? scaleStroke * 1.5 : scaleStroke;
    ctx.strokeStyle = stroke;
    ctx.stroke();

    // Highlight specific uncertain sub-spans inside line
    if (line.audit && line.audit.spans.length > 0) {
      for (const sp of line.audit.spans) {
        if (sp.kind === 'low_dotcomma_margin' || sp.kind === 'low_num_margin' || sp.kind === 'blank_dotcomma_drop') {
          const [sx0, sy0, sx1, sy1] = sp.bbox;
          ctx.fillStyle = sp.severity === 'high' ? 'rgba(239, 68, 68, 0.35)' : 'rgba(245, 158, 11, 0.32)';
          ctx.fillRect(sx0, sy0, Math.max(4, sx1 - sx0), Math.max(4, sy1 - sy0));
        }
      }
    }
    ctx.restore();
  }

  // Draw decoded Thai QR code frames
  if (result.qr_codes && result.qr_codes.length > 0) {
    ctx.save();
    for (const qr of result.qr_codes) {
      const [x0, y0, x1, y1] = qr.bbox;
      const valid = qr.parsed?.crc_valid;
      ctx.strokeStyle = valid ? '#06b6d4' : '#ef4444';
      ctx.fillStyle = valid ? 'rgba(6, 182, 212, 0.12)' : 'rgba(239, 68, 68, 0.16)';
      ctx.lineWidth = scaleStroke * 1.6;
      ctx.setLineDash([7, 4]);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

      ctx.setLineDash([]);
      const label = valid
        ? qr.parsed?.standard === 'bot_slip_verify'
          ? 'BOT QR ✓ CRC16'
          : 'PromptPay QR ✓ CRC16'
        : 'QR';
      ctx.font = `700 ${Math.round(12 * scaleStroke * 0.72)}px ui-monospace, monospace`;
      const tw = ctx.measureText(label).width + 12;
      const th = Math.round(18 * scaleStroke * 0.75);
      ctx.fillStyle = valid ? '#0891b2' : '#dc2626';
      ctx.fillRect(x0, Math.max(0, y0 - th), tw, th);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, x0 + 6, Math.max(th - 4, y0 - 4));
    }
    ctx.restore();
  }
}

export function hitTestLine(
  canvas: HTMLCanvasElement,
  clientX: number,
  clientY: number,
  result: OcrPageResult | null,
): number | null {
  if (!result) return null;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const x = ((clientX - rect.left) / rect.width) * canvas.width;
  const y = ((clientY - rect.top) / rect.height) * canvas.height;

  // Prefer smallest matching bounding box
  let bestId: number | null = null;
  let bestArea = Infinity;
  for (const line of result.lines) {
    const [x0, y0, x1, y1] = line.bbox;
    if (x >= x0 - 3 && x <= x1 + 3 && y >= y0 - 3 && y <= y1 + 3) {
      const area = (x1 - x0) * (y1 - y0);
      if (area < bestArea) {
        bestArea = area;
        bestId = line.id;
      }
    }
  }
  return bestId;
}
