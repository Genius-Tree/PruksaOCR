import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

export interface LoadedPdf {
  doc: pdfjsLib.PDFDocumentProxy;
  numPages: number;
  destroy: () => Promise<void>;
}

export async function loadPdfFromFile(file: File): Promise<LoadedPdf> {
  const data = new Uint8Array(await file.arrayBuffer());
  const doc = await pdfjsLib.getDocument({ data }).promise;
  return {
    doc,
    numPages: doc.numPages,
    destroy: () => doc.destroy(),
  };
}

/**
 * Render a 1-indexed PDF page to an HTMLCanvasElement at ~150 DPI (scale = 2.08),
 * matching PruksaOCR's default Python `dpi=150` rendering resolution.
 */
export async function renderPdfPageToImageData(
  doc: pdfjsLib.PDFDocumentProxy,
  pageNumber: number,
  dpi = 150,
): Promise<{ imageData: ImageData; canvas: HTMLCanvasElement }> {
  const page = await doc.getPage(pageNumber);
  const scale = dpi / 72;
  const viewport = page.getViewport({ scale });
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(viewport.width);
  canvas.height = Math.round(viewport.height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('ไม่สามารถสร้าง Canvas 2D context ได้');
  // Fill opaque white background so transparent PDFs stay crisp for DBNet
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  await page.render({ canvasContext: ctx, viewport }).promise;
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return { imageData, canvas };
}
