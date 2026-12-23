"""Page dewarping for photographed documents: the MonkeyOCRv2 document preprocessor (Apache-2.0).

A U2NETP net segments the page, the largest connected component masks the input, and a Swin-based net predicts
a backward sampling grid at 512x512 that is upsampled to the full image and applied with cv2.remap.
It helps photos, not scans, so by default (`Config.dewarp = "auto"`) a page is flattened only when its text lines say that
it was photographed (`looks_photographed`). The weights (~290 MB) are not fetched before the first such page.
"""
from __future__ import annotations

import cv2
import numpy as np

from .models import session

S = 512


def looks_photographed(quads, page_w: float, limit_deg: float = 1.5, min_lines: int = 4) -> bool:
    """Do the text lines of a page lean, or lean by different amounts?

    A scan has level, parallel lines. Perspective and curled paper fan them out, a hand-held camera tilts them. Boxes
    too short to measure are left out and longer ones weigh more. At 1.5 degrees 2 of 258 scanned government letters
    fire, and `Dewarper` still leaves those alone because the sheet fills the picture."""
    slopes, lengths = [], []
    for q in quads:
        along = (q[1] - q[0]) + (q[2] - q[3])
        length = float(np.linalg.norm(along)) / 2
        height = float(np.linalg.norm((q[3] - q[0]) + (q[2] - q[1]))) / 2
        if length >= 4 * height and length >= 0.08 * page_w:
            slopes.append((np.degrees(np.arctan2(along[1], along[0])) + 45.0) % 90.0 - 45.0)
            lengths.append(length)
    if len(slopes) < min_lines:
        return False
    order = np.argsort(slopes)
    share = np.cumsum(np.asarray(lengths)[order])
    lo, mid, hi = np.asarray(slopes)[order][np.searchsorted(share, share[-1] * np.array([0.1, 0.5, 0.9]))]
    return bool(abs(mid) > limit_deg or hi - lo > limit_deg)


def left_out(quads, grid: np.ndarray, slack: float = 0.25) -> tuple[list, list]:
    """The boxes that a sampling grid (2, h, w), in the same pixels as `quads`, leaves out of the flat picture, and those
    it cuts: the middle is inside, an end more than `slack` box heights outside. Text boxes are drawn a little wider than
    the print, so less than that cuts nothing: 0.18 at most on 108 photos, 0.33 and more where a digit was lost."""
    rim = np.concatenate([grid[:, 0], grid[:, :, -1], grid[:, -1, ::-1], grid[:, ::-1, 0]], 1).T.astype(np.float32)
    outside = lambda p: -cv2.pointPolygonTest(rim, (float(p[0]), float(p[1])), True)
    lost, cut = [], []
    for q in quads:
        height = float(np.linalg.norm((q[3] - q[0]) + (q[2] - q[1]))) / 2
        if outside(np.mean(q, 0)) > 0:
            lost.append(q)
        elif max(outside((q[0] + q[3]) / 2), outside((q[1] + q[2]) / 2)) > slack * height:
            cut.append(q)
    return lost, cut


def _resize_align_corners(a: np.ndarray, H: int, W: int) -> np.ndarray:
    """Bilinear resize of a (h, w) map with align_corners=True semantics (torch F.interpolate)."""
    h, w = a.shape
    ys = np.linspace(0, h - 1, H, dtype=np.float32)
    xs = np.linspace(0, w - 1, W, dtype=np.float32)
    mx, my = np.meshgrid(xs, ys)
    return cv2.remap(a.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _net_input(img_bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(img_bgr[:, :, ::-1].astype(np.float32) / 255.0, (S, S), interpolation=cv2.INTER_AREA)
    return small.transpose(2, 0, 1)[None].copy()


class Dewarper:
    def __init__(self, device: str = "auto", mask_thresh: float = 0.8, skip_coverage: float = 0.9, min_text: float = 0.2):
        """skip_coverage: leave the image alone when the page fills at least this fraction of it. Scans and
        born-digital pages fill ~100% and only lose detail when resampled (MDPBench-th digital pages: 89.4
        unwarped vs 87.3 warped); photos with background around the page measure 0.26-0.85.
        min_text: see `__call__`. The outline of the text covers 0.43 of the sheet or more on 108 photos, and 0.11 or
        less where the desk was taken for it."""
        self.mask = session("dewarp_mask.onnx", device, keep_memory=False)   # with memory kept, the two hold 2 GB more
        self.grid = session("dewarp_grid.onnx", device, keep_memory=False)
        self.mask_thresh, self.skip_coverage, self.min_text = mask_thresh, skip_coverage, min_text

    def __call__(self, img_bgr: np.ndarray, margin: float = 0.03, quads=(), wanted=None) -> tuple[np.ndarray, bool]:
        """-> (dewarped BGR image, applied). Give it the page upright: a sheet on its side or slanted comes out bent.

        The picture is first cut to the sheet, `margin` of the frame wider on each side. The net spreads the sheet over the
        whole output, so a landscape page in a portrait photo would otherwise come out stretched.

        Only one sheet comes out, so what lies beside it is lost. With `quads`, the text boxes found in the picture, the
        photo is left as it is when
        - a line would be cut, or left out though it lies on another piece of paper;
        - `wanted(lines that would be left out)` says so. Print on packages and the like may go, as on 16 of 120 photos;
        - the text covers less than `min_text` of the "sheet": the net took the desk for a page that lies far away."""
        H, W = img_bgr.shape[:2]
        x = _net_input(img_bgr)
        m = (self.mask.run(None, {"x": x})[0][0, 0] > self.mask_thresh).astype(np.uint8)
        paper = m
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1:
            m = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        if not 0.02 <= m.mean() < self.skip_coverage:
            return img_bgr, False
        area = float(m.mean()) * H * W
        xs, ys = np.flatnonzero(m.any(0)) / S, np.flatnonzero(m.any(1)) / S
        x0, x1 = max(0, int((xs[0] - margin) * W)), min(W, int(np.ceil((xs[-1] + 1 / S + margin) * W)))
        y0, y1 = max(0, int((ys[0] - margin) * H)), min(H, int(np.ceil((ys[-1] + 1 / S + margin) * H)))
        sheet = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
        m, page = cv2.resize(sheet, (S, S), interpolation=cv2.INTER_NEAREST), img_bgr[y0:y1, x0:x1]
        x, (H, W) = _net_input(page), page.shape[:2]
        g = self.grid.run(None, {"x": x * m[None, None].astype(np.float32)})[0][0]
        if not np.isfinite(g).all():
            return img_bgr, False
        at = (g + 1) * 0.5 * np.array([[[W - 1]], [[H - 1]]]) + np.array([[[x0]], [[y0]]])     # in pixels of the photo
        lost, cut = left_out(quads, at)
        if cut:
            return img_bgr, False
        gone = {id(q) for q in lost}
        kept = [q for q in quads if id(q) not in gone]
        if kept and cv2.contourArea(cv2.convexHull(np.concatenate(kept).astype(np.float32))) < self.min_text * area:
            return img_bgr, False
        spots = [np.clip(np.mean(q, 0) / img_bgr.shape[1::-1] * S, 0, S - 1).astype(int) for q in lost]
        if any(paper[y, x] for x, y in spots) or (lost and wanted is not None and wanted(lost)):
            return img_bgr, False
        gx = _resize_align_corners(g[0], H, W)
        gy = _resize_align_corners(g[1], H, W)
        mapx, mapy = (gx + 1) * 0.5 * (W - 1), (gy + 1) * 0.5 * (H - 1)
        out = cv2.remap(page, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        return out, True
