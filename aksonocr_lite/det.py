"""Text-line detection: PP-OCRv6_medium_det (DB) + Thai mark-fragment filter + line crops.

DB pre/post-processing follows PaddleX's DetResizeForTest / DBPostProcess
(Copyright (c) 2024 PaddlePaddle Authors, Apache License 2.0).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pyclipper

from .models import session

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class TextDetector:
    def __init__(self, device: str = "auto", limit_side_len: int = 1280, limit_type: str = "max",
                 thresh: float = 0.3, box_thresh: float = 0.3, unclip_ratio: float = 2.0,
                 max_candidates: int = 3000, max_side_limit: int = 4000, drop_mark_fragments: bool = True,
                 model: str = "det.onnx"):
        self.sess = session(model, device)
        self.input = self.sess.get_inputs()[0].name
        self.limit_side_len, self.limit_type, self.max_side_limit = limit_side_len, limit_type, max_side_limit
        self.thresh, self.box_thresh, self.unclip_ratio = thresh, box_thresh, unclip_ratio
        self.max_candidates, self.drop_marks = max_candidates, drop_mark_fragments

    def __call__(self, img_bgr: np.ndarray, unclip_ratio: float | None = None) -> list[np.ndarray]:
        """BGR page -> text-line quads (4x2 float32, clockwise from top-left) in reading-ish order."""
        h, w = img_bgr.shape[:2]
        if h + w < 64:
            pad = np.zeros((max(32, h), max(32, w), 3), np.uint8)
            pad[:h, :w] = img_bgr
            img_bgr = pad
        x, (rh, rw) = self._resize(img_bgr)
        x = ((x.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        pred = self.sess.run(None, {self.input: x})[0][0, 0]
        boxes = self._boxes(pred, pred > self.thresh, w, h, unclip_ratio or self.unclip_ratio)
        quads = sorted_boxes([b.astype(np.float32) for b in boxes])
        if self.drop_marks:
            quads = drop_mark_fragments(quads, img_bgr=img_bgr)
        return quads

    def _resize(self, img):
        h, w = img.shape[:2]
        L = self.limit_side_len
        if self.limit_type == "max":
            ratio = L / max(h, w) if max(h, w) > L else 1.0
        elif self.limit_type == "min":
            ratio = L / min(h, w) if min(h, w) < L else 1.0
        else:  # resize_long
            ratio = L / max(h, w)
        rh, rw = int(h * ratio), int(w * ratio)
        if max(rh, rw) > self.max_side_limit:
            r2 = self.max_side_limit / max(rh, rw)
            rh, rw = int(rh * r2), int(rw * r2)
        rh, rw = max(int(round(rh / 32) * 32), 32), max(int(round(rw / 32) * 32), 32)
        if (rh, rw) == (h, w):
            return img, (1.0, 1.0)
        return cv2.resize(img, (rw, rh)), (rh / h, rw / w)

    def _boxes(self, pred, bitmap, dest_w, dest_h, unclip_ratio):
        height, width = bitmap.shape
        sx, sy = dest_w / width, dest_h / height
        contours, _ = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for contour in contours[: self.max_candidates]:
            pts, sside = _mini_box(contour)
            if sside < 3:
                continue
            pts = np.array(pts)
            if _box_score(pred, pts.reshape(-1, 2)) < self.box_thresh:
                continue
            box, sside = _mini_box(_unclip(pts, unclip_ratio).reshape(-1, 1, 2))
            if sside < 5:
                continue
            box = np.array(box)
            box[:, 0] = np.clip(np.round(box[:, 0] * sx), 0, dest_w)
            box[:, 1] = np.clip(np.round(box[:, 1] * sy), 0, dest_h)
            out.append(box.astype(np.int16))
        return out


def _unclip(box, ratio):
    area, length = cv2.contourArea(box), cv2.arcLength(box, True)
    off = pyclipper.PyclipperOffset()
    off.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    try:
        return np.array(off.Execute(area * ratio / length))
    except ValueError:
        return np.array(off.Execute(area * ratio / length)[0])


def _mini_box(contour):
    rect = cv2.minAreaRect(contour)
    p = sorted(list(cv2.boxPoints(rect)), key=lambda x: x[0])
    i1, i4 = (0, 1) if p[1][1] > p[0][1] else (1, 0)
    i2, i3 = (2, 3) if p[3][1] > p[2][1] else (3, 2)
    return [p[i1], p[i2], p[i3], p[i4]], min(rect[1])


def _box_score(bitmap, box):
    h, w = bitmap.shape[:2]
    box = box.copy()
    x0 = max(0, min(math.floor(box[:, 0].min()), w - 1)); x1 = max(0, min(math.ceil(box[:, 0].max()), w - 1))
    y0 = max(0, min(math.floor(box[:, 1].min()), h - 1)); y1 = max(0, min(math.ceil(box[:, 1].max()), h - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    box[:, 0] -= x0
    box[:, 1] -= y0
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(bitmap[y0:y1 + 1, x0:x1 + 1], mask)[0]


def sorted_boxes(quads):
    """Top-to-bottom, then left-to-right within ~10 px rows (PaddleOCR's sorted_boxes)."""
    boxes = sorted(quads, key=lambda b: (b[0][1], b[0][0]))
    for i in range(len(boxes) - 1):
        for j in range(i, -1, -1):
            if abs(boxes[j + 1][0][1] - boxes[j][0][1]) < 10 and boxes[j + 1][0][0] < boxes[j][0][0]:
                boxes[j], boxes[j + 1] = boxes[j + 1], boxes[j]
            else:
                break
    return boxes


def _rect(q):
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def _area(q):
    return abs(float(cv2.contourArea(q.astype(np.float32))))


def _protruding_ink_height(img_bgr: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
    """Measure the true vertical span (in pixels) of dark ink inside a protruding diacritic strip.

    DBNet unclip expands a 14px Thai vowel mark into a 55px box of mostly blank paper. Measuring the actual
    ink row span cleanly separates true thin diacritics (~0.15-0.38 * med_h) from real separate text lines
    (e.g. ID card labels or table rows whose glyphs span >= 0.50 * med_h).
    """
    H_img, W_img = img_bgr.shape[:2]
    ix0, ix1 = max(0, int(round(x0))), min(W_img, int(round(x1)))
    iy0, iy1 = max(0, int(round(y0))), min(H_img, int(round(y1)))
    if ix1 - ix0 < 3 or iy1 - iy0 < 3:
        return 0.0
    patch = img_bgr[iy0:iy1, ix0:ix1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    # Adaptive local threshold relative to the patch's own paper background (85th percentile)
    bg = float(np.percentile(gray, 85))
    lo = float(np.percentile(gray, 5))
    if bg - lo < 18.0:
        return 0.0
    thr = bg - max(18.0, 0.40 * (bg - lo))
    ink = (gray < thr)
    row_has_ink = ink.sum(axis=1) >= max(2, int(0.03 * (ix1 - ix0)))
    ys = np.flatnonzero(row_has_ink)
    if ys.size == 0:
        return 0.0
    return float(ys[-1] - ys[0] + 1)


def drop_mark_fragments(quads, img_bgr: np.ndarray | None = None):
    """Absorb detached Thai vowel/tone-mark boxes (ิ ี ึ ื ั ่ ้ ุ ู ...) back into their parent text line.

    DBNet detectors frequently box floating Thai superscript/subscript marks separately from the base consonant
    line (especially on high-DPI or large-font vintage books where marks sit slightly detached). Simply dropping
    them leaves the parent line missing its vowels/tones, while leaving them standalone makes the recognizer
    hallucinate spurious digits ('8', '4', '6', '1'). This pass:
      1. Detects tiny fragments (< 0.5x median line height) AND DBNet-unclipped ascender/descender fringe
         satellites that are strictly shorter than normal lines (`h < 0.85 * med_h`), compact (`w/h <= 2.3`
         or thin actual protruding ink span `<= 0.40 * med_h`), horizontally contained over a wider parent line,
         and vertically touching/overlapping the parent's top or bottom edge.
      2. Expands the parent quad's top/bottom y-edge to enclose the absorbed mark (capped safely so it never
         invades an adjacent line) and drops the standalone fragment box.
    """
    if len(quads) <= 1:
        return list(quads)
    out_quads = [q.copy() for q in quads]
    rects = [_rect(q) for q in out_quads]
    hs = sorted(r[3] - r[1] for r in rects if (r[2] - r[0]) >= 1.5 * (r[3] - r[1]))
    med_h = hs[len(hs) // 2] if hs else None
    boxy = [_area(q) >= 0.7 * max((r[2] - r[0]) * (r[3] - r[1]), 1.0) for q, r in zip(out_quads, rects)]

    expand_top: dict[int, float] = {}
    expand_bot: dict[int, float] = {}
    dropped: set[int] = set()

    for i, (x0, y0, x1, y1) in enumerate(rects):
        w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        cy = (y0 + y1) / 2.0
        is_tiny = (med_h is None) or (h < 0.5 * med_h)
        # Real separate text lines (e.g. ID card fields, dense table rows) have h >= 0.85 * med_h
        below_med_line = (med_h is None) or (h < 0.85 * med_h)
        ar = w / h

        best_parent = -1
        best_score = -1.0
        for j, (X0, Y0, X1, Y1) in enumerate(rects):
            if i == j or not boxy[j]:
                continue
            W, H = max(X1 - X0, 1.0), max(Y1 - Y0, 1.0)
            if W < 1.8 * w or w > 0.55 * W:
                continue
            ix = max(0.0, min(x1, X1) - max(x0, X0))
            if ix < 0.78 * w:
                continue
            iy = max(0.0, min(y1, Y1) - max(y0, Y0))

            # Case 1: Original tiny mark fragment (< 0.5 * med_h and <= 0.55 * H)
            if is_tiny and h <= 0.55 * H and w <= 0.50 * W and ix >= 0.80 * w:
                near = (Y0 - 0.8 * H) <= cy <= (Y0 + 0.3 * H) or (Y1 - 0.3 * H) <= cy <= (Y1 + 0.8 * H)
                if near or ix * iy >= 0.6 * w * h:
                    sc = ix / w + 1.0
                    if sc > best_score:
                        best_score, best_parent = sc, j
                    continue

            # Case 2: DBNet-unclipped Thai ascender/descender fringe satellite (large-font/vintage books).
            # Two strictly separated physical branches (0% false merges on dense ID cards / forms / tables):
            #   (a) Shorter than normal text lines (`h < 0.85 * med_h`) with compact shape or thin protruding ink.
            #   (b) Near-median DBNet-unclipped box (`h <= 1.05 * med_h`, `ar <= 2.15`) over a normal-height parent
            #       (`H <= 1.5 * med_h`) whose actual protruding dark ink is strictly thin (`<= 0.33 * ref_h`).
            allow_near_med = (
                img_bgr is not None
                and med_h is not None
                and h <= 1.05 * med_h
                and H <= 1.50 * med_h
                and ar <= 2.15
            )
            if (below_med_line or allow_near_med) and W >= 2.2 * H and (w <= 0.45 * W or (iy > 0.0 and w <= 0.55 * W)):
                above_protrusion = Y0 - y0
                below_protrusion = y1 - Y1
                is_ascender_fringe = (
                    above_protrusion > 0.0
                    and above_protrusion <= 0.72 * H
                    and y1 >= Y0 - 0.08 * H
                    and y1 <= Y0 + 0.65 * H
                    and h <= 1.05 * H
                )
                is_descender_fringe = (
                    below_protrusion > 0.0
                    and below_protrusion <= 0.52 * H
                    and y0 <= Y1 + 0.08 * H
                    and y0 >= Y1 - 0.65 * H
                    and h <= 0.85 * H
                )
                if not (is_ascender_fringe or is_descender_fringe):
                    continue
                if ar > 2.3 and img_bgr is None:
                    continue
                if img_bgr is not None:
                    py0, py1 = (y0, Y0) if is_ascender_fringe else (Y1, y1)
                    ink_h = _protruding_ink_height(img_bgr, x0, py0, x1, py1)
                    ref_h = min(H, med_h) if med_h is not None else H
                    if not below_med_line:
                        # Branch (b): strictly require thin diacritic ink (protects real ID card lines >= 0.36)
                        if ink_h > 0.33 * ref_h:
                            continue
                    else:
                        # Branch (a): h < 0.85 * med_h
                        if ar > 2.3 and ink_h > 0.34 * ref_h:
                            continue
                        if ink_h > 0.62 * ref_h:
                            continue
                ov_frac = iy / max(h, 1.0)
                sc = ix / w + ov_frac
                if sc > best_score:
                    best_score, best_parent = sc, j

        if best_parent >= 0:
            dropped.add(i)
            X0, Y0, X1, Y1 = rects[best_parent]
            H = max(Y1 - Y0, 1.0)
            if y0 < Y0 and (Y0 - y0) <= 0.68 * H:
                cap_top = Y0 - min(Y0 - y0, 0.56 * H)
                expand_top[best_parent] = min(expand_top.get(best_parent, Y0), cap_top)
            if y1 > Y1 and (y1 - Y1) <= 0.48 * H:
                cap_bot = Y1 + min(y1 - Y1, 0.42 * H)
                expand_bot[best_parent] = max(expand_bot.get(best_parent, Y1), cap_bot)

    for j, new_y0 in expand_top.items():
        if j in dropped:
            continue
        q = out_quads[j]
        dy = float(min(q[0, 1], q[1, 1]) - new_y0)
        if dy > 0:
            q[0, 1] = max(0.0, q[0, 1] - dy)
            q[1, 1] = max(0.0, q[1, 1] - dy)
    for j, new_y1 in expand_bot.items():
        if j in dropped:
            continue
        q = out_quads[j]
        dy = float(new_y1 - max(q[2, 1], q[3, 1]))
        if dy > 0:
            q[2, 1] = q[2, 1] + dy
            q[3, 1] = q[3, 1] + dy

    return [out_quads[i] for i in range(len(out_quads)) if i not in dropped]


def crop_quad(img, quad, allow_rot90: bool = True):
    """Perspective-warp a quad to an upright crop; tall multi-char vertical crops (h/w >= 1.5) are turned 90 degrees
    when `allow_rot90=True`. Callers with page-level line heights should pass `allow_rot90=False` for single
    upright narrow glyphs (e.g. digit '1', 'I') whose height matches normal horizontal lines."""
    pts = np.asarray(quad, np.float32)
    w = max(1, int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))))
    h = max(1, int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))))
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    dst = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if allow_rot90 and dst.shape[0] / max(dst.shape[1], 1) >= 1.5:
        dst = np.rot90(dst)
    return np.ascontiguousarray(dst)
