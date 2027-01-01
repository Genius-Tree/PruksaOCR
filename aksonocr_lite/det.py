"""Text-line detection: PP-OCRv6_medium_det (DB) + Thai mark-fragment filter + line crops.

DB pre/post-processing follows PaddleX's DetResizeForTest / DBPostProcess
(Copyright (c) 2024 PaddlePaddle Authors, Apache License 2.0).
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np
import pyclipper

from .models import session

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_WORD, _LETTER = re.compile("[A-Za-zก-ฮะ-ฺเ-๎]{3}"), re.compile("[A-Za-zก-ฮ%]")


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
        self.reader = None      # a Recognizer: asked before a box is taken for a row of marks (`absorb_mark_strips`)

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
            quads = drop_mark_fragments(quads, img_bgr=img_bgr, reader=self.reader)
            quads = absorb_mark_strips(quads, img_bgr, self.reader)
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


def drop_mark_fragments(quads, img_bgr: np.ndarray | None = None, reader=None):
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
    rescued: set[int] = set()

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
            if reader is not None and img_bgr is not None:
                _, _, _, q_w, q_h = _line_axes(out_quads[i])
                if max(ar, q_w / max(q_h, 1.0)) > 2.5 and _is_writing(reader, crop_quad(img_bgr, out_quads[i], allow_rot90=False)):
                    rescued.add(i)
                    continue
            dropped.add(i)
            X0, Y0, X1, Y1 = rects[best_parent]
            H = max(Y1 - Y0, 1.0)
            if y0 < Y0 and (Y0 - y0) <= 0.68 * H:
                cap_top = Y0 - min(Y0 - y0, 0.56 * H)
                expand_top[best_parent] = min(expand_top.get(best_parent, Y0), cap_top)
            if y1 > Y1 and (y1 - Y1) <= 0.48 * H:
                cap_bot = Y1 + min(y1 - Y1, 0.42 * H)
                expand_bot[best_parent] = max(expand_bot.get(best_parent, Y1), cap_bot)

    # Clamp expansion only against `_is_writing`-rescued wide headers/lines so a parent box
    # never swallows a rescued sibling while still reaching floating Thai diacritics near neighbors.
    kept_rects = [(k, rects[k]) for k in rescued if k not in dropped]
    for j, new_y0 in expand_top.items():
        if j in dropped:
            continue
        x0j, y0j, x1j, _y1j = rects[j]
        wj = max(x1j - x0j, 1.0)
        for k, (x0k, _y0k, x1k, y1k) in kept_rects:
            if k == j or y1k > y0j + 2.0:
                continue
            wk = max(x1k - x0k, 1.0)
            if min(x1j, x1k) - max(x0j, x0k) >= 0.25 * min(wj, wk):
                new_y0 = max(new_y0, y1k)
        q = out_quads[j]
        dy = float(min(q[0, 1], q[1, 1]) - new_y0)
        if dy > 0:
            q[0, 1] = max(0.0, q[0, 1] - dy)
            q[1, 1] = max(0.0, q[1, 1] - dy)
    for j, new_y1 in expand_bot.items():
        if j in dropped:
            continue
        x0j, _y0j, x1j, y1j = rects[j]
        wj = max(x1j - x0j, 1.0)
        for k, (x0k, y0k, x1k, _y1k) in kept_rects:
            if k == j or y0k < y1j - 2.0:
                continue
            wk = max(x1k - x0k, 1.0)
            if min(x1j, x1k) - max(x0j, x0k) >= 0.25 * min(wj, wk):
                new_y1 = min(new_y1, y0k)
        q = out_quads[j]
        dy = float(new_y1 - max(q[2, 1], q[3, 1]))
        if dy > 0:
            q[2, 1] = q[2, 1] + dy
            q[3, 1] = q[3, 1] + dy

    return [out_quads[i] for i in range(len(out_quads)) if i not in dropped]


def _line_axes(q):
    """Origin (top-left corner), unit vectors along and down the line, width and height of a line quad."""
    o = (q[0] + q[3]) / 2
    along = (q[1] - q[0]) + (q[2] - q[3])
    along = along / max(float(np.linalg.norm(along)), 1e-6)
    down = np.array([-along[1], along[0]], np.float32)
    h = float(((q[3] - q[0]) @ down + (q[2] - q[1]) @ down) / 2)
    w = float(((q[1] - q[0]) @ along + (q[2] - q[3]) @ along) / 2)
    return o - down * h / 2, along, down, w, h


def _wide_blur(gray, sigma: float) -> np.ndarray:
    """Gaussian blur whose cost does not grow with `sigma`: a wide one is done on a reduced copy.

    The kernel of a direct blur is some six sigmas wide. With 150 px lines on a 16-megapixel photo that took minutes."""
    f = int(sigma / 4)
    h, w = gray.shape[:2]
    if f < 2:
        return cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32)
    small = cv2.resize(gray, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / f), (w, h), interpolation=cv2.INTER_LINEAR)


def _few_marks_on_letters(left, right, top, bot, own, letters, letter_h, x0, x1, h) -> bool:
    """A short box over one to three letters whose ink all sits right on them: marks, however tall they are stacked.

    A vowel and a tone mark that touch are as tall as a letter, so height says nothing about a box that holds only one or
    two such pairs. A line of its own would leave a gap above the letters below it: here every piece ends within a fifth
    of a letter of the top of the letter it stands over, or of a mark that does."""
    if x1 - x0 > 2.6 * h or not letters.any():
        return False
    idx = np.flatnonzero(own)
    if len(idx) == 0 or (bot[idx] - top[idx]).max() > 1.35 * letter_h:
        return False
    seat = letters | own
    for i in idx:
        under = seat & (left < right[i] + 0.1 * letter_h) & (right > left[i] - 0.1 * letter_h) & (bot > bot[i] + 0.05 * letter_h)
        if not under.any() or top[under].min() - bot[i] > 0.2 * letter_h:
            return False
    return True


def _marks_top(img_bgr, axes, strip, why=None, stacked: bool = True) -> float | None:
    """Top edge, in the line's own frame, of the marks in `strip` if it holds only upper marks of that line.

    `strip` is (x0, y0, x1, y1) in the frame of the line (`axes`, see `_line_axes`; y = 0 is the line's top edge).
    Decided from the ink, not from the box size: DBNet pads a row of tone marks until its box is as tall as a text
    line. In a row of marks, letters that show are cut by the strip's lower edge and go on below it, and whatever is
    complete inside the strip is much shorter than those letters. A real text line has letters of its own.
    """
    def no(reason):
        if why is not None:
            why.append(reason)
        return None

    o, along, down, w, h = axes
    x0, y0, x1, y1 = strip
    ax, bx = max(-0.2 * h, x0 - 1.5 * h), min(w + 0.2 * h, x1 + 1.5 * h)
    ay, by = min(y0, 0.0), h
    k = min(3.0, 60.0 / h) if h < 40 else 1.0  # on a small picture marks and letters only separate once enlarged
    pw, ph = int(round((bx - ax) * k)), int(round((by - ay) * k))
    if pw < 8 or ph < 12:
        return no("small")
    M = np.float32([[along[0] / k, down[0] / k, o[0] + along[0] * ax + down[0] * ay],
                    [along[1] / k, down[1] / k, o[1] + along[1] * ax + down[1] * ay]])
    patch = cv2.warpAffine(img_bgr, M, (pw, ph), flags=(cv2.INTER_CUBIC if k > 1 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    # Even out the light first: across the edge of a shadow one threshold turns the whole dark side into ink.
    light = _wide_blur(gray, 0.8 * h * k)
    lo, paper, hi = np.percentile(gray * (128.0 / np.maximum(light, 1.0)), (2, 50, 98))
    if paper - lo < hi - paper:  # light print on a dark ground
        gray = 255 - gray
    side = int(0.7 * h * k) | 1
    depth = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8)), gray)
    if np.percentile(depth, 98) < 20:
        return no("faint")
    _, ink = cv2.threshold(depth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (ink > 0).mean() > 0.5:
        return no("not print")
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    st = st[1:] / np.array([k, k, k, k, k * k])
    st = st[(st[:, cv2.CC_STAT_HEIGHT] >= 0.05 * h) & (st[:, cv2.CC_STAT_AREA] >= (0.06 * h) ** 2)]
    if not len(st):
        return no("blank")
    left, top = st[:, 0] + ax, st[:, 1] + ay
    right, bot = left + st[:, 2], top + st[:, 3]
    tall = st[:, 3]
    letters = (bot > y1 + 1) & (tall >= 0.22 * h)
    if letters.sum() < 2:
        return no("no letters below")
    letter_h = float(np.median(tall[letters]))
    mid = (left + right) / 2
    own = (bot <= y1 + 1) & (mid >= x0) & (mid <= x1) & (top >= y0 - 1)
    if not own.any():
        # Nothing complete in it: a box around the top of a letter the line's own box already covers.
        return 0.0 if y0 >= -0.05 * h else no("no marks")
    # Two stacked marks that touch (ื่ ึ้) can be as tall as a letter, a whole row of them cannot.
    full = own & (tall >= 0.85 * letter_h)
    few = stacked and _few_marks_on_letters(left, right, top, bot, own, letters, letter_h, x0, x1, h)
    if full.sum() > 0.5 * own.sum() and not few:
        return no(f"own letters {full.sum()}/{own.sum()}")
    # A run of marks is sparse; a line of text fills its width, or packs many small letters into it.
    n_own, aspect = int(own.sum()), (x1 - x0) / max(y1 - y0, 1.0)
    cover = np.zeros(pw, bool)
    for i in np.flatnonzero(own):
        cover[int((left[i] - ax) * k):int((right[i] - ax) * k)] = True
    if few:
        n_own = 1              # stacked and broken marks: what counts is on how many letters they sit
    elif stacked:
        near = np.convolve(cover, np.ones(max(1, int(0.1 * h * k))), "same") > 0      # pieces of one broken mark run together
        n_own = min(n_own, int((np.diff(np.r_[False, near].astype(np.int8)) == 1).sum()))
    cover = cover.sum() / k / max(x1 - x0, 1.0)
    if (not few and cover > 0.7 and aspect > 1.6) or (cover > 0.6 and aspect > 3.5) or (cover > 0.5 and aspect > 6) or (n_own >= 4 and n_own > 2.2 * aspect):
        return no(f"dense {cover:.2f} n {n_own} aspect {aspect:.1f}")
    n_own = int(own.sum())
    # A float32 projection can put the same tilted box a few millionths
    # of a pixel either side of the cutoff on ARM and x86. Keep ties as marks.
    short_strip = y1 - y0 < 1.2 * letter_h - 1e-4
    if (n_own >= 2 and short_strip) or (n_own >= 3 and tall[own].max() < 0.42 * letter_h):
        return no("small print over large print")
    # Marks sit right on a letter or on another mark. The next text line is further away than that.
    seat = letters | own
    seated = 0
    for i in np.flatnonzero(own):
        under = seat & (left < right[i] + 0.35 * letter_h) & (right > left[i] - 0.35 * letter_h)
        under &= top >= bot[i] - 0.25 * letter_h  # below it, not beside it
        seated += bool(under.any() and top[under].min() - bot[i] <= 0.55 * letter_h)
    if seated < 0.65 * own.sum():
        return no(f"not seated {seated}/{own.sum()}")
    return float(top[own].min()) - 0.12 * letter_h


def _is_writing(reader, crop, sure: float = 0.9) -> bool:
    """Does a box taken for a row of marks read as writing after all: a word, or a number of three digits or more?

    On 1,071 pages rows of marks were read as one or two digits, often with full confidence ("44", "๘"), so those say
    nothing. Two characters with a letter in them ("A4", "มี", "5%") or three of any kind were never above 0.88."""
    text, _, conf = reader([crop])[0]
    n = len("".join(text.split()))
    return (conf >= sure and (n >= 3 or (n == 2 and bool(_LETTER.search(text))))) or (conf >= 0.7 and bool(_WORD.search(text)))


def absorb_mark_strips(quads, img_bgr: np.ndarray, reader=None):
    """Give a row of upper marks (วรรณยุกต์ / สระบน) that was boxed as a line of its own back to the line below it.

    `drop_mark_fragments` handles single marks by box size. In old books the marks sit high, so a whole run of them
    ("วันคืนก็ไม่ใคร่มี" -> ั ื ็ ่ ่ ี) gets one long box; the line below then loses its tone marks and the strip is
    read as stray digits. The ink decides (see `_marks_top`), so real small lines are kept. So is small print that
    touches the box of large print (a headline, the total of a receipt), where the ink says little: a mark is no lower
    than 0.15 of its line, and one that low is alone in its box. `reader`, a Recognizer, has the last word.
    """
    if len(quads) < 2:
        return list(quads)
    axes = [_line_axes(q) for q in quads]
    hs = sorted(a[4] for a in axes if a[3] >= 1.5 * a[4])
    med_h = hs[len(hs) // 2] if hs else 0.0
    new_top, dropped = {}, set()
    pts = np.asarray(quads, np.float32)
    lo, hi = pts.min(1), pts.max(1)          # upright boxes: only pairs that touch are worth a closer look
    height = np.array([max(a[4], 0.0) for a in axes])
    for i, q in enumerate(quads):
        if axes[i][4] < 6 or axes[i][4] > 1.1 * med_h:
            continue
        hits = []
        near = (lo[:, 0] <= hi[i, 0]) & (hi[:, 0] >= lo[i, 0]) & (lo[:, 1] - 0.1 * height <= hi[i, 1]) & (hi[:, 1] >= lo[i, 1])
        for j in np.flatnonzero(near):
            o, along, down, w, h = axes[j]
            if i == j or j in dropped or h < 12 or w < 0.85 * axes[i][3]:
                continue
            x, y = (q - o) @ along, (q - o) @ down
            x0, x1, y0, y1 = float(x.min()), float(x.max()), float(y.min()), float(y.max())
            if y0 < -0.95 * h or not 0.0 <= y1 <= 0.7 * h or min(x1, w) - max(x0, 0.0) < 0.85 * (x1 - x0):
                continue
            if axes[i][4] < 0.15 * h or (axes[i][4] < 0.25 * h and axes[i][3] > 2.5 * axes[i][4]):
                continue
            hits.append((abs(y1 - 0.25 * h) / h, j, (x0, y0, x1, y1)))
        for _, j, strip in sorted(hits)[:2]:
            top = _marks_top(img_bgr, axes[j], strip)
            if top is not None:
                # What only the count by runs lets through may be a number written across a form: a lower bar keeps it.
                plain = _marks_top(img_bgr, axes[j], strip, stacked=False) is not None
                if reader is not None:
                    cut = crop_quad(img_bgr, q, allow_rot90=False)
                    if _is_writing(reader, cut, 0.9 if plain else 0.75):
                        break
                    # Vowels and tone marks stand on Thai letters only; a quantity stands on the quantity below it.
                    if not plain and not re.search("[ก-ฮ]", reader([crop_quad(img_bgr, quads[j], allow_rot90=False)])[0][0]):
                        break
                dropped.add(i)
                new_top[j] = min(new_top.get(j, 0.0), max(top, strip[1]))
                break
    if not dropped:
        return list(quads)
    out = []
    for j, q in enumerate(quads):
        if j in dropped:
            continue
        if new_top.get(j, 0.0) < 0:
            q = q.copy()
            q[:2] += axes[j][2] * new_top[j]
            q = np.maximum(q, 0.0)
        out.append(q)
    return out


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
