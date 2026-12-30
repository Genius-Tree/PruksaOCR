"""Reading order inside drawn frames: the boxes of a flow chart, a form or a poster are read one at a time.

Lines that share a visual row are normally joined left to right. That is right for a receipt row, and wrong when the
page draws a box around each group: the row then runs through two boxes and mixes their text. `find_frames` finds the
drawn rectangles and `order_in_frames` reads each one to the end before moving on to its neighbour. A block without
frames keeps the plain row order, and so does a table ruled only from top to bottom, whose columns look like boxes."""
from __future__ import annotations

import cv2
import numpy as np

MAX_SIDE = 1600          # frames are found on a page shrunk to this size
MIN_FILL = 0.88          # contour area over its bounding box: 1.0 is a perfect rectangle, rounded corners stay above
SAME_FRAME = 0.80        # two rectangles overlapping this much (IoU) are the two sides of one drawn line
INSIDE = 0.75            # share of a line's box that must lie in a frame


def find_frames(img_bgr: np.ndarray, line_h: float) -> list[list[float]]:
    """Drawn rectangles that can hold at least one text line of height `line_h`, as [x0, y0, x1, y1], largest first."""
    h, w = img_bgr.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if s < 1.0:
        g = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, tree = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return []
    min_h, min_w = 1.1 * line_h * s, 2.5 * line_h * s
    found = []
    for c, node in zip(contours, tree[0]):
        if node[3] < 0:      # only holes: the paper enclosed by a drawn line
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bh >= min_h and bw >= min_w and cv2.contourArea(c) >= MIN_FILL * bw * bh:
            found.append([x / s, y / s, (x + bw) / s, (y + bh) / s])
    found.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    frames: list[list[float]] = []
    for b in found:
        if not any(_iou(b, f) >= SAME_FRAME for f in frames):
            frames.append(b)
    return frames


def _iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)


def _shares(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, 4) and (m, 4) boxes -> (n, m): the share of each box of `a` lying inside each box of `b`."""
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    area = np.maximum(1e-6, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    return np.maximum(iw, 0) * np.maximum(ih, 0) / area[:, None]


def order_in_frames(idxs: list[int], boxes, frames: list[list[float]], plain, line_h: float,
                    figure=lambda i: False) -> list[int] | None:
    """Order line indices `idxs` (box of line i = `boxes(i)`) frame by frame, or None when the frames say nothing.

    `plain(idxs)` orders lines that are not separated by any frame. `figure(i)` tells a line that is only a number:
    columns that are level with each other are the columns of a table, not separate boxes, when one of them holds
    figures, or when they share the drawn line between them, each is as high as the lines of both, no grid is drawn and
    the lines are not running text."""
    if not frames or not len(idxs):
        return None
    idxs = list(idxs)
    fr, box = np.asarray(frames, float), np.asarray([boxes(i) for i in idxs], float)
    held = _shares(box, fr) >= INSIDE
    count = held.sum(0)
    # one frame around everything, or only single-line cells, leaves the rows as they are
    if not ((count >= 2) & (count < len(idxs))).any():
        return None
    row, filled = {i: k for k, i in enumerate(idxs)}, fr[count >= 1]
    nested = _shares(fr, fr) >= 0.9          # nested[f, g]: frame f lies in frame g
    np.fill_diagonal(nested, False)

    def level(sub: list[int], inner: np.ndarray) -> list[int]:
        rows = [row[i] for i in sub]
        inner = inner[held[np.ix_(rows, inner)].any(0)]
        top = inner[~nested[np.ix_(inner, inner)].any(1)]
        items, taken = [], set()
        for f in top:
            own = [i for i in sub if i not in taken and held[row[i], f]]
            if own:
                taken.update(own)
                items.append((frames[f], own, inner[nested[inner, f]]))
        items += [(boxes(i), [i], None) for i in sub if i not in taken]
        return cut(items)

    def one_table(left, right) -> bool:
        """Two neighbouring column groups whose lines stand on the same rows, as the columns of a table do."""
        a, b = [i for it in left for i in it[1]], [i for it in right for i in it[1]]
        few, many = (a, b) if len(a) <= len(b) else (b, a)
        ya, yb = box[[row[i] for i in few]], box[[row[i] for i in many]]
        overlap = np.minimum(ya[:, None, 3], yb[None, :, 3]) - np.maximum(ya[:, None, 1], yb[None, :, 1])
        least = np.minimum((ya[:, 3] - ya[:, 1])[:, None], (yb[:, 3] - yb[:, 1])[None])
        if len(few) < 2 or (overlap >= 0.5 * least).any(1).mean() < 0.75:
            return False
        if max(np.mean([figure(i) for i in a]), np.mean([figure(i) for i in b])) >= 0.5:
            return True
        gap = min(it[0][0] for it in right) - max(it[0][2] for it in left)
        span = max(ya[:, 3].max(), yb[:, 3].max()) - min(ya[:, 1].min(), yb[:, 1].min())
        if gap > 0.4 * line_h or not all(it[2] is not None and it[0][3] - it[0][1] >= 0.8 * span for it in left + right):
            return False
        if running_text(left + right):
            return False
        # In a full grid, two or three lines that are level in neighbouring cells are most likely text that wraps, and
        # each cell is read to its end. A low frame over or under four or more is the heading or the total of a table.
        near = [f[3] - f[1] for it in left + right for f in stacked(it[0])]
        return not near or (len(few) >= 4 and max(near) < 0.5 * span)

    def running_text(items) -> bool:
        """A paragraph in each frame: closely set lines, all but the last of them reaching far to the right, and somewhere
        a last line of less than half the width. The rows of a column of dates or invoice numbers are about as wide."""
        short, most = False, 0
        for f, ids, _ in items:
            own = sorted((boxes(i) for i in ids), key=lambda b: b[1])
            reach = [(b[2] - f[0]) / (f[2] - f[0]) for b in own]
            if len(own) < 2 or min(reach[:-1]) < 0.75 or any(b[1] - a[1] > 1.7 * (a[3] - a[1]) for a, b in zip(own, own[1:])):
                return False
            short, most = short or reach[-1] < 0.5, max(most, len(own))
        return short and most >= 3

    def stacked(f) -> np.ndarray:
        """The frames with text in them that lie right above or below frame `f`."""
        across = np.minimum(filled[:, 2], f[2]) - np.maximum(filled[:, 0], f[0]) >= 0.7 * np.minimum(filled[:, 2] - filled[:, 0], f[2] - f[0])
        apart = np.maximum(f[1] - filled[:, 3], filled[:, 1] - f[3])
        return filled[across & (apart >= -0.3 * line_h) & (apart <= 0.6 * line_h)]

    def cut(items) -> list[int]:
        if all(it[2] is None for it in items):
            return plain([i for it in items for i in it[1]])
        if len(items) == 1:
            return level(items[0][1], items[0][2])
        for lo, hi in ((1, 3), (0, 2)):              # horizontal bands first, then columns
            groups, end = [], None
            for it in sorted(items, key=lambda it: it[0][lo]):
                if end is None or it[0][lo] >= end - 0.3 * line_h:
                    groups.append([it])
                    end = it[0][hi]
                else:
                    groups[-1].append(it)
                    end = max(end, it[0][hi])
            if lo == 0 and any(one_table(p, q) for p, q in zip(groups, groups[1:])):
                return plain([i for it in items for i in it[1]])
            if len(groups) > 1:
                return [i for g in groups for i in cut(g)]
        out: list[int] = []                          # interlocking shapes: top to bottom, then left to right
        for it in sorted(items, key=lambda it: (it[0][1], it[0][0])):
            out += it[1] if it[2] is None else level(it[1], it[2])
        return out

    return level(idxs, np.flatnonzero(count))
