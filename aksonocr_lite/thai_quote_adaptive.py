"""Read-only evidence for quotation pairs on uneven or low-resolution Thai scans."""
from __future__ import annotations

from statistics import median

import cv2

from .thai_quotes import QuotePair, _boxes, _doubles, _opposite, _raised, detect


def _masks(gray, h):
    """Measure neighborhoods in line heights. Limit the memory used by the second scale."""
    yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1], 1
    second = 2 if h <= 50 and gray.size <= 2_500_000 else .75
    for scale in (1, second):
        view = gray
        if scale != 1:
            size = tuple(max(1, round(n*scale)) for n in reversed(gray.shape))
            view = cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
            yield cv2.threshold(view, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1], scale
        settings = ((1.2, 12), (.65, 26)) if scale == 1 else ((.55, 50),)
        for size, offset in settings:
            window = max(3, min(101, round(h * scale * size / 2) * 2 + 1))
            yield cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY_INV, window, offset), scale


def _same(a, b):
    """One physical mark can shift slightly between binarizations."""
    return all(abs(a[k] + a[k+2] - b[k] - b[k+2]) <= max(a[k+2]-a[k], b[k+2]-b[k])
               for k in (0, 1))


def detect_adaptive(page, image):
    """Keep the previous detections intact. Additional pairs never carry a movable marker."""
    pairs = detect(page, image)
    boxes = [t for t in _boxes(page) if t.thai >= 2]
    if not boxes:
        return pairs
    h = median(t.h for t in boxes)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    used = [box for p in pairs for box in (p.opening, p.closing)]
    marks = []
    body = []
    for mask, scale in _masks(gray, h):
        if scale == 1 and len(body) < 2:
            body.append(mask)
        sx, sy = gray.shape[1]/mask.shape[1], gray.shape[0]/mask.shape[0]
        for rect, opening in _doubles(mask, h*scale):
            # A whole Thai letter broken by thresholding can look like a double hook.
            if rect[3]-rect[1] > .35*h*scale:
                continue
            box = tuple(round(v*s) for v, s in zip(rect, (sx, sy, sx, sy)))
            if any(_same(box, b) for b in used) or any(_same(box, b) for b, _ in marks):
                continue
            marks.append((box, opening))

    openings = []
    for right, opening in sorted(marks):
        if opening:
            openings.append(right)
            continue
        left = next((a for a in reversed(openings) if _opposite(a, right, h)), None)
        if left is None:
            continue
        y1, y2 = (left[1]+left[3])/2, (right[1]+right[3])/2
        hosts = [t for t in boxes if .48*h <= t.h <= 1.85*h
                 and t.x <= left[2]+.52*h and t.r >= right[0]-.48*h
                 and t.y-.08*h <= min(y1, y2) and max(y1, y2) <= t.cy+.05*h
                 and max(right[3]-right[1], left[3]-left[1]) < .47*t.h
                 and any(_raised(m, t, left, right) for m in body)]
        if len(hosts) == 1:
            pairs.append(QuotePair(left, right, hosts[0].idx, None))
            openings = [a for a in openings if not _opposite(a, right, h)]
    return pairs
