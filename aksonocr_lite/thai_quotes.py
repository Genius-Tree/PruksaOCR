"""Match printed Thai double quotation marks using ink on the OCR coordinate grid."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from statistics import median

import cv2
import numpy as np

from .schema import AuditSpan
from .thai_names import ThaiNameGuard
from .thai_order import _Box, _THAI, _columns, _linked
from .thai_overlap import _plain_blocks
from .thai_segmentation import _protected

Box = tuple[int, int, int, int]
_MARKER = re.compile(r"""[0-9๐-๙]{1,3}|[’”'"]{1,2}""")
# OCR can lose the tone in พระที่นั่ง or attach the upper marks to the wrong
# consonant. Treat the cue as a veto without normalizing the source text.
_ROYAL_SEAT = re.compile(r"พระท[ัิี็่-๋]*น[ัิี็่-๋]*ง|พระท[ิี่-๋]*ทรง")
_NAMING = re.compile(r"(?:เรียก(?:กัน)?ว่า|มีชื่อว่า|ได้ชื่อว่า|นามว่า|ขนานนามว่า)\s*$")


@dataclass(frozen=True)
class QuotePair:
    opening: Box
    closing: Box
    host: int
    marker: int | None


@dataclass(frozen=True)
class _Stroke:
    x: int
    y: int
    w: int
    h: int
    bias: float


def _strokes(mask, height):
    # Weight near the bottom suggests an opening hook. Closing hooks are top-heavy.
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    widths, heights, areas = stats[:, 2:].T
    select = ((heights >= max(4, .11*height)) & (heights <= .52*height)
              & (widths >= .22*heights) & (widths <= .86*heights)
              & (areas >= .32*widths*heights) & (areas <= .88*widths*heights))
    for i in np.flatnonzero(select):
        if not i:
            continue
        x, y, w, h, _ = stats[i].tolist()
        yield _Stroke(x, y, w, h, float((centers[i, 1]-y+.5)/h-.5))


def _doubles(mask, height):
    """Find two similar hooks side by side with clear paper directly below."""
    strokes = sorted(_strokes(mask, height), key=lambda a: a.x)
    for i, a in enumerate(strokes):
        for j in range(i+1, len(strokes)):
            b = strokes[j]
            gap = b.x-a.x-a.w
            if gap > 1.1*a.h:
                break
            h = max(a.h, b.h)
            if (gap < 0 or min(a.h, b.h) < .55*h or min(a.w, b.w) < .48*max(a.w, b.w)
                    or abs(a.y-b.y) > .30*h or abs(a.bias-b.bias) > .105
                    or abs(a.bias+b.bias) < .065 or a.bias*b.bias < -.001
                    or not .80*h <= b.x+b.w-a.x <= 2.05*h):
                continue
            x, y, r, bottom = a.x, min(a.y, b.y), b.x+b.w, max(a.y+a.h, b.y+b.h)
            below = mask[bottom:bottom+max(3, round(.85*h)), x:r]
            if below.size and np.count_nonzero(below) <= .12*below.size:
                yield (x, y, r, bottom), a.bias+b.bias > 0


def _opposite(left, right, h):
    a, b, c, d = left
    x, y, r, bottom = right
    return (.8*h < x-c < 18*h
            and abs(b+d-y-bottom) <= .32*h+.024*(x-c)
            and .55 <= (r-x)/(c-a) <= 1.85 and .55 <= (bottom-y)/(d-b) <= 1.85)


def _inside(q, rect):
    x, y, r, bottom = rect
    return (min(q.r, r)-max(q.x, x) >= .78*(r-x)
            and min(q.b, bottom)-max(q.y, y) >= .78*(bottom-y))


def _raised(mask, t, left, right):
    """The body ink between both hooks must clearly extend below their tips."""
    top = min(left[1], right[1])
    bottom = max(left[3], right[3])
    if t.b-bottom < .27*t.h:
        return False
    strip = mask[top:int(t.b), left[2]:right[0]]
    mass = np.count_nonzero(strip, axis=1)
    # Reject a pair of body letters on the previous line above a blank gutter.
    center = round((sum(left[1::2])+sum(right[1::2]))/4)-top
    scale = (left[3]-left[1]+right[3]-right[1])/2
    body = mass[center+round(.65*scale):center+round(1.35*scale)]
    return (body.size > 0 and body.mean() >= .14*strip.shape[1]
            and mass.sum() > .05*t.h*strip.shape[1]
            and np.count_nonzero(mass[bottom-top+round(.08*t.h):] >= .12*strip.shape[1]) >= .10*t.h
            and np.average(np.arange(len(mass)), weights=mass) > (bottom-top)/2+.12*t.h)


def _boxes(page):
    return [_Box(i, *l.bbox, len(_THAI.findall(l.text))) for i, l in enumerate(page.lines)
            if l.text.strip() and len(l.bbox) == 4 and all(map(math.isfinite, l.bbox))
            and l.bbox[0] < l.bbox[2] and l.bbox[1] < l.bbox[3]]


def detect(page, image):
    """Return compact coordinates. The image must match the post-rotation page."""
    if image.shape[:2] != (page.height, page.width):
        raise ValueError("Quotation detection requires the aligned page image")
    boxes = _boxes(page)
    heights = [t.h for t in boxes if t.thai >= 2]
    if not heights:
        return []
    h = median(heights)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    marks = sorted(_doubles(mask, h))
    pairs, openings = [], []
    for close, is_open in marks:
        if is_open:
            openings.append(close)
            continue
        x, y, r, bottom = close
        left = next((a for a in reversed(openings) if _opposite(a, close, h)), None)
        if left is None:
            continue
        # The quoted text must be physically supported by a single Thai box.
        hosts = [t for t in boxes if t.thai >= 2 and .48*h <= t.h <= 1.85*h
                 and t.x <= left[2]+.52*h and t.r >= x-.48*h
                 and t.y <= (y+bottom)/2 < t.cy and t.y <= (left[1]+left[3])/2 < t.cy
                 and max(bottom-y, left[3]-left[1]) < .47*t.h and _raised(mask, t, left, close)]
        if len(hosts) != 1:
            continue
        t = hosts[0]
        markers = [q.idx for q in boxes if q.h <= .85*h and q.r-q.x <= 1.25*h and _inside(q, close)
                   and _MARKER.fullmatch(page.lines[q.idx].text.strip())]
        pairs.append(QuotePair(left, close, t.idx, markers[0] if len(markers) == 1 else None))
        openings = [a for a in openings if not _opposite(a, close, h)]
    return pairs


def _move(rows, marker, host):
    """Carry a space with an inline marker or a newline with a singleton."""
    result = [row.copy() for row in rows]
    src = next(row for row in result if marker in row)
    dst = next(row for row in result if host in row)
    src.remove(marker)
    at = dst.index(host)+1
    if src:
        dst.insert(at, marker)
    else:
        result.remove(src)
        # Reuse the orphan newline after the marker when there is following text.
        if at < len(dst):
            result.insert(result.index(dst)+1, dst[at:])
            dst[at:] = [marker]
        else:
            result.insert(result.index(dst)+1, [marker])
    return result


def _admissible(pair, ids, boxes, lines, h):
    i, j = pair.marker, pair.host
    a, b = ids.index(i), ids.index(j)
    if not 0 < b-a <= 8:
        return False
    m, t = boxes[i], boxes[j]
    x, _, r, _ = pair.closing
    if (t.thai < 2 or not _MARKER.fullmatch(lines[i].text.strip())
            or not _inside(m, pair.closing) or not -.3*h <= x-t.r <= .45*h
            or r <= t.r or m.r-m.x > 2.1*(r-x) or m.h > 2.4*(pair.closing[3]-pair.closing[1])):
        return False
    if any(abs(boxes[k].cy-t.cy) > .80*h for k in ids[a:b]):
        return False
    # Only enter an interior word gap when the paired ink fits in the gap.
    if b+1 < len(ids):
        following = boxes[ids[b+1]]
        if following.cy-t.cy < .60*h and following.x < r-.08*h:
            return False
    if any(ThaiNameGuard._name_context(lines[k].text) for k in ids[max(0, a-1):b+1]):
        return False
    if _ROYAL_SEAT.search(lines[j].text):
        return False
    # A detached opening mark and other OCR fragments can separate the cue
    # from the quoted name, especially in headings and historical writing.
    if any(_NAMING.search(lines[k].text) for k in ids[max(0, b-5):b]):
        return False
    return True


def _place(page, pairs):
    lines, source = page.lines, page.markdown
    owners = Counter(i for b in page.blocks for i in b.line_ids)
    boxes = {q.idx: q for q in _boxes(page)}
    markers = Counter(p.marker for p in pairs)
    hosts = Counter(p.host for p in pairs if p.marker is not None)
    edits = []
    for start, end, block, rows in _plain_blocks(page):
        ids = sum(rows, [])
        candidates = [p for p in pairs if p.marker in ids and p.host in ids and markers[p.marker] == 1
                      and hosts[p.host] == 1 and p.host in boxes and boxes[p.host].thai >= 2]
        if not candidates or any(owners[i] != 1 or i not in boxes for i in ids):
            continue
        h = median(boxes[i].h for i in ids if boxes[i].thai >= 2)
        if _columns([boxes[i] for i in ids], h):
            continue
        prefix, suffix = source[:start].rstrip().split("\n")[-1], source[end:].lstrip().split("\n")[0]
        after, moves = rows, []
        for pair in candidates:
            if not _admissible(pair, ids, boxes, lines, h):
                continue
            trial = _move(after, pair.marker, pair.host)
            order = sum(trial, [])
            if (_protected(lines, ids, {r[0] for r in rows}, order, {r[0] for r in trial}, prefix, suffix)
                    or (order[0] != ids[0] and (ThaiNameGuard._name_context(prefix)
                                                or _linked(prefix, lines[order[0]].text)))
                    or (order[-1] != ids[-1] and _linked(lines[order[-1]].text, suffix))):
                continue
            after = trial
            moves.append((pair.marker, pair.host))
        if not moves:
            continue
        order = sum(after, [])
        moved = {i for i, _ in moves}
        rendered = "\n".join(" ".join(lines[i].text for i in row) for row in after)
        if (Counter(ids) != Counter(order) or Counter(block.text) != Counter(rendered)
                or [i for i in ids if i not in moved] != [i for i in order if i not in moved]):
            raise ValueError("Quote placement changed text or body order")
        active = iter(order)
        block.line_ids[:] = [next(active) if lines[i].text.strip() else i for i in block.line_ids]
        block.text = rendered
        page.markdown = page.markdown[:start]+rendered+page.markdown[end:]
        edits.append(dict(start=start, end=end, before=rows, after=after, moves=moves))
    return edits


def apply_pairs(page, pairs, *, reorder=False):
    """Report matched ink by default. Only a separate opt-in can move a closing box."""
    edits = _place(page, pairs) if reorder else []
    if pairs and hasattr(page, "audit_issues"):
        moved = {i for e in edits for i, _ in e["moves"]}
        existing = {(a.line_id, tuple(a.bbox)) for a in page.audit_issues if a.kind == "thai_quote_pair"}
        for p in pairs:
            a, b = p.opening, p.closing
            bbox = [a[0], min(a[1], b[1]), b[2], max(a[3], b[3])]
            if (p.host, tuple(bbox)) in existing:
                continue
            action = "moved" if p.marker in moved else "observed"
            page.audit_issues.append(AuditSpan("thai_quote_pair", "low", bbox, line_id=p.host,
                                               message=f"Opening {a}, closing {b}, marker {p.marker} {action}"))
        if page.audit_summary:
            page.audit_summary["total_issues"] = len(page.audit_issues)
            counts = page.audit_summary.setdefault("issues_by_kind", {})
            counts["thai_quote_pair"] = sum(a.kind == "thai_quote_pair" for a in page.audit_issues)
    return edits
