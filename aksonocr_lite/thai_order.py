"""Reorder intact Thai OCR boxes, after all recognition and document-level decisions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from statistics import median

from .schema import AuditSpan
from .thai_names import ThaiNameGuard
from .thai_overlap import _plain_blocks

_THAI = re.compile("[ก-ฮ]")
_TITLE = re.compile(r"(?:นาย|นาง|นางสาว|คุณ|ท่าน|ดร\.|สมเด็จ|พระยา|เจ้าพระยา|ชื่อ|นามสกุล|จังหวัด|อำเภอ|ตำบล)$")


@dataclass(frozen=True)
class _Box:
    idx: int
    x: float
    y: float
    r: float
    b: float
    thai: int

    @property
    def h(self):
        return self.b - self.y

    @property
    def cy(self):
        return (self.b + self.y) / 2


def _linked(left, right):
    """Avoid breaking a possible split Thai cluster, title or multipart name."""
    a, b = left.rstrip(), right.lstrip()
    return bool(a and b and (a[-1] in "เแโใไ" or re.match("[ะัาำิ-ฺ็-๎]", b)
                             or _TITLE.search(a)
                             or (len(a) <= 18 and len(b) <= 18 and ThaiNameGuard._name_context(a))))


def _columns(boxes, h):
    # A continuous gutter between two stacks can represent independent columns.
    ordered = sorted((q for q in boxes if q.thai >= 2), key=lambda q: q.x)
    end = -math.inf
    for i, q in enumerate(ordered):
        if 2 <= i <= len(ordered)-2 and q.x-end > 1.25*h:
            return True
        end = max(end, q.r)
    return False


def _aligned(left, right, h):
    return (abs(left.cy-right.cy) <= .42*h and abs(left.b-right.b) <= .45*h
            and left.r-right.x <= .14*min(left.r-left.x, right.r-right.x))


def _permutation(boxes, h):
    """Resolve only local right-before-left inversions on one physical row."""
    if _columns(boxes, h):
        return boxes

    def anchor(q):
        return q.thai >= 2 and .48*h <= q.h <= 1.65*h and q.r-q.x >= .5*h

    result = list(boxes)
    spans = []
    for i, right in enumerate(boxes):
        if not anchor(right):
            continue
        for j in range(i+1, min(i+9, len(boxes))):
            left = boxes[j]
            if not anchor(left) or left.thai+right.thai < 6 or not _aligned(left, right, h):
                continue
            if spans and i <= spans[-1][1]:
                spans[-1] = spans[-1][0], max(j, spans[-1][1])
            else:
                spans.append((i, j))

    for i, j in spans:
        run = boxes[i:j+1]
        # A short fragment can align with each of two different printed rows.
        # Require every pair to share at least half the shorter box's height.
        if (max(q.cy for q in run)-min(q.cy for q in run) > .48*h
                or any(q.h > 1.65*h for q in run)
                or any(min(a.b, b.b)-max(a.y, b.y) < .50*min(a.h, b.h)
                       for k, a in enumerate(run) for b in run[k+1:])):
            continue
        ordered = sorted(run, key=lambda q: q.x)
        # Do not cross a vertical stack of alternatives in a form or braced list.
        if any(b.x-a.r > h and any(abs(q.x-a.x) < .5*h and abs(q.r-a.r) < h
                                      and .6*h < abs(q.cy-a.cy) < 1.9*h for q in boxes)
               for a, b in zip(ordered, ordered[1:])):
            continue
        # Side-by-side fragments may overlap slightly. Nested OCR duplicates
        # cannot establish an order, so leave that entire interval untouched.
        if any(a.r-b.x > .15*min(a.r-a.x, b.r-b.x) for a, b in zip(ordered, ordered[1:])):
            continue
        result[i:j+1] = ordered
    return result


def _render(rows, after, lines):
    """Keep separators inside intact runs. Redistribute only the original cut separators."""
    before = [i for row in rows for i in row]
    first = {row[0] for row in rows}
    gaps = {(a, b): "\n" if b in first else " " for a, b in zip(before, before[1:])}
    kept = set(zip(after, after[1:]))
    cuts = [pair for pair in gaps if pair not in kept]
    if any(re.match("[ะัาำิ-ฺ็-๎]", lines[i].text.lstrip()) or lines[i].text.rstrip()[-1] in "เแโใไ"
           for i, j in zip(before, after, strict=True) if i != j):
        return None
    if any(_linked(lines[a].text, lines[b].text) for a, b in cuts):
        return None
    spare = iter(gaps[pair] for pair in cuts)
    pieces = [lines[after[0]].text]
    for a, b in zip(after, after[1:]):
        pieces.extend((gaps.get((a, b)) or next(spare), lines[b].text))
    return "".join(pieces)


def _stacked(upper, lower, width, h):
    """Require two full-width paragraphs with a clear vertical boundary."""
    def extent(boxes):
        return min(q.x for q in boxes), min(q.cy for q in boxes), max(q.r for q in boxes), max(q.cy for q in boxes)
    a, top, b, bottom = extent(upper)
    x, start, r, end = extent(lower)
    return (min(b, r)-max(a, x) > .55*width and start-bottom > .64*h
            and end-top > 1.6*h and min(len(upper), len(lower)) >= 2)


def reorder(page):
    """Move references, never rewrite Line objects, including hidden and empty lines."""
    owners = Counter(i for b in page.blocks for i in b.line_ids)
    source = page.markdown
    changes, regions = [], {}
    for start, end, block, rows in _plain_blocks(page):
        ids = [i for row in rows for i in row]
        if len(ids) < 2 or any(owners[i] != 1 for i in ids):
            continue
        boxes = [_Box(i, *page.lines[i].bbox, len(_THAI.findall(page.lines[i].text))) for i in ids]
        if any(q.h <= 0 or q.x >= q.r or not all(map(math.isfinite, (q.x, q.y, q.r, q.b))) for q in boxes):
            continue
        heights = [q.h for q in boxes if q.thai >= 2]
        if not heights:
            continue
        h = median(heights)
        regions[id(block)] = (start, end, boxes, h)
        ordered = _permutation(boxes, h)
        if ordered == boxes or _permutation(ordered, h) != ordered:
            continue
        after = [q.idx for q in ordered]
        if ((ids[0] != after[0] and _linked(source[:start].rstrip().split("\n")[-1], page.lines[ids[0]].text))
                or (ids[-1] != after[-1] and _linked(page.lines[ids[-1]].text, source[end:].lstrip().split("\n")[0]))):
            continue
        text = _render(rows, after, page.lines)
        if text is None or text == block.text:
            continue
        if Counter(text) != Counter(block.text) or Counter(ids) != Counter(after):
            raise ValueError("Non-permutation of OCR content")
        # The block is the same byte length as before. Other offsets stay valid.
        active = iter(after)
        block.line_ids[:] = [next(active) if page.lines[i].text.strip() else i for i in block.line_ids]
        block.text = text
        page.markdown = page.markdown[:start]+text+page.markdown[end:]
        changes.append(dict(kind="fragments", start=start, end=end, before=ids, after=after))

    # Swap only adjacent, unambiguously stacked paragraphs. Never move a
    # heading, table or other non-prose block across its neighbors.
    for i in range(1, len(page.blocks)):
        lower, upper = page.blocks[i-1:i+1]
        if id(lower) not in regions or id(upper) not in regions:
            continue
        start, a, lo, lh = regions[id(lower)]
        b, end, hi, uh = regions[id(upper)]
        gap = page.markdown[a:b]
        if (gap not in ("\n", "\n\n") or not _stacked(hi, lo, page.width, max(lh, uh))
                or _linked(lower.text.split("\n")[-1], upper.text.split("\n")[0])
                or _linked(source[:start].rstrip().split("\n")[-1], lower.text.split("\n")[0])
                or _linked(upper.text.split("\n")[-1], source[end:].lstrip().split("\n")[0])
                or _columns(hi, uh) or _columns(lo, lh)):
            continue
        page.markdown = page.markdown[:start]+upper.text+gap+lower.text+page.markdown[end:]
        page.blocks[i-1:i+1] = [upper, lower]
        del regions[id(upper)], regions[id(lower)]
        changes.append(dict(kind="paragraphs", start=start, end=end, indices=[i-1, i]))

    if changes and Counter(source) != Counter(page.markdown):
        raise ValueError("Reading order changed the character inventory")
    if hasattr(page, "audit_issues"):
        for change in changes:
            if change["kind"] == "fragments":
                idx = [a for a, b in zip(change["before"], change["after"]) if a != b]
            else:
                idx = [j for n in change["indices"] for j in page.blocks[n].line_ids]
            boxes = [page.lines[j].bbox for j in idx]
            bbox = [func(q[k] for q in boxes) for k, func in enumerate((min, min, max, max))]
            page.audit_issues.append(AuditSpan("thai_order", "low", bbox,
                                               message=f"Reordered {len(idx)} boxes by position"))
            if page.audit_summary:
                page.audit_summary["total_issues"] = len(page.audit_issues)
                counts = page.audit_summary.setdefault("issues_by_kind", {})
                counts["thai_order"] = counts.get("thai_order", 0)+1
    return changes
