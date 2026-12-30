"""Opt-in physical row grouping over immutable, already recognized Thai boxes."""
from __future__ import annotations

from collections import Counter
import math
import re
from statistics import median

from .schema import AuditSpan
from .thai_order import _Box, _THAI, _columns, _linked
from .thai_overlap import _plain_blocks

_SMALL = re.compile(r"[0-9๐-๙?.%, ]{1,7}")
_DETACHED = re.compile(r"^[ะัาำิ-ฺ็-๎]|[เแโใไ]$")


def _coincident(a, b, h):
    """Complete-link condition. A single short box may not bridge two baselines."""
    overlap = min(a.b, b.b)-max(a.y, b.y)
    dx = min(a.r, b.r)-max(a.x, b.x)
    return (overlap >= .57*min(a.h, b.h) and abs(a.cy-b.cy) <= .42*h
            and abs(a.b-b.b) <= .47*h and dx <= .12*min(a.r-a.x, b.r-b.x))


def _above(q, anchors, h):
    """Only detach a small upper box if it sits over a recognized larger box."""
    return (q.h <= .80*h and q.r-q.x <= 2.9*h and
            any(min(t.r, q.r)-max(t.x, q.x) >= .60*(q.r-q.x)
                and .10*h < t.cy-q.cy < .70*h and q.b <= t.b-.15*h for t in anchors))


def _clusters(boxes, lines, h):
    """Find runs with compatible Thai baselines before deciding on line breaks."""
    group = []
    skipped = []
    for q in boxes:
        if group and _SMALL.fullmatch(lines[q.idx].text.strip()) and len(skipped) < 5:
            skipped.append(q)
            continue
        anchor = q.thai >= 2 and .37*h <= q.h <= 1.9*h and q.r-q.x >= .42*h
        if group and (not anchor or not all(_coincident(q, p, h) for p in group)):
            yield group
            group = []
        if anchor:
            group.append(q)
        skipped.clear()
    if group:
        yield group


def _partition(ids, starts, lines):
    boxes = [_Box(i, *lines[i].bbox, len(_THAI.findall(lines[i].text))) for i in ids]
    heights = [q.h for q in boxes if q.thai >= 2]
    if not heights or any(q.h <= 0 or q.x >= q.r or not all(map(math.isfinite, (q.x, q.y, q.r, q.b)))
                          for q in boxes):
        return ids, starts
    h = median(heights)
    if _columns(boxes, h):
        return ids, starts
    positions = {i: n for n, i in enumerate(ids)}
    order = list(ids)
    breaks = set(starts)
    for group in _clusters(boxes, lines, h):
        if len(group) < 2 or sum(q.thai for q in group) < 6:
            continue
        row = sorted(group, key=lambda q: q.x)
        # A gutter or stacked alternatives are not evidence of a single prose line.
        if any(b.x-a.r > 4*h or
               (b.x-a.r > h and a.r-a.x < 2.5*h and any(abs(q.x-a.x) < .5*h and abs(q.r-a.r) < .5*h and
                                    .6*h < abs(q.cy-a.cy) < 1.9*h for q in boxes))
               for a, b in zip(row, row[1:])):
            continue
        left, stop = positions[group[0].idx], positions[group[-1].idx]+1
        body = [q.idx for q in row]
        raised = [i for i in ids[left:stop] if i not in body]
        # The underlying body may be the last fragment of the full line.
        if any(not _above(boxes[positions[i]], group, h) for i in raised):
            continue
        proposed = raised+body
        if any(i != j and _DETACHED.search(lines[i].text.strip())
               for i, j in zip(ids[left:stop], proposed)):
            continue
        # Keep every upper box as a separate row instead of letting it divide the words below.
        order[left:stop] = proposed
        breaks.difference_update(ids[left:stop])
        if ids[left] in starts or raised:
            breaks.add(order[left])
        if raised:
            breaks.add(body[0])
            breaks.update(i for i in raised[1:] if i in starts)

    by_id = {q.idx: q for q in boxes}
    for a, b in zip(order, order[1:]):
        x, y = by_id[a], by_id[b]
        if b in breaks or not x.thai or not y.thai:
            continue
        if (y.cy-x.cy > .58*h and y.b-x.b > .48*h
                and min(x.b, y.b)-max(x.y, y.y) < .55*min(x.h, y.h)):
            breaks.add(b)
    return order, breaks


def _boundaries(ids, starts):
    return {(a, b, b in starts) for a, b in zip(ids, ids[1:])}


def _protected(lines, ids, starts, order, breaks, prefix, suffix):
    # Preserve exact adjacency and whitespace for possible cross-box names and marks.
    changed = _boundaries(ids, starts) ^ _boundaries(order, breaks)
    for a, b, _ in changed:
        if _linked(lines[a].text, lines[b].text):
            return True
    for a, b in zip(ids, order, strict=True):
        if a != b and _DETACHED.search(lines[a].text.strip()):
            return True
    if ids[0] != order[0] and _linked(prefix, lines[ids[0]].text):
        return True
    return ids[-1] != order[-1] and _linked(lines[ids[-1]].text, suffix)


def segment(page):
    """Change only box order and the space/newline type at existing inter-box gaps."""
    lines = page.lines
    owners = Counter(i for block in page.blocks for i in block.line_ids)
    edits = []
    source = page.markdown
    for start, end, block, rows in _plain_blocks(page):
        ids = [i for row in rows for i in row]
        if len(ids) < 2 or any(owners[i] != 1 for i in ids):
            continue
        starts = {row[0] for row in rows}
        order, breaks = _partition(ids, starts, lines)
        if (order, breaks) == (ids, starts):
            continue
        if _protected(lines, ids, starts, order, breaks, source[:start].rstrip().split("\n")[-1],
                      source[end:].lstrip().split("\n")[0]):
            continue
        if _partition(order, breaks, lines) != (order, breaks):
            continue
        new_rows = []
        for i in order:
            if i in breaks:
                new_rows.append([])
            new_rows[-1].append(i)
        rendered = "\n".join(" ".join(lines[i].text for i in row) for row in new_rows)
        if (Counter(order) != Counter(ids) or
                Counter(rendered.replace("\n", " ")) != Counter(block.text.replace("\n", " "))):
            raise ValueError("Segmentation changed the source inventory")
        active = iter(order)
        block.line_ids[:] = [next(active) if lines[i].text.strip() else i for i in block.line_ids]
        block.text = rendered
        page.markdown = page.markdown[:start]+rendered+page.markdown[end:]
        edits.append(dict(start=start, end=end, before=rows, after=new_rows))
        if hasattr(page, "audit_issues"):
            page.audit_issues.append(AuditSpan("thai_segmentation", "low", list(block.bbox),
                                               message=f"Regrouped {len(ids)} existing boxes",
                                               block_id=block.id))
            if page.audit_summary:
                page.audit_summary["total_issues"] = len(page.audit_issues)
                counts = page.audit_summary.setdefault("issues_by_kind", {})
                counts["thai_segmentation"] = counts.get("thai_segmentation", 0)+1
    return edits
