"""Move an existing raised marker behind its Thai host, without changing any text."""
from __future__ import annotations

from collections import Counter
from itertools import pairwise
import math
import re
from statistics import median

from .schema import AuditSpan
from .thai_names import ThaiNameGuard
from .thai_order import _Box, _THAI, _columns, _linked
from .thai_overlap import _plain_blocks
from .thai_segmentation import _coincident, _protected

# OCR often returns two digits for a pair of quotation marks. A match alone
# never identifies a quote, nor does it license replacing the recognized token.
_MARKER = re.compile(r"""[0-9๐-๙]{1,3}|[⁰¹²³⁴⁵⁶⁷⁸⁹*†‡'”’"]{1,2}""")


def _host(q, t, h):
    # A detached upper vowel normally fits INSIDE the underlying word. Require
    # visible extension beyond the right edge, plus evidence of a raised glyph.
    return (t.thai >= 2 and .6*h <= t.h <= 1.65*h and t.r-t.x >= 1.4*h
            and -.35*h <= q.x-t.r <= .5*h and q.r-t.r >= .10*h
            and .12*h <= t.cy-q.cy <= .70*h and q.b <= t.b-.18*h
            and q.b >= t.y+.1*q.h)


def _target(q, boxes, h):
    if not (.15*h <= q.h <= .76*h and q.r-q.x <= 1.2*h):
        return None
    hosts = [t for t in boxes if _host(q, t, h)]
    if len(hosts) != 1:
        return None
    host = hosts[0]
    # Never detach an upper fragment from the next word or a competing row.
    if any(t not in (q, host) and min(t.r, q.r) > max(t.x, q.x)
           and min(t.b, q.b) > max(t.y, q.y) for t in boxes):
        return None
    return host


def _plan(rows, lines, boxes, h):
    order = [i for row in rows for i in row]
    by_id = {q.idx: q for q in boxes}
    positions = {i: n for n, i in enumerate(order)}
    row_of = {i: n for n, row in enumerate(rows) for i in row}
    out = [row.copy() for row in rows]
    moves = []
    for pos, i in enumerate(order):
        if not _MARKER.fullmatch(lines[i].text.strip()):
            continue
        host = _target(by_id[i], boxes, h)
        if host is None:
            continue
        end = positions[host.idx]
        if not pos < end <= pos+6:
            continue
        # Only cross one coherent, left-to-right Thai run. No hopping over
        # other markers, a column break, a name cue or an unrelated baseline.
        run = [by_id[k] for k in order[pos+1:end+1]]
        if (any(t.thai < 2 or ThaiNameGuard._name_context(lines[t.idx].text) for t in run)
                or any(a.x >= b.x or b.x-a.r > 3*h for a, b in pairwise(run))
                or not all(_coincident(a, b, h) for n, a in enumerate(run) for b in run[n+1:])):
            continue
        src, dst = row_of[i], row_of[host.idx]
        if src != dst and (dst != src+1 or rows[src][-1] != i):
            continue
        if (rows[dst][-1] != host.idx or (end+1 < len(order) and by_id[order[end+1]].thai)
                or (pos and ThaiNameGuard._name_context(lines[order[pos-1]].text))):
            continue  # never insert a marker between adjacent Thai boxes
        if src != dst and len(rows[src]) == 1:
            # Preserve an isolated row and its newline, even for a likely quote.
            out[src], out[dst] = out[dst], out[src]
        else:
            out[src].remove(i)
            out[dst].append(i)
        moves.append((i, host.idx))
    return out, moves


def place_small_boxes(page):
    """Reorder IDs within uniquely mapped prose blocks. No OCR or cleanup."""
    lines, source = page.lines, page.markdown
    owners = Counter(i for b in page.blocks for i in b.line_ids)
    edits = []
    for start, end, block, rows in _plain_blocks(page):
        ids = [i for row in rows for i in row]
        if len(ids) < 2 or any(owners[i] != 1 for i in ids):
            continue
        boxes = [_Box(i, *lines[i].bbox, len(_THAI.findall(lines[i].text))) for i in ids]
        heights = [q.h for q in boxes if q.thai >= 2]
        if not heights or any(q.h <= 0 or q.x >= q.r or not all(map(math.isfinite, (q.x, q.y, q.r, q.b)))
                              for q in boxes):
            continue
        h = median(heights)
        if _columns(boxes, h):
            continue
        after, moves = _plan(rows, lines, boxes, h)
        if not moves:
            continue
        order = [i for row in after for i in row]
        prefix, suffix = source[:start].rstrip().split("\n")[-1], source[end:].lstrip().split("\n")[0]
        if (_protected(lines, ids, {r[0] for r in rows}, order, {r[0] for r in after}, prefix, suffix)
                or (order[0] != ids[0] and (ThaiNameGuard._name_context(prefix)
                                            or _linked(prefix, lines[order[0]].text)))
                or (order[-1] != ids[-1] and _linked(lines[order[-1]].text, suffix))
                or _plan(after, lines, boxes, h)[1]):
            continue
        rendered = "\n".join(" ".join(lines[i].text for i in row) for row in after)
        moved = {i for i, _ in moves}
        if (Counter(ids) != Counter(order) or Counter(block.text) != Counter(rendered)
                or [i for i in ids if i not in moved] != [i for i in order if i not in moved]):
            raise ValueError("Small-box placement changed the text or body order")
        active = iter(order)
        block.line_ids[:] = [next(active) if lines[i].text.strip() else i for i in block.line_ids]
        block.text = rendered
        page.markdown = page.markdown[:start]+rendered+page.markdown[end:]
        edits.append(dict(start=start, end=end, before=rows, after=after, moves=moves))
        if hasattr(page, "audit_issues"):
            for i, host in moves:
                page.audit_issues.append(AuditSpan("thai_small_boxes", "low", list(lines[i].bbox),
                                                   message=f"Placed raised box after box {host}",
                                                   line_id=i, block_id=block.id))
            if page.audit_summary:
                page.audit_summary["total_issues"] = len(page.audit_issues)
                counts = page.audit_summary.setdefault("issues_by_kind", {})
                counts["thai_small_boxes"] = counts.get("thai_small_boxes", 0)+len(moves)
    return edits
