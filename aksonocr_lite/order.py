"""Repairs to the layout model's reading order, made only where the page itself settles which order is right.

The model's order is right on nearly every page, whatever the layout, so nothing here sorts a page anew. Three
mistakes it does make can be told from the geometry of the printed lines alone:

- `read_down`: of two paragraphs one above the other in one column, the lower is read first.
- `finish_columns`: a column of running text is left half-way for the next column and taken up again further down.
- `place_margin_notes`: the headings printed in the margin beside their paragraphs are read in one go.

Everything is measured on the boxes of the text lines. The model's own boxes can reach into the next column."""
from __future__ import annotations

import statistics

RUNNING = frozenset({"text", "abstract", "content", "reference"})
HEADINGS = frozenset({"paragraph_title", "doc_title"})
MARGIN = "aside_text"
FULL_LINE = 0.75         # a line this long, against its column, runs across it
MIN_RUNNING_LINES = 5    # full lines each column needs before it counts as running text
COLUMN_GAP = 1.6         # line heights: blocks of a column further apart than this are separated by more than a paragraph


def _box(b: dict, rows) -> list[float]:
    """The box around the lines of a block; the model's box when it has none."""
    q = [rows(i) for i in b.get("_lines") or []]
    if not q:
        return list(b["bbox"])
    return [min(r[0] for r in q), min(r[1] for r in q), max(r[2] for r in q), max(r[3] for r in q)]


def _across(a, b) -> float:
    """Shared width of two boxes over the width of the narrower one."""
    return (min(a[2], b[2]) - max(a[0], b[0])) / max(1.0, min(a[2] - a[0], b[2] - b[0]))


def _same_column(a, b, line_h: float) -> bool:
    """Do two boxes stand in one column: one over the other, with a common left edge or a common middle?"""
    if _across(a, b) < 0.8:
        return False
    return abs(a[0] - b[0]) <= 1.5 * line_h or abs(a[0] + a[2] - b[0] - b[2]) <= 1.5 * line_h


def _over(a, b, line_h: float) -> bool:
    """Does box `a` end where `b` begins, or higher?"""
    return a[3] <= b[1] + 0.35 * line_h


def read_down(seq: list[dict], rows, line_h: float) -> int:
    """A block read right after what stands under it in its own column goes before that. Returns how many blocks moved.

    Only paragraphs and headings that follow each other in the order: a block read much later than what stands under
    it is a sidebar or a caption, and where that belongs is for the model to say."""
    plain = lambda b: b["label"] in RUNNING | HEADINGS and b.get("_lines")
    moved = 0
    for n in range(1, len(seq)):
        if not plain(seq[n]):
            continue
        q, to, near = _box(seq[n], rows), n, False
        while to and plain(seq[to - 1]):
            under = _box(seq[to - 1], rows)
            if not (_same_column(q, under, line_h) and _over(q, under, line_h)):
                break
            near |= under[1] - q[3] <= COLUMN_GAP * line_h
            to -= 1
        if near:
            seq.insert(to, seq.pop(n))
            moved += 1
    return moved


def _full_lines(blocks: list[dict], rows, x0: float, x1: float) -> int:
    return sum(rows(i)[2] - rows(i)[0] >= FULL_LINE * (x1 - x0) for b in blocks if b["label"] in RUNNING for i in b["_lines"])


def finish_columns(seq: list[dict], rows, line_h: float) -> int:
    """Two columns of running text of which the left one is broken off and resumed are read one after the other.

    All of this must hold: the order goes left, right, left, right; every block of the stretch lies in one of the two
    columns, so no heading, table or picture runs across; both columns carry on over the break with no more space than
    between two paragraphs, for a wider space parts two rows of the page; and each column is running text above the
    break and below it, for short pieces side by side are cards, or a form. Returns how many blocks moved."""
    for a in range(len(seq) - 3):
        if seq[a]["label"] not in RUNNING or not seq[a].get("_lines"):
            continue
        left = _box(seq[a], rows)
        side, end = [], a            # side[k]: 0 for a block of the left column, 1 for one to the right of it
        for b in seq[a:]:
            q = _box(b, rows)
            if b["label"] not in RUNNING | HEADINGS or not b.get("_lines"):
                break
            if q[2] <= left[2] + line_h and q[0] >= left[0] - line_h:
                side.append(0)
            elif q[0] >= left[2] - 0.5 * line_h:
                side.append(1)
            else:
                break
            end += 1
        turns = [k for k in range(1, len(side)) if side[k] != side[k - 1]]
        if len(turns) != 3:
            continue
        part = [seq[a:a + turns[0]], seq[a + turns[0]:a + turns[1]], seq[a + turns[1]:a + turns[2]], seq[a + turns[2]:end]]
        boxes = [[_box(b, rows) for b in p] for p in part]
        foot, head = [max(q[3] for q in boxes[k]) for k in (0, 1)], [min(q[1] for q in boxes[k]) for k in (2, 3)]
        if not all(-0.35 * line_h <= h - f <= COLUMN_GAP * line_h for f, h in zip(foot, head)):
            continue
        spans = [(min(q[0] for k in s for q in boxes[k]), max(q[2] for k in s for q in boxes[k])) for s in ((0, 2), (1, 3))]
        wide = [x1 - x0 for x0, x1 in spans]
        if min(wide) < 0.6 * max(wide):
            continue                 # a narrow note beside the text
        if any(_full_lines(p, rows, *spans[k % 2]) < MIN_RUNNING_LINES for k, p in enumerate(part)):
            continue
        seq[a:end] = part[0] + part[2] + part[1] + part[3]
        return len(part[2])
    return 0


def place_margin_notes(seq: list[dict], rows, line_h: float) -> int:
    """Notes in the margin that are read one after the other go before the paragraphs they stand beside.

    Old law books and dictionaries print the heading of each paragraph in the margin, level with its first line. Two
    notes or more read in a row are placed when each stands clear of the text at its side and level with a paragraph. A
    note under another one that has no paragraph of its own is its second line. Returns how many notes were placed."""
    for a, first in enumerate(seq):
        if first["label"] != MARGIN or not first.get("_lines"):
            continue
        end = a
        while end < len(seq) and seq[end]["label"] == MARGIN and seq[end].get("_lines"):
            end += 1
        notes = seq[a:end]
        paragraphs = [b for b in seq[:a] + seq[end:] if b["label"] in RUNNING and b.get("_lines")]
        beside: list[dict] = []
        for note in notes:
            q = _box(note, rows)
            if q[3] - q[1] > 1.5 * (q[2] - q[0]):         # printed up the side of the page
                return 0
            level = [b for b in paragraphs for p in [_box(b, rows)] if (p[0] >= q[2] - 0.5 * line_h or p[2] <= q[0] + 0.5 * line_h)
                     and any(abs(rows(i)[1] + rows(i)[3] - 2 * q[1] - line_h) <= 1.2 * line_h for i in b["_lines"][:1])]
            if len(level) == 1:
                beside.append(level[0])
            elif not level and beside and 0 <= q[1] - _box(notes[len(beside) - 1], rows)[3] + 0.35 * line_h <= line_h:
                beside.append(beside[-1])
            else:
                return 0
        if len({id(b) for b in beside}) < 2:
            continue
        rest = seq[:a] + seq[end:]
        seq[:] = [c for b in rest for c in [n for n, t in zip(notes, beside) if t is b] + [b]]
        return len(notes)
    return 0


def finish_paired_columns(seq: list[dict], rows, line_h: float, figure_block=None) -> int:
    """Two side-by-side non-numeric columns split across two tiers (L1, R1, [far-right top tag], L2, R2) are read
    down the left column, then the right.

    Applies to paired invoice/receipt header or address blocks where BOTH L2 aligns directly under L1 and R2 aligns
    directly under R1 across the tier break, with a clean horizontal gutter and non-numeric content on both sides.
    An optional single top-tier block strictly to the right of R1 (e.g. a date field) is placed before the pair."""
    allowed = RUNNING | HEADINGS | frozenset({"figure_title", "header", "vision_footnote"})
    is_num = figure_block or (lambda _b: False)
    moved, a = 0, 0
    while a < len(seq) - 3:
        if seq[a]["label"] not in allowed or not seq[a].get("_lines") or is_num(seq[a]):
            a += 1
            continue
        if seq[a + 1]["label"] not in allowed or not seq[a + 1].get("_lines") or is_num(seq[a + 1]):
            a += 1
            continue
        b_l1, b_r1 = _box(seq[a], rows), _box(seq[a + 1], rows)
        if not (
            b_r1[0] >= b_l1[2] + 1.5 * line_h
            and abs(b_r1[1] - b_l1[1]) <= 1.2 * line_h
            and abs(b_r1[3] - b_l1[3]) <= 1.2 * line_h
        ):
            a += 1
            continue
        k = a + 2
        extras = []
        if k < len(seq) and seq[k]["label"] in allowed and seq[k].get("_lines"):
            bx = _box(seq[k], rows)
            if bx[0] >= b_r1[2] + 0.5 * line_h and abs(bx[1] - b_l1[1]) <= 1.5 * line_h:
                extras.append(k)
                k += 1
        if k + 1 < len(seq) and all(
            seq[m]["label"] in allowed and seq[m].get("_lines") and not is_num(seq[m]) for m in (k, k + 1)
        ):
            l1, r1 = seq[a], seq[a + 1]
            l2, r2 = seq[k], seq[k + 1]
            if (
                l1["label"] in HEADINGS
                and r1["label"] not in HEADINGS
                and l2["label"] in HEADINGS
                and r2["label"] not in HEADINGS
            ):
                a += 1
                continue
            b_l2, b_r2 = _box(l2, rows), _box(r2, rows)
            if (
                abs(b_l2[0] - b_l1[0]) <= 1.2 * line_h
                and abs(b_r2[0] - b_r1[0]) <= 1.2 * line_h
                and 0 <= b_l2[1] - b_l1[3] <= 3.5 * line_h
                and 0 <= b_r2[1] - b_r1[3] <= 3.5 * line_h
                and b_r1[0] >= b_l2[2] + 1.0 * line_h
                and b_r2[0] >= b_l2[2] + 1.0 * line_h
                and abs(b_l2[1] - b_r2[1]) <= 1.2 * line_h
            ):
                ex = [seq[m] for m in extras]
                seq[a:k + 2] = ex + [l1, l2, r1, r2]
                moved += 1
                a = k + 2
                continue
        a += 1
    return moved


def finish_split_masthead(seq: list[dict], rows, line_h: float) -> int:
    """A left-aligned masthead split into two touching header blocks (L1, far-right header R1, L2) is read together
    before the far-right metadata box R1."""
    head_like = frozenset({"header", "vision_footnote"})
    moved = 0
    for a in range(len(seq) - 2):
        l1, r1, l2 = seq[a], seq[a + 1], seq[a + 2]
        if not (l1["label"] in head_like and r1["label"] == "header" and l2["label"] in head_like):
            continue
        if not (l1.get("_lines") and r1.get("_lines") and l2.get("_lines")):
            continue
        b_l1, b_r1, b_l2 = _box(l1, rows), _box(r1, rows), _box(l2, rows)
        rw = max(1.0, b_r1[2] - b_r1[0])
        if (
            b_r1[0] >= b_l1[2] + 3.0 * line_h
            and abs(b_l2[0] - b_l1[0]) <= 1.2 * line_h
            and -0.25 * line_h <= b_l2[1] - b_l1[3] <= 0.8 * line_h
            and b_l2[1] < b_r1[3]
            and (b_r1[2] - max(b_r1[0], b_l2[2])) >= 0.70 * rw
        ):
            seq[a:a + 3] = [l1, l2, r1]
            moved += 1
    return moved


def attach_table_footnotes(seq: list[dict], rows, line_h: float) -> int:
    """A `vision_footnote` printed directly under a table/chart/figure in the same column stays right after it
    when the layout model jumps to a horizontally disjoint column in between."""
    parents = frozenset({"table", "chart", "figure", "image"})
    moved = 0
    a = 0
    while a < len(seq) - 2:
        parent = seq[a]
        if parent["label"] not in parents:
            a += 1
            continue
        bp = _box(parent, rows)
        hit = -1
        for k in range(a + 2, min(len(seq), a + 4)):
            fn = seq[k]
            if fn["label"] != "vision_footnote" or not fn.get("_lines"):
                continue
            bf = _box(fn, rows)
            if not parent.get("_lines") and fn.get("bbox") is not None:
                if max(abs(bf[c] - fn["bbox"][c]) for c in range(4)) > 1.5 * line_h:
                    continue
            if not (0.0 <= bf[1] - bp[3] <= 2.5 * line_h and _across(bf, bp) >= 0.70):
                continue
            if bf[0] < bp[0] - 1.5 * line_h or bf[2] > bp[2] + 1.5 * line_h:
                continue
            between = seq[a + 1:k]
            if all(
                _box(m, rows)[0] >= bp[2] + 0.5 * line_h or _box(m, rows)[2] <= bp[0] - 0.5 * line_h
                for m in between
            ):
                hit = k
                break
        if hit >= 0:
            seq.insert(a + 1, seq.pop(hit))
            moved += 1
            a += 2
            continue
        a += 1
    return moved


def promote_top_title(seq: list[dict], rows, line_h: float) -> int:
    """A `doc_title` sitting at the very top of the page (level with an earlier top-band block) goes beside
    that top-band group when the layout model jumps down past figures/lower text before reading it."""
    non_text = frozenset({"image", "chart", "figure", "seal", "header_image"})
    moved = 0
    k = 2
    while k < len(seq):
        blk = seq[k]
        if blk["label"] != "doc_title" or not blk.get("_lines"):
            k += 1
            continue
        bt = _box(blk, rows)
        if k + 1 < len(seq) and seq[k + 1].get("_lines") and seq[k + 1]["label"] not in non_text:
            bn = _box(seq[k + 1], rows)
            if _across(bt, bn) >= 0.5 and -0.35 * line_h <= bn[1] - bt[3] <= 4.0 * line_h:
                k += 1
                continue
        earlier_text = [(a, _box(seq[a], rows)) for a in range(k) if seq[a].get("_lines") and seq[a]["label"] not in non_text]
        if not earlier_text or min(b[1] for _, b in earlier_text) < bt[1] - 2.0 * line_h:
            k += 1
            continue
        top_band = []
        for a, b in earlier_text:
            if (
                seq[a]["label"] != "table"
                and abs(b[1] - bt[1]) <= 2.0 * line_h
                and b[1] < bt[3] and bt[1] < b[3]
                and (b[2] <= bt[0] - 0.5 * line_h or b[0] >= bt[2] + 0.5 * line_h)
            ):
                top_band.append((a, b))
            else:
                break
        if not top_band:
            k += 1
            continue
        anchor = top_band[-1][0]
        if anchor > k - 2:
            k += 1
            continue
        deep = False
        ok = True
        for m in range(anchor + 1, k):
            bm = seq[m]
            if not bm.get("_lines") or bm["label"] in non_text:
                continue
            bx = _box(bm, rows)
            if bx[1] < bt[3] + 1.0 * line_h:
                ok = False
                break
            if bx[1] >= bt[3] + 4.0 * line_h:
                deep = True
        if not (ok and deep):
            k += 1
            continue
        ins = anchor + 1
        for a, b in top_band:
            if bt[0] < b[0]:
                ins = a
                break
        seq.insert(ins, seq.pop(k))
        moved += 1
        k += 1
    return moved


def settle_order(seq: list[dict], rows, *, figure_block=None) -> int:
    """All repairs on the blocks `seq` (in reading order, changed in place); `rows(i)` is the box of line `i`."""
    heights = [rows(i)[3] - rows(i)[1] for b in seq for i in b.get("_lines") or []]
    if len(heights) < 2:
        return 0
    line_h = max(1.0, statistics.median(heights))
    return (
        read_down(seq, rows, line_h)
        + finish_columns(seq, rows, line_h)
        + promote_top_title(seq, rows, line_h)
        + attach_table_footnotes(seq, rows, line_h)
        + finish_paired_columns(seq, rows, line_h, figure_block=figure_block)
        + finish_split_masthead(seq, rows, line_h)
        + place_margin_notes(seq, rows, line_h)
    )
