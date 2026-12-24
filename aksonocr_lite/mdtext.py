"""The text of a page as Markdown that a viewer shows the way it was printed.

A Markdown viewer runs lines together unless told otherwise, takes everything up to the next blank line after a table for
part of the table, and reads some characters as commands: `2*3*4` loses its stars, a dash alone on a line turns the line
above it into a heading, `9.` followed by `5.` is counted on as 10. What was printed has to stay visible, so lines end with
a hard break (two spaces), blocks stand apart, and a character that would be taken for a command gets a backslash."""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser

_RULE_LINE_RE = re.compile(r"([-=_*~`+])(?:\s*\1)*|[|:\s-]*-[|:\s-]*")       # a line of dashes, or one dash
_LINE_COMMAND_RE = re.compile(r"#{1,6}(?=\s|$)|[*+](?=\s)|-(?=\s+[฿$€£\d.>#*+~`_=-]|\s.*-$)|>|```|~~~")
_TAG_OR_LINK_RE = re.compile(r"<(?=[A-Za-z/!?])|&(?=#?\w+;)|\](?=[(:])|\\(?=[!-/:-@\[-`{-~])")
_ITEM_RE = re.compile(r"([0-9]{1,9})([.)])(?=\s|$)")
_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)
_IN_ROW_RE = re.compile(r"<t[rdh]\b", re.I)
_TABLE_TAG_RE = re.compile(r"(<table\b[^>]*>|</table>|<tr\b[^>]*>|</tr>|<t[dh]\b[^>]*>.*?</t[dh]>)\s*", re.I | re.S)
_FIGURE_CELL_RE = re.compile(r"[-+(]?[฿$€£]?\s?\d[\d,]*(?:\.\d+)?\s?%?[)A-Za-z]?|[-–—]")


def _escape_pairs(text: str) -> str:
    """Stars, tildes, backquotes and underscores that a viewer would pair up and leave out."""
    for mark in "*~`_":
        m = re.escape(mark)
        if mark == "`":
            paired = len(re.findall("`+", text)) > 1
        else:                                                  # an underscore inside a word is a letter
            before, after = (r"(?<![^\W_])", r"(?![^\W_])") if mark == "_" else ("", "")
            opens = re.search(rf"{before}(?<!{m}){m}+(?=[^\s{m}])", text)
            closes = [c.start() for c in re.finditer(rf"(?<=[^\s{m}]){m}+{after}", text)]
            paired = opens and closes and opens.start() < closes[-1]
        if paired:
            text = re.sub(rf"\\.|{m}", lambda k: k.group() if len(k.group()) > 1 else "\\" + mark, text)
    return text


def _lines(text: str) -> list[str]:
    return [s for s in (l.strip() for l in _TAG_OR_LINK_RE.sub(lambda m: "\\" + m.group(), text).splitlines()) if s]


def text_block(text: str) -> str:
    """The lines of one block, each on a line of its own in the viewer, and every character as it was read."""
    return _escape_pairs("  \n".join("\\" + l if _RULE_LINE_RE.fullmatch(l) or _LINE_COMMAND_RE.match(l) else l for l in _lines(text)))


def heading_block(text: str) -> str:
    """A heading ends with its line in Markdown, so each printed line of it is marked. Number signs at its end would be
    taken for a closing mark."""
    return "\n".join("## " + _escape_pairs(re.sub(r"(?:^|(?<=\s))(?=#+$)", r"\\", l)) for l in _lines(text))


def hard_breaks(text: str) -> str:
    """Text that is Markdown already (from a vision-language model): only the breaks between its lines are kept."""
    out = text.split("\n")
    for i, (line, below) in enumerate(zip(out, out[1:])):
        if line.strip() and below.strip() and not re.match(r"\s*(?:[|<#]|```)", line) and not re.match(r"\s*(?:[|<]|```)", below):
            out[i] = line.rstrip() + "  "
    return "\n".join(out)


def join_blocks(parts: list[str]) -> str:
    """Blocks with a blank line between them. A viewer counts the items of a list by itself from the first one on, so a
    number that does not follow the one above it is kept from becoming an item."""
    out: list[str] = []
    last, blank = None, False
    for line in "\n\n".join(p for p in parts if p).split("\n"):
        m = _ITEM_RE.match(line)
        if m:
            n, mark = m.groups()
            inner = re.match(r"\s+(?:[-*+>#~`_=]|[0-9]{1,9}[.)](?:\s|$))", line[m.end():])          # "8) 1. B" is no list in a list
            if inner or (n[0] == "0" and len(n) > 1) or (last and last[1] == mark and int(n) != last[0] + 1):
                line, last = f"{n}\\{line[len(n):]}", None if blank else last
            else:
                last = int(n), mark
        elif line.strip() and blank:
            last = None
        blank = not line.strip()
        out.append(line)
    return "\n".join(out)


def table_rows(md: str) -> str:
    """HTML tables with one printed row on one line, for a reader of the raw text as well. No blank line may stand inside
    a table: a viewer would take the rest of it for text."""
    def rows(m: re.Match) -> str:
        t = _TABLE_TAG_RE.sub(lambda k: k.group(1).strip() + ("" if _IN_ROW_RE.match(k.group(1)) else "\n"), m.group())
        return "\n".join(l for l in t.splitlines() if l.strip())
    return _TABLE_RE.sub(rows, md)


class _Cells(HTMLParser):
    """Rows of (tag, text) of one table. `plain` is False when cells are merged or a table stands inside another."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, str]]] = []
        self.plain, self._tables, self._cell = True, 0, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._tables += 1
            self.plain &= self._tables == 1
        elif tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.plain &= bool(self.rows) and self._cell is None
            self.plain &= not any(k in ("rowspan", "colspan") and (v or "1").strip() != "1" for k, v in attrs)
            self._cell = tag, ""
        elif tag == "br" and self._cell:
            self._cell = self._cell[0], self._cell[1] + "\n"

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell and self.rows:
            self.rows[-1].append(self._cell)
            self._cell = None

    def handle_data(self, data):
        if self._cell:
            self._cell = self._cell[0], self._cell[1] + data


def _pipe_cell(text: str) -> str:
    text = _escape_pairs(_TAG_OR_LINK_RE.sub(lambda m: "\\" + m.group(), text))
    return "<br>".join(" ".join(l.split()) for l in text.split("\n") if l.strip()).replace("|", "\\|")


def pipe_table(rows: list[list[str]], header: bool) -> str:
    """Rows of cells as a pipe table. Markdown has no table without a heading row: where none was printed it stays empty.
    Columns of figures stand to the right, as in print."""
    n = max((len(r) for r in rows), default=0)
    if not n:
        return ""
    rows = [list(r) + [""] * (n - len(r)) for r in rows]
    body = rows[1:] if header else rows
    right = [bool(v) and 2 * sum(bool(_FIGURE_CELL_RE.fullmatch(c)) for c in v) > len(v)
             for v in ([r[k].strip() for r in body if r[k].strip()] for k in range(n))]
    row = lambda cells: "| " + " | ".join(cells) + " |"
    head = [_pipe_cell(c) for c in rows[0]] if header else [""] * n
    return "\n".join([row(head), row(["---:" if r else "---" for r in right]), *(row([_pipe_cell(c) for c in r]) for r in body)])


def pipe_tables(md: str) -> str:
    """HTML tables as pipe tables, which read as a table in the raw text too. A table with merged cells stays HTML: pipes
    cannot show it."""
    def one(m: re.Match) -> str:
        p = _Cells()
        p.feed(m.group())
        p.close()
        rows = [r for r in p.rows if r]
        if not p.plain or not rows or len(rows[0]) < 2 and max(map(len, rows)) < 2:
            return m.group()
        return pipe_table([[t for _, t in r] for r in rows], header=any(tag == "th" for tag, _ in rows[0]))
    return _TABLE_RE.sub(one, md)
