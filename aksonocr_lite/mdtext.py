"""The text of a page as Markdown that a viewer shows the way it was printed.

A Markdown viewer runs lines together unless told otherwise, takes everything up to the next blank line after a table for
part of the table, and reads some characters as commands: `2*3*4` loses its stars, a dash alone on a line turns the line
above it into a heading, `9.` followed by `5.` is counted on as 10. What was printed has to stay visible, so lines end with
a hard break (two spaces), blocks stand apart, and a character that would be taken for a command gets a backslash."""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser

_RULE_LINE_RE = re.compile(r"([-=_*~`+])(?:\s*\1)*|(?=[|:\s]*-)[|:\s-]+")       # a line of dashes, or one dash
_LINE_COMMAND_RE = re.compile(r"#{1,6}(?=\s|$)|[*+](?=\s)|-(?=\s+[฿$€£\d.>#*+~`_=-]|\s.*-$)|>|```|~~~")
_TAG_OR_LINK_RE = re.compile(r"<(?=[A-Za-z/!?]|[^\s<>@]+@)|&(?=#?\w+;)|\](?=[(:])|\\(?=[!-/:-@\[-`{-~])")
_WIDE_ITEM_RE = re.compile(r"^([-*+]|[0-9]{1,9}[.)])(?:\s{2,}|\t)")             # a wide gap after the mark would make it code
_ITEM_RE = re.compile(r"([0-9]{1,9})([.)])(?=\s|$)")
_TABLE_EDGE_RE = re.compile(r"(?<!\\)<(/?)table\b[^>]*>", re.I)          # not one that was printed: that has a backslash
_FENCE_RE = re.compile(r" {0,3}(?:```|~~~)")
_PIPE_RULE_RE = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*")
_OWN_LINE_RE = re.compile(r"\s*(?:#{1,6}\s|</?(?:table|thead|tbody|tfoot|tr|td|th|div|p|ul|ol|li|h[1-6]|hr|pre)\b)", re.I)
_IN_ROW_RE = re.compile(r"<t[rdh]\b", re.I)
_TABLE_TAG_RE = re.compile(r"(<table\b[^>]*>|</table>|<tr\b[^>]*>|</tr>|<t[dh]\b[^>]*>.*?</t[dh]>)\s*", re.I | re.S)
OPEN, CLOSE = "\ue010", "\ue011"                  # round a raised number (see raised.py): private characters, never printed or read
_RAISED_RE = re.compile(f"{OPEN}([^{CLOSE}]*){CLOSE}")
_RAISED_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_FIGURE_CELL_RE = re.compile(r"[-+(]?[฿$€£]?\s?\d[\d,]*(?:\.\d+)?\s?%?[)A-Za-z]?|[-–—]")


def _raised(text: str, before: str, after: str) -> str:
    return _RAISED_RE.sub(lambda m: m[1].translate(_RAISED_DIGITS) if m[1].isascii() else before + m[1] + after, text) if OPEN in text else text


def plain_text(text: str) -> str:
    """Raised numbers for a reader without markup: 10³, ข้อ ๙๓[๑๖]. Unicode has no raised Thai digits."""
    return _raised(text, "[", "]")


def marked_up(text: str) -> str:
    """Raised numbers for Markdown and HTML, once everything else in the text is escaped: 10³, ข้อ ๙๓<sup>๑๖</sup>."""
    return _raised(text, "<sup>", "</sup>")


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
    out = (l.strip() for l in marked_up(_TAG_OR_LINK_RE.sub(lambda m: "\\" + m.group(), text)).splitlines())
    return [_WIDE_ITEM_RE.sub(r"\1 ", l) for l in out if l]


def text_block(text: str) -> str:
    """The lines of one block, each on a line of its own in the viewer, and every character as it was read."""
    return _escape_pairs("  \n".join("\\" + l if _RULE_LINE_RE.fullmatch(l) or _LINE_COMMAND_RE.match(l) else l for l in _lines(text)))


def heading_block(text: str) -> str:
    """A heading ends with its line in Markdown, so each printed line of it is marked. Number signs at its end would be
    taken for a closing mark."""
    return "\n".join("## " + _escape_pairs(re.sub(r"(?:^|(?<=\s))(?=#+$)", r"\\", l)) for l in _lines(text))


def hard_breaks(text: str) -> str:
    """Text that is Markdown already (from a vision-language model): only the breaks between its lines are kept. Code is
    left alone, and text right below a pipe table is set apart, as it would become a row of it."""
    lines = text.splitlines()
    out: list[str] = []
    code = table = False
    for i, line in enumerate(lines):
        below = lines[i + 1] if i + 1 < len(lines) else ""
        if _FENCE_RE.match(line):
            code = not code
        elif not code:
            if table and line.strip() and "|" not in line:
                out.append("")
            table = bool(line.strip()) and "|" in line and (table or "|" in below and bool(_PIPE_RULE_RE.fullmatch(below)))
            if line.strip() and below.strip() and not table and not line.endswith("\\") and not _OWN_LINE_RE.match(line):
                line = line.rstrip() + "  "
        out.append(line)
    return "\n".join(out)


def join_blocks(parts: list[str]) -> str:
    """Blocks with a blank line between them. A viewer counts the items of a list by itself from the first one on, so a
    number that does not follow the one above it is kept from becoming an item. Code and tables have no such items."""
    out: list[str] = []
    last, blank, code, tables = None, False, False, 0
    for line in "\n\n".join(p for p in parts if p).split("\n"):
        code ^= bool(_FENCE_RE.match(line))
        m = _ITEM_RE.match(line) if not code and not tables else None
        tables = max(0, tables + sum(-1 if e.group(1) else 1 for e in _TABLE_EDGE_RE.finditer(line)))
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


def _each_table(md: str, change) -> str:
    """`md` with every HTML table (with the tables inside it) passed through `change`, and a blank line on either side of
    it: a viewer takes what follows without one for a part of the table."""
    out: list[str] = []
    end = start = depth = 0
    for e in _TABLE_EDGE_RE.finditer(md):
        if not e.group(1):
            start = start if depth else e.start()
            depth += 1
        elif depth:
            depth -= 1
            if not depth:
                out += [md[end:start], change(md[start:e.end()])]
                end = e.end()
    if not out:
        return md
    out.append(md[end:])
    for i in range(0, len(out), 2):            # the text before, between and after the tables
        text = out[i]
        if i and text.strip():
            text = "\n\n" + re.sub(r"\A(?:[^\S\n]*\n)+", "", text).lstrip(" ")
        if i + 1 < len(out):
            text = text.rstrip() + "\n\n" if text.strip() else "\n\n" if i else ""
        out[i] = text
    return "".join(out)


def table_rows(md: str) -> str:
    """HTML tables with one printed row on one line, for a reader of the raw text as well. No blank line may stand inside
    a table: a viewer would take the rest of it for text."""
    def rows(table: str) -> str:
        t = _TABLE_TAG_RE.sub(lambda k: k.group(1).strip() + ("" if _IN_ROW_RE.match(k.group(1)) else "\n"), table)
        return "\n".join(l.rstrip() for l in t.splitlines() if l.strip())
    return _each_table(md, rows)


class _Cells(HTMLParser):
    """Rows of (tag, text) of one table. `plain` is False where pipes would lose something: merged cells, a table in a
    table, a caption, a raised figure (10<sup>3</sup> is not 103), a cell that is not closed."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, str]]] = []
        self.plain, self._tables, self._cell = True, 0, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._tables += 1
            self.plain &= self._tables == 1
        elif tag == "tr":
            self.plain &= self._cell is None
            self.rows.append([])
        elif tag in ("td", "th"):
            self.plain &= bool(self.rows) and self._cell is None
            self.plain &= not any(k in ("rowspan", "colspan") and (v or "1").strip() != "1" for k, v in attrs)
            self._cell = tag, ""
        elif tag == "br" and self._cell:
            self._cell = self._cell[0], self._cell[1] + "\n"
        else:
            self.plain &= tag in ("thead", "tbody", "tfoot")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell and self.rows:
            self.rows[-1].append(self._cell)
            self._cell = None
        elif tag in ("tr", "table"):
            self.plain &= self._cell is None

    def handle_data(self, data):
        if self._cell:
            self._cell = self._cell[0], self._cell[1] + data
        else:
            self.plain &= not data.strip()


def _pipe_cell(text: str) -> str:
    lines = (" ".join(_TAG_OR_LINK_RE.sub(lambda m: "\\" + m.group(), l).split()) for l in text.split("\n") if l.strip())
    lines = (l + "\\" if re.search(r"(?<!\\)(?:\\\\)*\\$", l) else l for l in lines)            # a last backslash would escape the <br>
    return _escape_pairs("<br>".join(lines)).replace("|", "\\|")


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
    def one(table: str) -> str:
        p = _Cells()
        p.feed(table)
        p.close()
        rows = [r for r in p.rows if r]
        if not p.plain or max(map(len, rows), default=0) < 2:
            return table
        return pipe_table([[t for _, t in r] for r in rows], header=any(tag == "th" for tag, _ in rows[0]))
    return _each_table(md, one)
