"""A small raised number (footnote mark, power) is kept apart from what it stands beside. Drawn pages, no weights needed."""
import cv2
import numpy as np
import pytest

from aksonocr_lite.audit import parse_accounting_number, parse_html_table_grid
from aksonocr_lite.mdtext import CLOSE, OPEN, heading_block, plain_text, text_block
from aksonocr_lite.raised import Group, find_raised, mark_raised, place_of
from aksonocr_lite.rec import Recognizer
from aksonocr_lite.schema import AuditSpan
from aksonocr_lite.table import grid_to_html
from test_page_steps import converter, paper

LETTERS = "กขงดตนมรวสหอเ๐๑๒๓๔๕๖๗๘๙0123456789,.\"/"
FOOT, TALL, WIDE = 100, 30, 20          # where the letters stand, how tall and how wide they are drawn


class Eye:
    """Reads drawn pages: every character is a block in a grey of its own. `blurred`: what it takes a character for."""

    second = None

    def __init__(self, sure=1.0, **blurred):
        self.sure, self.blurred, self.asked = sure, blurred, 0

    def blocks(self, crop):
        g = crop[..., 0]
        _, _, stats, _ = cv2.connectedComponentsWithStats((g < 230).astype(np.uint8))
        out = []
        for x, y, w, h, area in sorted(stats[1:].tolist()):
            if area > 60 and y + h < len(g):           # what the lower edge cuts belongs to the next line
                out.append((LETTERS[min(len(LETTERS) - 1, round(float(np.median(g[y:y + h, x:x + w][g[y:y + h, x:x + w] < 230])) / 4))], x + w / 2))
        return out

    def read_alone(self, crops, upright=False):
        assert upright
        self.asked += len(crops)
        text = ["".join(self.blurred.get(c, c) for c, _ in self.blocks(crop)) for crop in crops]
        return [(t, self.sure, self.sure) for t in text]

    def places(self, crop, text):
        """The characters of `text` on the blocks from left to right; characters too many share the last block."""
        at, k, out = [x for _, x in self.blocks(crop)], 0, []
        for c in text:
            out.append((c, at[min(k, len(at) - 1)] if c != " " else (at[min(k, len(at) - 1)] - 15)))
            k += c != " "
        return out


def write(img, x, text, foot=FOOT, tall=TALL, wide=WIDE, gap=6):
    """Draws `text` and returns where it ends."""
    for c in text:
        if c != " ":
            cv2.rectangle(img, (x, foot - tall), (x + wide - 1, foot - 1), (LETTERS.index(c) * 4,) * 3, -1)
        x += wide + gap
    return x - gap


def raised(img, x, text, tall=17, lift=0):
    return write(img, x, text, foot=FOOT - TALL + 12 - lift, tall=tall, wide=11, gap=3)


def box(text, x0, x1, y0=FOOT - TALL - 14, y1=FOOT + 8, conf=0.99):
    return dict(text=text, bbox=[float(x0), float(y0), float(x1), float(y1)], confidence=conf, char_confidence=conf,
                poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], _flipped=False)


def texts(lines):
    return [plain_text(l["text"]) for l in lines]


def one_line(before, mark, after="", read=None, eye=None, tall=17, lift=0):
    """A line with a raised `mark`, read as `read` (everything in one go by default) -> its text afterwards."""
    img = paper(200, 900)
    x = raised(img, write(img, 60, before) + 3, mark, tall, lift)
    x = write(img, x + 25, after) if after else x
    glued = before + mark + (" " + after if after else "")
    return texts(mark_raised(img, [box(glued if read is None else read, 52, x + 8)], eye or Eye()))[0]


@pytest.mark.parametrize("before,mark,after,want", [
    ("ขอ ๙๓", "๑๖", "หนวยงาน", "ขอ ๙๓[๑๖] หนวยงาน"),            # after a number: article 93, note 16
    ("ขอ ๑๐๕/๑", "๒๓", "หกรม", "ขอ ๑๐๕/๑[๒๓] หกรม"),
    ("ขอ ๑๑", "๑", "กรณ", "ขอ ๑๑[๑] กรณ"),                      # the same digit three times: the last one is the mark
    ("สน", "๒", "", "สน[๒]"),                                    # after a word
    ("10", "3", "หนวย", "10³ หนวย"),                             # a power
])
def test_a_raised_number_is_set_apart(before, mark, after, want):
    before, after = ("".join(c for c in t if c in LETTERS or c == " ") for t in (before, after))
    want = "".join(c for c in want if c in LETTERS or c in " []³")
    assert one_line(before, mark, after) == want


@pytest.mark.parametrize("text", ["ขอ ๙๓๑๖ หนง", "๒๕๕๘", "1,250.00", "ขอ ๑๐๕/๑๒", "50 1234567890"])
def test_a_number_on_the_line_stays_whole(text):
    img = paper(200, 900)
    x = write(img, 60, text)
    eye = Eye()
    assert texts(mark_raised(img, [box(text, 52, x + 8)], eye)) == [text] and eye.asked == 0


@pytest.mark.parametrize("tall,lift", [(28, -14), (24, -12), (30, -8), (17, -5)])
def test_digits_a_little_smaller_or_higher_are_still_the_same_number(tall, lift):
    # old type and handwriting: the last digits do not stand quite level with the others; or their lower half has faded
    assert one_line("ขอ ๙๓", "๑๖", "หนง", tall=tall, lift=lift) == "ขอ ๙๓๑๖ หนง"


def test_a_line_that_climbs_on_curled_paper_has_no_raised_numbers():
    img, text = paper(200, 900), "ขอหนดกรรมหนวน ๔๗,๕๐๐"
    x, small = 60, {",": 8, "๕": 21, "๐": 17}
    for k, c in enumerate(text):
        x = write(img, x, c, foot=FOOT - max(0, 4 * (k - 9)), tall=small.get(c, TALL)) + 6
    line = box(text, 52, x + 2, FOOT - TALL - 50)
    eye = Eye()
    assert texts(mark_raised(img, [line], eye)) == [text] and eye.asked == 0


def test_letters_of_the_line_above_say_nothing_about_a_number():
    img = paper(200, 900)
    write(img, 80, "กขงด", foot=FOOT - TALL - 6)                 # nearer to the number than the first letter of its own line
    last = raised(img, 60, "๓")
    x = write(img, last + 20, "ขอ ๔ นมรวน")
    assert find_raised(img[30:110], 56, x + 8)[1][0].x0 == 60


def test_marks_over_a_letter_are_not_raised_numbers():
    img = paper(200, 900)
    x = write(img, 60, "ขอหนด")
    for k in (0, 2):
        cv2.rectangle(img, (62 + 26 * k, FOOT - TALL - 16), (76 + 26 * k, FOOT - TALL - 4), (LETTERS.index("๑") * 4,) * 3, -1)
    assert find_raised(img[FOOT - 60:FOOT + 20], 52, x + 8)[1] == []


def test_the_curl_of_a_broken_letter_is_not_a_raised_number():
    img = paper(200, 900)
    end = write(img, 60, "ขอหนด")
    last = raised(img, end + 6, "๒")
    x = write(img, last - 3, "ก", tall=16)                       # what is left of the letter begins under the curl
    x = write(img, x + 6, "ทยกอน".replace("ท", "ห").replace("ย", "น"))
    assert find_raised(img[FOOT - 60:FOOT + 20], 52, x + 8)[1] == []


def test_quotation_marks_stay():
    assert one_line("๒๕๕๘", '"') == '๒๕๕๘"'


@pytest.mark.parametrize("read,want", [
    ('สน"', "สน[๒]"),                      # taken for a quotation mark
    ("สน", "สน[๒]"),                       # not read at all
    ("สนก", "สนก"),                        # a letter there: nothing is touched
])
def test_a_mark_that_the_line_was_misread_at(read, want):
    assert one_line("สน", "๒", read=read) == want


def test_a_power_beside_figures_taller_than_the_letters():
    img = paper(200, 900)
    x = write(img, write(img, 60, "ขนมรว") + 20, "44", tall=42)
    x = write(img, write(img, x + 3, "3", foot=FOOT - 18, tall=27) + 25, "หนวน")
    assert texts(mark_raised(img, [box("ขนมรว 443 หนวน", 52, x + 8)], Eye())) == ["ขนมรว 44³ หนวน"]


@pytest.mark.parametrize("cut,quote", [(True, False), (False, True)])
def test_a_sign_at_the_end_of_the_line_goes_only_if_it_was_the_mark(cut, quote):
    img = paper(200, 900)
    end = write(img, 60, "สนมร")
    if quote:                                                     # printed there, and the mark stands after it
        end = write(img, end + 4, '"', foot=FOOT - TALL + 12, tall=12, wide=8)
    last = raised(img, end + 4, "๒๕")
    line = box('สนมร"', 52, end + (12 if cut else 2))
    assert texts(mark_raised(img, [line], Eye())) == ['สนมร[๒๕]' if cut else 'สนมร"[๒๕]']


def test_other_digits_there_are_replaced_only_if_the_number_before_is_right():
    assert one_line("ขอ ๑๐๕", "๒๒", "หนง", read="ขอ ๑๐๕๖๒ หนง") == "ขอ ๑๐๕[๒๒] หนง"
    assert one_line("ขอ ๑๐๕", "๒๒", "หนง", read="ขอ ๑๐๖๖๒ หนง") == "ขอ ๑๐๖๖๒ หนง"


def test_an_unsure_reading_changes_nothing():
    assert one_line("ขอ ๙๓", "๑๖", "หนง", eye=Eye(sure=0.8)) == "ขอ ๙๓๑๖ หนง"
    assert one_line("สน", "๒", read="สน", eye=Eye(sure=0.9)) == "สน"           # enough to cut it off, not to add it
    assert one_line("สน", "๒", eye=Eye(sure=0.9)) == "สน[๒]"


def test_a_loose_stroke_is_not_added_as_a_number():
    # as small as a scrap of handwriting, and the end of the line reads as nothing of the kind
    class Doubtful(Eye):
        def read_alone(self, crops, upright=False):
            return [(t if len(t) == 1 else t.rstrip("๑"), p, c) for t, p, c in super().read_alone(crops, upright)]

    assert one_line("ขอ ๒๗๗", "๑", read="ขอ ๒๗๗", eye=Doubtful(), tall=12) == "ขอ ๒๗๗"
    assert one_line("ขอ ๒๗๗", "๑", read="ขอ ๒๗๗", tall=12) == "ขอ ๒๗๗[๑]"


def test_a_raised_number_in_a_box_of_its_own_joins_the_line_it_stands_by():
    img = paper(200, 900)
    end = write(img, 60, "ขอ ๙๐")
    last = raised(img, end + 3, "๑๕")
    x = write(img, last + 25, "กรม")
    lines = [box("ขอ ๙๐", 52, end + 2), box("๑๕", end, last + 4, FOOT - TALL - 8, FOOT - TALL + 16), box("กรม", last + 20, x + 8)]
    out = mark_raised(img, lines, Eye())
    assert texts(out) == ["ขอ ๙๐[๑๕]", "กรม"]
    assert out[0]["bbox"][2] >= last - 1 and out[0]["bbox"][0] == 52 and out[0]["_read_poly"] == lines[0]["_read_poly"]


@pytest.mark.parametrize("boxed", [True, False])
def test_the_number_at_the_head_of_a_footnote(boxed):
    img = paper(200, 900)
    last = raised(img, 60, "๑๖")
    x = write(img, last + 12, "ขอ ๙๓ กรม")
    lines = [box("ขอ ๙๓ กรม", last + 8, x + 8)] + [box("๑๖", 56, last + 4, FOOT - TALL - 8, FOOT - TALL + 16)] * boxed
    log = []
    out = mark_raised(img, lines, Eye(), log)
    assert texts(out) == ["[๑๖] ขอ ๙๓ กรม"] and out[0]["bbox"][0] <= 61
    assert log == [{"from": "ขอ ๙๓ กรม", "to": "[๑๖] ขอ ๙๓ กรม", "bbox": out[0]["bbox"], "numbers": ["๑๖"], "conf": 0.99}]


def test_the_box_of_the_line_above_may_reach_down_to_the_number():
    img = paper(260, 900)
    last = raised(img, 60, "๑๖")
    x = write(img, last + 12, "ขอ ๙๓ กรม")
    above = box("หนวยงาน", 52, 700, FOOT - TALL - 80, FOOT - TALL + 16)          # as tall as if it held the number, but only its lowest part does
    assert texts(mark_raised(img, [above, box("ขอ ๙๓ กรม", last + 8, x + 8)], Eye())) == ["หนวยงาน", "[๑๖] ขอ ๙๓ กรม"]
    beside = box("หนวยงาน", 20, last + 4)                                        # a line that does hold it
    assert texts(mark_raised(img, [beside, box("ขอ ๙๓ กรม", last + 8, x + 8)], Eye())) == ["หนวยงาน", "ขอ ๙๓ กรม"]


def test_a_mark_in_a_tilted_box_is_read_level_as_well():
    class Level(Eye):
        """Reads single marks well only where their edges are straight up and down."""
        def read_alone(self, crops, upright=False):
            level = lambda c: len({tuple(r) for r in (c[..., 0] < 200).tolist() if any(r)}) <= 3
            return [(t, p, p if level(c) else 0.7) for (t, p, _), c in zip(super().read_alone(crops, upright), crops)]

    img = paper(200, 900)
    x = raised(img, write(img, 60, "ขอ ๙๔") + 3, "๑๗", lift=8)
    line = box("ขอ ๙๔๑๗", 52, x + 8)
    line["poly"] = [[52, 64], [x + 4, 54], [x + 6, 102], [54, 112]]
    assert texts(mark_raised(img, [line], Level())) == ["ขอ ๙๔[๑๗]"]


def test_a_number_in_the_next_column_is_left_alone():
    img = paper(200, 900)
    end = write(img, 60, "ขอ ๙๐")
    last = raised(img, end + 60, "๑๕")
    lines = [box("ขอ ๙๐", 52, end + 2), box("๑๕", end + 56, last + 4, FOOT - TALL - 8, FOOT - TALL + 16)]
    assert texts(mark_raised(img, lines, Eye())) == ["ขอ ๙๐", "๑๕"]


def test_two_marks_in_one_line():
    img = paper(200, 900)
    x = raised(img, write(img, 60, "ขอ ๙") + 3, "๑")
    x = raised(img, write(img, x + 25, "ขอ ๘") + 3, "๒")
    assert texts(mark_raised(img, [box("ขอ ๙๑ ขอ ๘๒", 52, x + 8)], Eye())) == ["ขอ ๙[๑] ขอ ๘[๒]"]


def test_a_box_that_takes_in_the_line_below():
    img = paper(260, 900)
    x = write(img, raised(img, write(img, 60, "ขอ ๙๓") + 3, "๑๖") + 25, "หนวยงาน".replace("ย", "น").replace("า", "ร"))
    for k in range(9):                                  # the marks of the next line stick into the box
        cv2.rectangle(img, (64 + 40 * k, FOOT + 14), (76 + 40 * k, FOOT + 40), (0, 0, 0), -1)
    out = texts(mark_raised(img, [box("ขอ ๙๓๑๖ หนวนงรน", 52, x + 8, FOOT - TALL - 30, FOOT + 28)], Eye()))
    assert out == ["ขอ ๙๓[๑๖] หนวนงรน"]


def test_a_digit_that_was_read_twice():
    places = [(c, x) for c, x in zip("ขอ ๙๔๑๗๑ ก", (10, 30, 45, 60, 80, 97, 109, 124, 140, 150))]
    group = lambda after: Group(92, 0, 114, 12, 2, 2, after)
    assert place_of("ขอ ๙๔๑๗๑ ก", places, group(22), "๑๗", 20, True) == (5, 8)
    assert place_of("ขอ ๙๔๑๗๑ ก", places, group(2), "๑๗", 20, True) is None         # there is print where the third one was read


def test_a_digit_of_the_mark_was_passed_over():
    places = [("ส", 10), ("น", 30), ("๒", 45), (" ", 75), ("ห", 90)]
    assert place_of("สน๒ ห", places, Group(40, 0, 66, 12, 2, 2, 20), "๒๓", 20, True) == (2, 3)
    assert place_of("๙๒ ห", [("๙", 30), *places[2:]], Group(40, 0, 66, 12, 2, 2, 20), "๒๓", 20, True) == (1, 2)      # the 9 is print of its own


def test_how_a_raised_number_is_written():
    text = f"ข้อ ๙๓{OPEN}๑๖{CLOSE} <b> 10{OPEN}3{CLOSE}"
    assert plain_text(text) == "ข้อ ๙๓[๑๖] <b> 10³"
    assert text_block(text) == "ข้อ ๙๓<sup>๑๖</sup> \\<b> 10³"
    assert heading_block(text) == "## ข้อ ๙๓<sup>๑๖</sup> \\<b> 10³"
    cell = dict(row=0, col=0, rowspan=1, colspan=1, is_header=False, bbox=[0, 0, 100, 30])
    html = grid_to_html([cell], [dict(text=f"๑,๒๐๐{OPEN}๑{CLOSE} & 5{OPEN}2{CLOSE}", bbox=[5, 5, 90, 25])])
    assert "<td>๑,๒๐๐<sup>๑</sup> &amp; 5²</td>" in html


def test_a_footnote_mark_is_no_part_of_a_figure_in_a_table():
    grid = parse_html_table_grid("<table><tr><td>1,200<sup>๑</sup></td><td>1,300¹</td><td>5<sup>๒</sup></td></tr></table>")
    assert [parse_accounting_number(c) for c in grid[0]] == [1200.0, 1300.0, 5.0]


@pytest.mark.parametrize("on", [True, False])
def test_the_page_keeps_them_apart(on):
    img = paper(200, 900)
    x = write(img, raised(img, write(img, 60, "ขอ ๙๓") + 3, "๑๖") + 25, "หนง")
    conv = converter([("text", 40, 40, 860, 130)], [box("ขอ ๙๓๑๖ หนง", 52, x + 8)], raised_numbers=on)
    conv.rec, conv.cfg.audit = Eye(), on
    page = conv.page(img)
    assert page.markdown == ("ขอ ๙๓<sup>๑๖</sup> หนง" if on else "ขอ ๙๓๑๖ หนง")
    assert [page.text, page.lines[0].text] == ["ขอ ๙๓[๑๖] หนง" if on else "ขอ ๙๓๑๖ หนง"] * 2
    assert [i.text for i in page.audit_issues if i.kind == "raised_number"] == ["ขอ ๙๓[๑๖] หนง"] * on


def test_the_audit_of_a_second_reader_shows_them_as_plain_text():
    """The verifier compares digits with the marks round a raised number still in the text; a reviewer must not see them."""
    class Verifier:
        def verify_lines(self, crops, lines, audits, **settings):
            for l, a in zip(lines, audits):
                a.needs_review = True
                a.reasons.append(f"differs: {l['text']}")
                a.spans.append(AuditSpan(kind="dual_disagree", severity="high", bbox=l["bbox"], text=l["text"],
                                         message=f"read '{l['text']}'", candidates=[[l["text"], 0.9], ["ขอ ๙๓๑๘", 0.8]]))

    img = paper(200, 900)
    x = write(img, raised(img, write(img, 60, "ขอ ๙๓") + 3, "๑๖") + 25, "หนง")
    conv = converter([("text", 40, 40, 860, 130)], [dict(box("ขอ ๙๓๑๖ หนง", 52, x + 8), _crop=paper(50, 80))])
    conv.rec, conv.verifier, conv.cfg.audit = Eye(), Verifier(), True
    page = conv.page(img)
    assert page.markdown == "ขอ ๙๓<sup>๑๖</sup> หนง"
    span = next(i for i in page.audit_issues if i.kind == "dual_disagree")
    assert [span.text, span.message, span.candidates[0][0]] == ["ขอ ๙๓[๑๖] หนง", "read 'ขอ ๙๓[๑๖] หนง'", "ขอ ๙๓[๑๖] หนง"]
    assert OPEN not in repr(page) and CLOSE not in repr(page)


def test_a_crop_of_one_digit_is_never_read_upside_down():
    class Turning(Recognizer):
        """Unsure of everything the right way up, sure of it upside down."""
        def __init__(self):
            self.flip, self.flip_margin, self.flip_auto_cconf, self.flip_auto_min, self.analyzer, self.second = "auto", 0.05, 0.92, 0.72, None, None

        def _run(self, crops, want_audit, pairs=0, evidence=None):
            return [("๑", 0.99, 0.99, None) if c[0, 0, 0] else ("6", 0.5, 0.5, None) for c in crops]

    crop = np.zeros((20, 40, 3), np.uint8)
    crop[-1] = 255
    assert Turning().read_alone([crop]) == [("๑", 0.99, 0.99)]
    assert Turning().read_alone([crop], upright=True) == [("6", 0.5, 0.5)]


def test_where_the_characters_stand():
    rec = object.__new__(Recognizer)
    rec.chars = ["", "ก", "๑", "๒"]
    from aksonocr_lite.combine import Clusters
    rec.clusters, rec.input = Clusters(rec.chars), "x"
    frames = [0, 1, 1, 0, 2, 0, 2, 3, 0, 0]              # ก ๑ ๑ ๒ over ten frames
    p = np.full((1, 10, 4), 0.01, np.float32)
    p[0, np.arange(10), frames] = 0.97
    rec.sess = type("Session", (), {"run": lambda self, out, feed: [p]})()
    crop = np.full((48, 80, 3), 255, np.uint8)            # a frame is 8 pixels wide
    assert rec.places(crop, "ก๑๑๒") == [("ก", 16.0), ("๑", 36.0), ("๑", 52.0), ("๒", 60.0)]
    assert [c for c, _ in rec.places(crop, "ก๑๒")] == ["ก", "๑", "๒"]          # a text other than the plain reading
    assert rec.places(crop, "ข") is None and rec.places(crop, "") is None and rec.places(crop, "ก๑" * 6) is None
