"""Every step between the detector and the finished page is really taken: one page each that comes out wrong without it.

Pure-python: detector, layout model, recognizer and table model are stand-ins, so no weights are needed."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aksonocr_lite.blanks import add_dotted_blanks
from aksonocr_lite.layout import Block
from aksonocr_lite.pipeline import Config, Converter
from aksonocr_lite.table import TableStructure


class Reader:
    """Reads the same text on every picture."""

    analyzer, flip = None, "auto"

    def __init__(self, text):
        self.text = text

    def recognize_detailed(self, crops, collect_audit=True):
        return [(self.text, 0.99, 0.99, None, False)] * len(crops)


def converter(blocks, lines=(), cells=None, **cfg):
    """A Converter whose models give `blocks` and `lines` for whatever page it is shown."""
    conv = object.__new__(Converter)
    conv.cfg = Config(rotate=False, dewarp=False, tables=cells is not None, audit=False, **cfg)
    conv.layout = lambda img: [Block(label, 0.97, [float(v) for v in box], k) for k, (label, *box) in enumerate(blocks)]
    conv.det = conv.table_det = lambda img, unclip_ratio=None: []
    conv.verifier = conv.page_ori = conv.dewarper = conv.rec = None
    conv.tatr = cells
    conv._last_table_carry = None
    conv.given = []

    def recognize(img, quads, keep_crops=False, empty_drops=None):
        conv.given = list(quads)
        return [dict(l) for l in lines]

    conv._recognize_quads = recognize
    conv._read_upright = lambda crops: [("", 0.0)] * len(crops)
    return conv


def line(text, x0, y0, x1, y1, conf=0.99):
    return dict(text=text, bbox=[float(x0), float(y0), float(x1), float(y1)], confidence=conf, char_confidence=conf,
                poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], _flipped=False)


def paper(h=600, w=900):
    return np.full((h, w, 3), 255, np.uint8)


def ink(img, box, value=0, step=9):
    x0, y0, x1, y1 = (int(v) for v in box)
    for x in range(x0 + 3, x1 - 3, step):
        img[y0 + 3:y1 - 3, x:x + 3] = value


def draw(img, lines):
    for l in lines:
        ink(img, l["bbox"])
    return img


def dots(img, x, y, n, step=12):
    for k in range(n):
        cv2.circle(img, (x + k * step, y), 2, (0, 0, 0), -1, cv2.LINE_AA)


def test_default_regions_only_add_metadata_to_the_original_page():
    text = [line("นางสาวเกื้อกูล แซ่ตั้ง", 60, 90, 450, 124),
            line("วันที่ ๑๙ มิถุนายน", 60, 155, 450, 185)]
    image = draw(paper(), text)
    layout = [("text", 40, 75, 540, 200)]
    old = converter(layout, text, timings=False, thai_regions=False).page(image).to_dict()
    assert "regions" not in old
    assert [entry["text"] for entry in old["lines"]] == [entry["text"] for entry in text]
    page = converter(layout, text, timings=False).page(image).to_dict()
    regions = page.pop("regions")
    assert [(r["kind"], r["line_ids"]) for r in regions] == [("body", [0, 1])]
    assert page == old


def test_only_the_first_recognizer_judges_a_pattern():
    text = [line("ข้อความจริงของหน้านี้", 60, 40 + 50 * k, 700, 70 + 50 * k) for k in range(5)]
    seals = [line("06QS๗ขMวค8"[k], 60 + 60 * k, 400, 90 + 60 * k, 430, 0.85) for k in range(10)]
    img = draw(paper(), text)
    for l in seals:
        ink(img, l["bbox"], 215)
    for path, kept in ((None, 15), ("large.onnx", 5)):
        conv = converter([], text + seals, second_rec_path=path)
        conv.rec = SimpleNamespace(second=path)
        both, conv._recognize_quads = conv._recognize_quads, lambda img, quads, **kw: (
            both(img, quads, **kw) if conv.rec.second or not path else [dict(l, text="ส", char_confidence=0.6) for l in seals])
        assert len(conv.page(img).lines) == kept and conv.rec.second == path


def test_a_pattern_behind_the_text_and_scraps_of_a_line_are_left_out():
    text = [line("ข้อความจริงของหน้านี้", 60, 40 + 50 * k, 700, 70 + 50 * k) for k in range(5)]
    seals = [line("ส", 60 + 60 * k, 400, 90 + 60 * k, 430, 0.6) for k in range(10)]
    img = draw(paper(), text)
    for l in seals:
        ink(img, l["bbox"], 215)
    page = converter([("text", 50, 30, 720, 450)], text + seals).page(img)
    assert [l.text for l in page.lines] == [l["text"] for l in text]
    scrap = line("ปรกศ", 200, 50, 260, 76, 0.5)
    page = converter([("text", 50, 30, 720, 450)], text + [scrap]).page(draw(paper(), text))
    assert [l.text for l in page.lines] == [l["text"] for l in text]


def test_a_box_across_two_columns_is_cut_before_it_is_read():
    img = paper()
    ink(img, (50, 100, 430, 130))
    ink(img, (470, 100, 850, 130))
    conv = converter([("text", 50, 40, 432, 300), ("text", 468, 40, 850, 300)])
    conv.det = lambda img, unclip_ratio=None: [np.float32([[50, 100], [850, 100], [850, 130], [50, 130]])]
    conv.page(img)
    assert len(conv.given) == 2


@pytest.mark.parametrize("on", [True, False])
def test_the_blanks_of_a_form(on):
    text = [line("วันที่", 50, 100, 130, 150), line("เดือน", 270, 100, 350, 150)]
    img = draw(paper(300), text)
    dots(img, 145, 138, 10)
    dots(img, 365, 138, 24)
    page = converter([("text", 40, 90, 700, 160)], text, dotted_blanks=on).page(img)
    assert ("." * 10 in page.markdown and "." * 24 in page.markdown) == on
    assert page.markdown.replace(".", "").split() == ["วันที่", "เดือน"]


def test_the_verifier_is_asked_about_what_was_read_not_about_counted_dots():
    text = [line("วันที่", 50, 100, 130, 150), line("เดือน", 270, 100, 350, 150)]
    img = draw(paper(300), text)
    dots(img, 145, 138, 10)
    dots(img, 365, 138, 24)
    dots(img, 50, 218, 50)
    got = []

    class Verifier:
        def verify_lines(self, crops, lines, audits, **settings):
            got.extend(l["text"] for _, l, _ in zip(crops, lines, audits))

    conv = converter([("text", 40, 90, 700, 240)], [dict(l, _crop=paper(50, 80)) for l in text])
    conv.verifier = Verifier()
    page = conv.page(img)
    assert "." * 50 in page.markdown
    assert got == ["วันที่ " + "." * 10, "เดือน " + "." * 24]


def table_model(rows, cols, seen):
    model = object.__new__(TableStructure)
    model.pad = 0
    model.detect = lambda canvas: ([dict(label="table row", score=0.9, bbox=[0.0, float(a), 600.0, float(b)]) for a, b in zip(rows, rows[1:])]
                                   + [dict(label="table column", score=0.9, bbox=[float(a), 0.0, float(b), float(rows[-1])]) for a, b in zip(cols, cols[1:])])

    def call(crop, lines=None):
        seen.append([l["text"] for l in lines or []])
        return TableStructure.__call__(model, crop, lines)

    return call


def bill():
    text = []
    for k, y in enumerate((20, 80, 124)):
        text += [line(f"รายการที่ {k + 1}", 120, 100 + y, 300, 124 + y), line(f"{k + 1},200", 500, 100 + y, 580, 124 + y)]
    return text


def test_the_rows_of_a_table_are_fitted_to_its_print():
    seen, text = [], bill()
    conv = converter([("table", 100, 100, 700, 260)], text, cells=table_model((10, 60, 86, 160), (0, 350, 600), seen))
    html = conv.page(draw(paper(), text)).markdown
    assert seen == [[l["text"] for l in text]]
    assert all(f"<td>รายการที่ {k}</td><td>{k},200</td>" in html.replace("th>", "td>") for k in (1, 2, 3))


@pytest.mark.parametrize("on", [True, False])
def test_the_lone_dashes_of_a_table(on):
    seen, text = [], []
    for k in range(4):
        y = 120 + 40 * k
        text.append(line("รายการที่หนึ่ง", 120, y, 280, y + 26))
        if k in (0, 3):
            text.append(line("1,250", 350, y, 410, y + 26))
    img = draw(paper(), text)
    for y in (176, 216):
        img[y - 1:y + 2, 375:385] = 0
    conv = converter([("table", 100, 100, 700, 300)], text, cells=table_model((10, 54, 94, 134, 180), (0, 220, 600), seen), table_dashes=on)
    assert conv.page(img).markdown.replace("th>", "td>").count("<td>-</td>") == 2 * on


def test_a_running_head_and_a_list_of_names_are_read_row_by_row():
    head = [line("เล่ม ๑๒๔ ตอนที่ ๑๑ ก", 60, 100, 300, 130), line("หน้า ๑", 380, 60, 460, 90), line("ราชกิจจานุเบกษา", 340, 100, 520, 130), line("๒ มีนาคม ๒๕๕๐", 600, 100, 780, 130)]
    left, right = ["นายหนึ่ง ดี", "นายสอง ดี", "นายสาม ดี", "นางสี่ ดี"], ["นายห้า ดี", "นายหก ดี", "นายเจ็ด ดี", "นางแปด ดี"]
    people = [line(t, x, 240 + 40 * k, x + 110, 266 + 40 * k) for x, side in ((60, left), (460, right)) for k, t in enumerate(side)]
    text = head + people
    page = converter([("header", 55, 98, 305, 132), ("header", 335, 58, 525, 132), ("header", 595, 98, 785, 132), ("text", 55, 235, 180, 390), ("text", 455, 235, 580, 390)], text).page(draw(paper(), text))
    words = " ".join(page.markdown.split())
    assert words.index("หน้า ๑") < words.index("เล่ม ๑๒๔") < words.index("ราชกิจจานุเบกษา") < words.index("๒ มีนาคม")
    assert all(a + " " + b in words for a, b in zip(left, right))


def test_lines_are_looked_at_again_right_after_the_first_reading():
    conv = converter([("text", 40, 40, 460, 150)])
    del conv._recognize_quads                                        # the real one
    conv.line_ori = lambda crops: [False] * len(crops)
    called = []
    conv._read_again_lower = lambda img, lines: called.append(("lower", [l["text"] for l in lines]))
    conv._read_again_wider = lambda img, lines: called.append(("wider", [l["text"] for l in lines]))
    conv.rec = Reader("อัตรา ()")
    conv.det = lambda img, unclip_ratio=None: [np.float32([[50, 50], [200, 50], [200, 80], [50, 80]])]
    conv.page(paper())
    assert called == [("lower", ["อัตรา ()"]), ("wider", ["อัตรา ()"])]


@pytest.mark.parametrize("flags,on,second", [([], True, None), (["--no-dotted-blanks", "--no-table-dashes", "--no-raised-numbers", "--keep-stamps", "--keep-watermark", "--second-rec", "large.onnx"], False, "large.onnx")])
def test_the_flags_of_the_command_line_reach_the_converter(monkeypatch, flags, on, second):
    import aksonocr_lite
    from aksonocr_lite.cli import main

    got = {}

    class Nothing:
        def convert(self, src, max_pages=None):
            return []

    monkeypatch.setattr(aksonocr_lite, "load", lambda **settings: got.update(settings) or Nothing())
    main(["page.png", "-q", *flags])
    assert (got["dotted_blanks"], got["table_dashes"], got["raised_numbers"], got["skip_stamps"], got["skip_watermark"], got["second_rec_path"]) == (on, on, on, on, on, second)


@pytest.mark.parametrize("flags, expected", [
    ([], (True, False, False)),
    (["--mode", "standard"], (True, False, False)),
    (["--thai-regions"], (True, False, False)),
    (["--no-thai-regions"], (False, False, False)),
    (["--mode", "table"], (True, True, False)),
    (["--thai-chart-tables"], (True, True, False)),
    (["--mode", "historical"], (True, False, True)),
])
def test_document_modes_reach_the_cli_converter(monkeypatch, flags, expected):
    import aksonocr_lite
    from aksonocr_lite.cli import main

    def load(**options):
        cfg = Config(**options)
        assert (cfg.thai_regions, cfg.thai_chart_tables, cfg.thai_quote_adaptive) == expected
        assert not (cfg.thai_quote_order or cfg.thai_reading_order or cfg.thai_recovery)
        return SimpleNamespace(convert=lambda *args, **kw: [])

    monkeypatch.setattr(aksonocr_lite, "load", load)
    main(["page.png", "-q", "-f", "json", *flags])


@pytest.mark.parametrize("flags", [
    ["--mode", "table"], ["--thai-chart-tables"], ["--region-reference", "absent.txt"],
])
def test_cli_rejects_region_requests_with_regions_disabled(flags, capsys):
    from aksonocr_lite.cli import main

    with pytest.raises(SystemExit) as err:
        main(["page.png", "-f", "json", "--no-thai-regions", *flags])
    assert err.value.code == 2
    assert "--no-thai-regions" in capsys.readouterr().err.split("error:")[-1]


def test_invalid_modes_fail_before_loading_models():
    import aksonocr_lite

    with pytest.raises(ValueError, match="document mode"):
        aksonocr_lite.load(mode="typo")
    with pytest.raises(ValueError, match="require thai_regions"):
        Config(mode="table", thai_regions=False)
