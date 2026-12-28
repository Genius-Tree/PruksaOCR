"""Photographed pages are no slips or cards: what the router makes of a photo, what is cut out of it, and how the website shows it.

No weights are needed: the readers are stubs."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aksonocr_lite import schema
from aksonocr_lite.layout import Block
from aksonocr_lite.mobile import card_outline, rectify_card_or_doc
from aksonocr_lite.pipeline import Config, Converter
from aksonocr_lite.router import PreRouteResult, classify_document_post, route_document_pre
from aksonocr_lite.vlm import VLMConfig, VLMConverter

LARGE, SMALL = 0.06, 0.03                        # height of the print by the short side of the paper
LONG = "ในการประชุมครั้งนี้คณะกรรมการได้พิจารณาเรื่องที่เสนอและมีมติเห็นชอบตามที่ฝ่ายเลขานุการเสนอ"


def _on_desk(sheet=(300, 420), size=(800, 600), desk=45, paper=240):
    """A sheet or card of `sheet` (width, height) in the middle of a desk."""
    (w, h), (W, H) = sheet, size
    img = np.full((H, W, 3), desk, np.uint8)
    cv2.rectangle(img, ((W - w) // 2, (H - h) // 2), ((W + w) // 2, (H + h) // 2), (paper,) * 3, -1)
    return img


CARD, A4 = _on_desk((476, 300)), _on_desk((300, 424))
PICTURE_ON_A_PAGE = _on_desk((330, 520), desk=255, paper=60)           # a dark picture in the middle of a white page


def _route(img, loses_text=False, print_height=LARGE):
    return route_document_pre(img, check_qr=False, look=lambda picture, outline: (loses_text, print_height))


# ------------------------------------------------------------------------------------------------------- the route
def test_a_card_goes_the_same_way_as_before():
    for img, hint in ((CARD, "id_card"), (_on_desk((200, 520)), "mobile_photo")):          # a card, a till receipt
        asked, plain = _route(img), route_document_pre(img, check_qr=False)
        asked.elapsed_ms = plain.elapsed_ms = 0
        assert asked == plain and (asked.pre_doc_hint, asked.reading_order, asked.mobile_preprocess) == (hint, "rows", True)


def test_a_sheet_with_small_print_is_read_whole_as_a_document():
    r = _route(A4, print_height=SMALL)
    assert (r.preset_key, r.pre_doc_hint) == ("auto_layout", "sheet_photo")
    assert (r.reading_order, r.tables, r.mobile_preprocess, r.cell_recovery) == ("auto", "sure", False, False)


def test_nothing_is_cut_out_where_that_would_lose_text():
    assert card_outline(PICTURE_ON_A_PAGE) is not None                  # this is what cut a magazine page down to its picture
    r = _route(PICTURE_ON_A_PAGE, loses_text=True)
    assert (r.preset_key, r.reading_order, r.tables, r.mobile_preprocess) == ("auto_layout", "auto", True, False)


def test_the_text_is_only_looked_at_where_there_is_an_outline():
    blank = np.full((1000, 800, 3), 255, np.uint8)
    r = route_document_pre(blank, check_qr=False, look=lambda *a: pytest.fail("no outline to ask about"))
    assert r.preset_key == "auto_layout"


# ------------------------------------------------------------------------------------- what kind of paper it was
def _ln(text, bbox):
    x0, y0, x1, y1 = bbox
    return schema.Line(text=text, confidence=0.95, char_confidence=0.98, bbox=bbox, poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _page(texts, markdown="", **kw):
    """One row of the page per entry: a text, or a tuple of texts side by side."""
    lines = [_ln(t, [40.0 + 300 * c, 40.0 * r, 300.0 + 300 * c, 40.0 * r + 30]) for r, row in enumerate(texts)
             for c, t in enumerate(row if isinstance(row, tuple) else (row,))]
    return schema.Page(index=0, width=800, height=1000, rotation=0, dewarped=False, markdown=markdown or "\n\n".join(l.text for l in lines),
                       lines=lines, blocks=[], timings={}, **kw)


POEM = _page(["บทที่ ๑", "แสงดาวส่องฟ้ายามค่ำคืน", "ลมพัดผ่านทุ่งนา", "๑๒"])
PRICES = _page(["ร้านทดสอบ", ("ข้าวผัด", "60"), ("น้ำเปล่า", "10")])
DARK_SURROUND = PreRouteResult("slip_receipt", "auto", "sure", False, False, "receipt_photo")
SHEET = PreRouteResult("auto_layout", "auto", "sure", False, False, "sheet_photo")
CUT_CARD = PreRouteResult("mobile_card", "rows", False, True, False, "id_card", rectified_ar=1.59)
STRIP = PreRouteResult("slip_receipt", "rows", False, False, False, "slip_receipt")
GRID = PreRouteResult("table", "rows", True, False, True, "invoice_table")


@pytest.mark.parametrize("route", [DARK_SURROUND, SHEET])
def test_a_photo_is_a_receipt_by_its_prices_not_by_the_desk_around_it(route):
    kind = lambda page: (lambda c: (c.doc_type, c.use_receipt_formatter))(classify_document_post(page, pre_route=route))
    assert kind(POEM) == ("general_doc", False)
    assert kind(PRICES) == ("receipt", True)
    for rows in (["ก 25.00", "ข 1,250.00V"], ["ก 25 บาท", "ข 30.-"], [("ก่อน", "25"), ("ขวด", "฿30")]):
        assert kind(_page(rows)) == ("receipt", True), rows
    for rows in (["หน้า 12", "ปี 2567"], ["12", "13"], [("12", "ข้อความ")], ["ก 25.00"], ["25.00 ก", "ปี 2.5"]):
        assert kind(_page(rows)) == ("general_doc", False), rows


def test_a_photographed_invoice_without_its_table_keeps_each_price_beside_its_item():
    bill = _page(["ใบแจ้งหนี้ / ใบกำกับภาษี", ("กระดาษ", "20.00"), ("ปากกา", "15.00")])
    for route in (DARK_SURROUND, SHEET, GRID):
        c = classify_document_post(bill, pre_route=route)
        assert (c.doc_type, c.use_receipt_formatter) == ("invoice_table", True)
    assert classify_document_post(bill).use_receipt_formatter is False              # a scan: as before
    table = _page(["ใบแจ้งหนี้ / ใบกำกับภาษี", ("กระดาษ", "20.00"), ("ปากกา", "15.00")], markdown="<table></table>")
    assert classify_document_post(table, pre_route=SHEET).use_receipt_formatter is False


def test_cards_and_screenshots_are_still_shown_row_by_row():
    for route in (CUT_CARD, STRIP):
        assert classify_document_post(POEM, pre_route=route).use_receipt_formatter is True
        assert classify_document_post(_page([LONG] * 6), pre_route=route).use_receipt_formatter is False
    assert classify_document_post(POEM, pre_route=GRID).use_receipt_formatter is False     # a picture frame, no table


# ------------------------------------------------------------------------------------------------ cutting a card out
def _box(x, y, w=120, h=20):
    return np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])


def _converter(boxes, text="กขคง", sure=0.99, **cfg):
    conv = object.__new__(Converter)
    conv.cfg = Config(rotate=False, dewarp=False, audit=False, table_dashes=False, dotted_blanks=False, line_image=False, timings=False, **{"tables": False, **cfg})
    conv.det = conv.table_det = lambda img, unclip_ratio=None: list(boxes)
    conv.rec = SimpleNamespace(second=None, analyzer=None, recognize_detailed=lambda crops, collect_audit=True: [(text, sure, sure, None, False) for _ in crops])
    conv.layout, conv.line_ori = lambda img: [], lambda crops: [False] * len(crops)
    conv.verifier = conv.page_ori = conv.tatr = conv.dewarper = conv._last_table_carry = None
    return conv


ON_CARD, BESIDE = [_box(200, 180), _box(200, 230), _box(200, 280, h=40)], _box(300, 540)


def test_what_the_text_says_of_an_outline():
    outline = card_outline(CARD)
    loses, height = _converter(ON_CARD).look_at_outline(CARD, outline)
    assert loses is False and height == pytest.approx(20 / 300, rel=0.05)           # half the lines are 20 high, the card is 300
    assert _converter([*ON_CARD, BESIDE]).look_at_outline(CARD, outline)[0] is True
    assert _converter([*ON_CARD, BESIDE], sure=0.5).look_at_outline(CARD, outline)[0] is False      # the grain of a table
    on_its_side = [q[:, ::-1].copy() for q in ON_CARD[:2]]                         # height is the short side of a line
    assert _converter(on_its_side).look_at_outline(CARD, outline)[1] == pytest.approx(20 / 300, rel=0.05)
    assert _converter([]).look_at_outline(CARD, outline) == (False, 0.0)


def test_the_same_photo_is_looked_at_once():
    conv = _converter(ON_CARD)
    first = conv.look_at_outline(CARD, card_outline(CARD))
    conv.det = lambda *a, **k: pytest.fail("looked at already")
    assert conv.look_at_outline(CARD, card_outline(CARD)) == first
    with pytest.raises(pytest.fail.Exception):
        conv.look_at_outline(CARD.copy(), card_outline(CARD))


@pytest.mark.parametrize("boxes,cut", [(ON_CARD, True), ([*ON_CARD, BESIDE], False)])
def test_a_page_is_cut_out_only_where_no_text_is_lost(boxes, cut):
    conv = _converter(boxes, mobile_preprocess=True)
    page = conv.page(CARD)
    assert page.rectified is cut
    size = rectify_card_or_doc(CARD)[0].shape[1::-1] if cut else CARD.shape[1::-1]
    assert (page.width, page.height) == size
    conv._last_read = None                                                           # asked again later, for the overlay
    assert conv.picture(CARD, page).shape[1::-1] == size


@pytest.mark.parametrize("cut", [True, False])
def test_the_vlm_is_given_the_picture_the_cpu_read(cut):
    seen, conv = [], VLMConverter(VLMConfig(rotate=False, mobile_preprocess=True, audit=False))
    conv._call_vlm = lambda img, prompt="": seen.append(img.shape[1::-1]) or "[]"
    cpu = _converter(ON_CARD if cut else [*ON_CARD, BESIDE], mobile_preprocess=True).page(CARD)
    page = conv.convert_image(CARD, cpu_ref_page=cpu)
    assert seen == [(cpu.width, cpu.height)] and page.rectified is cut
    conv.convert_image(CARD)                                                         # nobody has looked: as before
    assert seen[1] == rectify_card_or_doc(CARD)[0].shape[1::-1]


# ---------------------------------------------------------------------------------------- tables of photographed pages
@pytest.mark.parametrize("texts,table", [([LONG] * 6, True), (["ร้านทดสอบ", "ข้าวผัด", "60.00"], False)])
def test_running_text_keeps_a_table_that_a_bill_would_lose(monkeypatch, texts, table):
    """"sure" guards prices against the row of another item. A report has none, and lost good tables to it."""
    conv = _converter([], tables="sure", table_ocr=False)
    conv.layout = lambda img: [Block("table", 0.99, [0.0, 500.0, 700.0, 700.0], 0)]
    lines = [dict(text=t, bbox=[10.0, 40.0 * k, 700.0, 40.0 * k + 30], poly=[], confidence=0.99, char_confidence=0.99) for k, t in enumerate(texts)]
    conv._recognize_quads = lambda *a, **k: [dict(l) for l in lines]
    conv.tatr, conv._rows_as_printed = object(), lambda *a: False
    kept = []

    def tables_kept(img, lines, drops, tables, **kw):
        kept.append(len(tables))
        raise StopIteration                                                          # far enough

    monkeypatch.setattr("aksonocr_lite.pipeline.recover_table_dashes", tables_kept)
    with pytest.raises(StopIteration):
        conv.page(np.full((800, 720, 3), 255, np.uint8))
    assert kept == [int(table)]


# -------------------------------------------------------------------------------------------------------- the website
@pytest.fixture
def site(monkeypatch):
    """site(page) -> what the website shows of a photo with a dark surround that was read as `page`."""
    pytest.importorskip("gradio")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
    app = pytest.importorskip("app")
    photo = np.full((750, 1000, 3), 65, np.uint8)
    cv2.rectangle(photo, (210, 0), (790, 750), (228, 226, 222), -1)

    def show(page):
        conv = SimpleNamespace(cfg=SimpleNamespace(), page=lambda img, index=0: page, look_at_outline=lambda *a: pytest.fail("no card here"))
        monkeypatch.setattr(app, "get_converter", lambda: conv)
        monkeypatch.setattr(app, "use_recognizer", lambda *a: None)
        monkeypatch.setattr(app, "_load_bgr_page", lambda *a: (photo, "photo.jpg"))
        out = app.run_ocr("photo.jpg", None, 1, app.PRESET_AUTO, app.REC_MODEL_HYBRID, False, False, True, False, False)
        return conv.cfg, out[4], out[1]
    return show


def test_the_website_shows_a_photographed_page_in_reading_order(site):
    """Two columns side by side came out line by line across both, as if they were the items and prices of a receipt."""
    columns = _page([("แถวหนึ่งซ้าย", "แถวหนึ่งขวา"), ("แถวสองซ้าย", "แถวสองขวา")], markdown="แถวหนึ่งซ้าย\nแถวสองซ้าย\n\nแถวหนึ่งขวา\nแถวสองขวา")
    cfg, text, banner = site(columns)
    assert (cfg.reading_order, cfg.tables, cfg.mobile_preprocess) == ("auto", "sure", False)
    assert text.split() == ["แถวหนึ่งซ้าย", "แถวสองซ้าย", "แถวหนึ่งขวา", "แถวสองขวา"]
    assert "เอกสารทั่วไป" in banner and "สลิป" not in banner


def test_the_website_shows_a_photographed_receipt_row_by_row(site):
    _, text, banner = site(_page([("ข้าวผัด", "60.00"), ("น้ำเปล่า", "10.00")], markdown="ข้าวผัด\nน้ำเปล่า\n\n60.00\n10.00"))
    assert [row.split() for row in text.splitlines() if row.strip()] == [["ข้าวผัด", "60.00"], ["น้ำเปล่า", "10.00"]]
    assert "ใบเสร็จ" in banner
