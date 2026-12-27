"""What the website keeps (space/site_data.py) and when its button keeps a page (space/app.py)."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
import site_data  # noqa: E402

READING = {"width": 800, "height": 600, "lines": [{"text": "นายสมชาย ใจดี"}], "audit_summary": {"flagged_lines": 1},
           "document_classification": {"doc_type": "receipt"}, "hybrid_routing": {"engine_used": "cpu"}}


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(site_data, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(site_data, "MIN_FREE_BYTES", 0)
    return tmp_path


def stats(folder):
    path = folder / "stats.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def kept(folder):
    return sorted(p.name for p in folder.glob("contributed/*/*"))


def test_a_server_without_a_folder_keeps_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(site_data, "DATA_DIR", "")
    monkeypatch.chdir(tmp_path)
    site_data.count_visit("203.0.113.7", "Firefox")
    site_data.count_read("web_image", 1.0, reading=READING)
    assert not site_data.keep_page(b"jpeg", READING) and not list(tmp_path.iterdir())


def test_statistics_hold_counts_but_no_text_and_no_address(folder):
    site_data.count_visit("203.0.113.7", "Firefox")
    site_data.count_visit("203.0.113.7", "Firefox")
    site_data.count_visit("203.0.113.8", "Firefox")
    site_data.count_read("web_image", 1.234, reading=READING, contributed=True, engine="Hybrid Auto")
    first, again, other, read = stats(folder)
    assert first["visitor"] == again["visitor"] != other["visitor"]
    assert (read["doc_type"], read["lines"], read["flagged"], read["engine_used"], read["contributed"]) == ("receipt", 1, 1, "cpu", True)
    raw = (folder / "stats.jsonl").read_text(encoding="utf-8")
    assert "203.0.113" not in raw and "Firefox" not in raw and "สมชาย" not in raw


def test_a_visitor_has_another_code_the_next_day(folder, monkeypatch):
    site_data.count_visit("203.0.113.7", "Firefox")
    monkeypatch.setattr(site_data, "_SALT", ("2000-01-01", site_data._SALT[1]))
    site_data.count_visit("203.0.113.7", "Firefox")
    first, second = stats(folder)
    assert first["visitor"] != second["visitor"]


def test_the_same_page_is_kept_once_with_its_last_reading(folder):
    assert site_data.keep_page(b"jpeg", READING) and site_data.keep_page(b"jpeg", {**READING, "width": 801})
    assert len(kept(folder)) == 2
    assert json.loads(next(folder.glob("contributed/*/*.json")).read_text(encoding="utf-8"))["width"] == 801


@pytest.mark.parametrize("kind", ["thai_id_card", "mobile_card"])
def test_cards_are_never_kept(folder, kind):
    assert not site_data.keep_page(b"jpeg", {**READING, "document_classification": {"doc_type": kind}}) and not kept(folder)


def test_no_page_is_kept_on_a_nearly_full_disk(folder, monkeypatch):
    monkeypatch.setattr(site_data, "MIN_FREE_BYTES", 1 << 62)
    assert not site_data.keep_page(b"jpeg", READING) and not kept(folder)


def test_a_folder_that_cannot_be_written_does_not_stop_the_reading(monkeypatch, tmp_path):
    (tmp_path / "file").touch()
    monkeypatch.setattr(site_data, "DATA_DIR", str(tmp_path / "file"))
    site_data.count_read("web_image", 1.0, reading=READING)
    assert not site_data.keep_page(b"jpeg", READING)


def test_uploads_of_an_earlier_run_are_deleted(tmp_path):
    old, new = tmp_path / "a" / "old.png", tmp_path / "b" / "new.png"
    for path in (old, new):
        path.parent.mkdir()
        path.touch()
    limit = max(p.stat().st_ctime for p in (old, new)) + 100
    os.utime(new, (limit + 100, limit + 100))
    assert site_data.clear_old_uploads(tmp_path, before=limit) == 1 and new.exists() and not old.exists()


def test_the_summary_counts_days_and_skips_a_broken_line(folder):
    site_data.count_visit("203.0.113.7", "Firefox")
    site_data.count_read("web_image", 2.0, reading=READING, contributed=True, engine="Hybrid Auto")
    site_data.count_read("api_pdf", 9.0, error="ValueError", engine="Hybrid Auto")
    with open(folder / "stats.jsonl", "a", encoding="utf-8") as f:
        f.write('{"at": "20')
    text = site_data.summary()
    assert text.splitlines()[1].split()[1:] == ["1", "1", "2", "1", "1"]            # visits, visitors, pages, kept, failed
    assert "median 2.0, longest 2.0" in text and "receipt 1" in text and "ValueError 1" in text


# --- the button -------------------------------------------------------------------------------------------------------
@pytest.fixture
def app(monkeypatch, folder):
    pytest.importorskip("gradio")
    app = pytest.importorskip("app")
    monkeypatch.setattr(app, "run_ocr", lambda *args: ("overlay", "banner", "doc", "audit", "text", json.dumps(READING)))
    monkeypatch.setattr(app.gr, "Info", lambda *args, **kw: None)
    return app


@pytest.fixture
def photo(tmp_path):
    """A phone photo: its file says where and with what it was taken."""
    Image = pytest.importorskip("PIL.Image")
    exif = Image.Exif()
    exif[271] = "SecretPhone"
    path = tmp_path / "ใบเสร็จของสมชาย.jpg"
    Image.new("RGB", (64, 48), "white").save(path, exif=exif)
    return str(path)


REST = (1, "preset", "Hybrid Auto", True, True, True, False, False)


def test_a_contributed_page_is_kept_without_the_photo_data(app, folder, photo):
    assert app._reader("web")(photo, None, *REST, True)[4] == "text"
    jpg = next(folder.glob("contributed/*/*.jpg"))
    assert b"SecretPhone" not in jpg.read_bytes() and b"SecretPhone" in Path(photo).read_bytes()
    assert (stats(folder)[0]["source"], stats(folder)[0]["contributed"]) == ("web_image", True)


def test_without_the_box_or_through_the_api_the_page_is_counted_but_not_kept(app, folder, photo):
    app._reader("web")(photo, None, *REST, False)
    app._reader("api")(photo, None, *REST)
    assert not kept(folder) and [(r["source"], r["contributed"]) for r in stats(folder)] == [("web_image", False), ("api_image", False)]


def test_the_samples_are_not_a_contribution(app, folder):
    app._reader("web")(str(app.SAMPLES_DIR / "invoice.png"), None, *REST, True)
    assert not kept(folder) and stats(folder)[0]["source"] == "sample"


def test_a_failed_reading_is_counted_and_still_shown_as_failed(app, folder, photo, monkeypatch):
    def fail(*args):
        raise RuntimeError("no model")
    monkeypatch.setattr(app, "run_ocr", fail)
    with pytest.raises(RuntimeError):
        app._reader("web")(photo, None, *REST, True)
    assert not kept(folder) and stats(folder)[0]["error"] == "RuntimeError"


def _box_and_endpoints(app):
    config = app.build_demo().get_config_file()
    boxes = [c for c in config["components"] if "pk-contribute" in (c["props"].get("elem_classes") or [])]
    public = [d["api_name"] for d in config["dependencies"] if d.get("api_visibility") == "public"]
    return boxes, public, {d["api_name"]: d for d in config["dependencies"]}


def test_the_box_is_ticked_and_the_api_keeps_its_ten_inputs(app, monkeypatch):
    boxes, public, by_name = _box_and_endpoints(app)
    assert len(boxes) == 1 and boxes[0]["props"]["value"] is True
    assert public == ["run_ocr"] and len(by_name["run_ocr"]["inputs"]) == 10
    monkeypatch.setattr(site_data, "DATA_DIR", "")
    assert _box_and_endpoints(app)[0] == []                                         # as on the Hugging Face Space


def test_the_sample_pictures_do_not_lie_among_the_files_that_are_deleted(app):
    demo = app.build_demo()
    assert demo.delete_cache
    icons = [c["props"]["icon"]["path"] for c in demo.get_config_file()["components"] if c["props"].get("icon")]
    assert len(icons) == 3 and all(Path(p).resolve().parent == app.SAMPLES_DIR for p in icons)
