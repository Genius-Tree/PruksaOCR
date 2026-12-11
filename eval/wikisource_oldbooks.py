"""Old printed Thai books from Thai Wikisource as a development set. Evaluation only.

Thai Wikisource pairs page scans of out-of-copyright books with transcriptions that two volunteers have checked
("validated", quality level 4). That is the one open source of old Thai print with reliable text, and old books are
where this pipeline trails most on OpenThaiOCR-Bench-v1.

The transcriptions are CC-BY-SA-4.0, so they are used to measure, never to train (docs/training-data-manifest.md).
The benchmark's own `old_books` set is 61 of these pages; every book it drew from is left out here, so this set can
be used freely during development while the benchmark stays the final test.

    python -m eval.wikisource_oldbooks build                      # fetch ~300 pages into .cache/wikisource_oldbooks
    python -m eval.wikisource_oldbooks run --out base.jsonl       # OCR them with the default pipeline
    python -m eval.wikisource_oldbooks run --out small.jsonl --config '{"det_model": "small"}'
    python -m eval.wikisource_oldbooks score base=base.jsonl small=small.jsonl --ref base

Nothing fetched is committed: `.cache/` is git-ignored. Scores use a simple normalizer defined here, not the
leaderboard's, so they compare runs on this set with each other and are not leaderboard numbers.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import statistics
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://th.wikisource.org/w/api.php"
# Wikimedia asks automated clients to identify themselves: pass --user-agent with a way to reach you.
DEFAULT_UA = "thai-ocr-eval/1.0 (evaluation script)"
QUALITY_CATEGORY = {3: "หมวดหมู่:พิสูจน์อักษรแล้ว", 4: "หมวดหมู่:ตรวจสอบแล้ว"}
PAGE_TITLE_RE = re.compile(r"^หน้า:(.+)/(\d+)$")
DEFAULT_OUT = ".cache/wikisource_oldbooks"
DEFAULT_EXCLUDE = str(Path(__file__).with_name("openthaibench_v1_sources.json"))


# ---------------------------------------------------------------- pure helpers (unit-tested, no network)
def split_page_wikitext(raw: str) -> tuple[str, str, str]:
    """A ProofreadPage page is stored as <noinclude>header</noinclude>body<noinclude>footer</noinclude>.
    Returns (header, body, footer) with the quality tag removed; the header holds the running head and page number
    that are printed on the scan, so they belong in the reference."""
    m = re.match(r"(?s)\s*<noinclude>(.*?)</noinclude>(.*)<noinclude>(.*?)</noinclude>\s*$", raw or "")
    head, body, foot = m.groups() if m else ("", raw or "", "")
    head = re.sub(r"<pagequality[^>]*/>", "", head)
    return head.strip(), body.strip(), foot.strip()


def html_to_text(rendered: str) -> str:
    """Rendered wiki HTML -> plain text, one block per line. Footnote markers and style blocks are dropped."""
    s = re.sub(r"(?is)<style.*?</style>|<script.*?</script>|<sup[^>]*reference.*?</sup>", "", rendered or "")
    s = re.sub(r"(?i)<br\s*/?>|</(?:p|div|li|tr|h[1-6]|dd|dt|table|caption)>", "\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())


def thai_ratio(text: str) -> float:
    """Share of letters that are Thai (0.0 when there are no letters)."""
    letters = [ch for ch in text if ch.isalpha()]
    return sum("฀" <= ch <= "๿" for ch in letters) / len(letters) if letters else 0.0


def choose_pages(titles: list[str], excluded_books: set[str], per_book: int, seed: int) -> list[tuple[str, int, str]]:
    """Group page titles by book, drop excluded books, and take up to `per_book` pages of each, in a seeded order
    that does not depend on the order the API returned them. -> [(book, page number, title)]"""
    by_book: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for t in titles:
        m = PAGE_TITLE_RE.match(t)
        if m and m.group(1) not in excluded_books:
            by_book[m.group(1)].append((int(m.group(2)), t))
    rng = random.Random(seed)
    books = sorted(by_book)
    rng.shuffle(books)
    out = []
    for b in books:
        pages = sorted(by_book[b])
        for no, t in sorted(rng.sample(pages, min(per_book, len(pages)))):
            out.append((b, no, t))
    return out


def norm(s: str) -> str:
    """Markup stripped, NFC, sara am composed, whitespace collapsed, spaces between Thai characters removed."""
    s = html.unescape(re.sub(r"<[^>]+>", " ", s or ""))
    s = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", s)
    s = unicodedata.normalize("NFC", s).replace("ํา", "ำ")
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"(?<=[฀-๿])\s+(?=[฀-๿])", "", s)


def page_cer(reference: str, output: str) -> float:
    """Character error rate of one page, capped at 1 (a page cannot cost more than losing it entirely)."""
    g, o = norm(reference), norm(output)
    try:
        from rapidfuzz.distance import Levenshtein

        d = Levenshtein.distance(o, g)
    except ImportError:
        from eval.metrics import edit_distance

        d = edit_distance(g, o)
    return min(1.0, d / max(len(g), 1))


def score_runs(pages: list[dict], runs: dict[str, dict[str, str]], ref: str | None = None, n_boot: int = 2000, seed: int = 7) -> dict:
    """Per-book and overall CER for each run. The headline is the mean over books, so one long book cannot carry
    the result. With `ref`, also the paired difference to that run with a bootstrap interval over books."""
    per_page = {name: {p["id"]: page_cer(p["reference"], preds.get(p["id"], "")) for p in pages} for name, preds in runs.items()}
    books = sorted({p["book"] for p in pages})
    ids_of = {b: [p["id"] for p in pages if p["book"] == b] for b in books}
    report: dict = {"pages": len(pages), "books": len(books), "runs": {}}
    book_means: dict[str, dict[str, float]] = {}
    for name, cers in per_page.items():
        book_means[name] = {b: statistics.mean(cers[i] for i in ids_of[b]) for b in books}
        report["runs"][name] = {
            "cer_by_book_mean": statistics.mean(book_means[name].values()),
            "cer_by_page_mean": statistics.mean(cers.values()),
            "missing": sum(p["id"] not in runs[name] for p in pages),
        }
    if ref and ref in runs:
        rng = random.Random(seed)
        for name in runs:
            if name == ref:
                continue
            diffs = [book_means[name][b] - book_means[ref][b] for b in books]
            boots = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))
            report["runs"][name]["vs_ref"] = {
                "ref": ref, "delta": statistics.mean(diffs),
                "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
                "books_better": sum(d < -1e-9 for d in diffs), "books_worse": sum(d > 1e-9 for d in diffs),
            }
    report["by_book"] = {b: {name: book_means[name][b] for name in runs} | {"pages": len(ids_of[b])} for b in books}
    return report


# ---------------------------------------------------------------- network
class Wiki:
    def __init__(self, user_agent: str, pause: float):
        self.ua, self.pause = user_agent, pause

    def call(self, post: bool = False, **params) -> dict:
        params.update(format="json", formatversion="2")
        q = urllib.parse.urlencode(params)
        req = urllib.request.Request(API if post else f"{API}?{q}", data=q.encode() if post else None, headers={"User-Agent": self.ua})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    out = json.load(r)
                time.sleep(self.pause)
                return out
            except Exception:  # transient network or rate-limit error: back off and retry
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")

    def fetch(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": self.ua})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                time.sleep(self.pause)
                return data
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")

    def category_pages(self, category: str) -> list[str]:
        titles, cont = [], {}
        while True:
            d = self.call(action="query", list="categorymembers", cmtitle=category, cmnamespace="250", cmlimit="500", **cont)
            titles += [m["title"] for m in d["query"]["categorymembers"]]
            if "continue" not in d:
                return titles
            cont = d["continue"]


def build(a) -> int:
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    excluded = set(json.load(open(a.exclude, encoding="utf-8"))["sets"]["old_books"]["sources"]) if a.exclude else set()
    wiki = Wiki(a.user_agent, a.pause)
    titles = wiki.category_pages(QUALITY_CATEGORY[a.level])
    chosen = choose_pages(titles, excluded, a.per_book, a.seed)
    print(f"level-{a.level} pages: {len(titles)}; books left out (benchmark): {len(excluded)}; candidates: {len(chosen)}", flush=True)

    index = out / "pages.jsonl"
    have = {json.loads(line)["title"] for line in index.open(encoding="utf-8")} if index.exists() else set()
    n_kept = len(have)
    with index.open("a", encoding="utf-8") as f:
        for book, no, title in chosen:
            if n_kept >= a.max_pages:
                break
            if title in have:
                continue
            d = wiki.call(action="query", titles=title, prop="revisions", rvprop="content", rvslots="main")
            page = d["query"]["pages"][0]
            if "revisions" not in page:
                continue
            head, body, foot = split_page_wikitext(page["revisions"][0]["slots"]["main"]["content"])
            wikitext = "\n\n".join(x for x in (head, body, foot) if x)
            if not wikitext:
                continue
            rendered = wiki.call(post=True, action="parse", text=wikitext, contentmodel="wikitext", prop="text", disablelimitreport="1", title=title)
            reference = html_to_text(rendered["parse"]["text"])
            if len(reference) < a.min_chars or thai_ratio(reference) < a.min_thai:
                continue
            info = wiki.call(action="query", titles=f"File:{book}", prop="imageinfo", iiprop="url|size|extmetadata",
                             iiurlwidth=str(a.width), iiurlparam=f"page{no}-{a.width}px",
                             iiextmetadatafilter="LicenseShortName")["query"]["pages"][0]
            ii = (info.get("imageinfo") or [{}])[0]
            if not ii.get("thumburl"):
                continue
            pid = f"ws{a.level}_{page['pageid']}"
            (out / "images" / f"{pid}.jpg").write_bytes(wiki.fetch(ii["thumburl"]))
            row = {
                "id": pid, "book": book, "page": no, "title": title, "quality": a.level, "reference": reference,
                "image": f"images/{pid}.jpg", "width": ii.get("thumbwidth"), "height": ii.get("thumbheight"),
                "scan_licence": ((ii.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value"),
                "text_licence": "CC-BY-SA-4.0 (Thai Wikisource contributors)",
                "source_url": "https://th.wikisource.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            n_kept += 1
            if n_kept % 25 == 0:
                print(f"  {n_kept} pages", flush=True)
    print(f"done: {n_kept} pages in {index}", flush=True)
    return 0


def load_pages(data: str) -> list[dict]:
    return [json.loads(line) for line in (Path(data) / "pages.jsonl").open(encoding="utf-8")]


def run(a) -> int:
    import cv2

    import aksonocr_lite

    pages = load_pages(a.data)
    conv = aksonocr_lite.load(**json.loads(a.config))
    t0 = time.perf_counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for n, p in enumerate(pages, 1):
            img = cv2.imread(str(Path(a.data) / p["image"]))
            md = conv.page(img).markdown if img is not None else ""
            f.write(json.dumps({"id": p["id"], "output": md}, ensure_ascii=False) + "\n")
            if n % 50 == 0 or n == len(pages):
                print(f"[{n}/{len(pages)}] {(time.perf_counter() - t0) / n:.2f} s/page", flush=True)
    return 0


def score(a) -> int:
    pages = load_pages(a.data)
    runs = {}
    for spec in a.preds:
        name, _, path = spec.partition("=")
        runs[name] = {r["id"]: r.get("output") or "" for r in map(json.loads, open(path, encoding="utf-8"))}
    rep = score_runs(pages, runs, ref=a.ref or None)
    print(f"{rep['pages']} pages from {rep['books']} books (CER, lower is better; headline = mean over books)")
    for name, r in rep["runs"].items():
        line = f"  {name:24} by book {r['cer_by_book_mean']:.4f}   by page {r['cer_by_page_mean']:.4f}   missing {r['missing']}"
        if "vs_ref" in r:
            v = r["vs_ref"]
            line += (f"   vs {v['ref']} {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
                     f"  books better {v['books_better']} / worse {v['books_worse']}")
        print(line)
    if a.json:
        json.dump(rep, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="fetch validated pages and their scans")
    b.add_argument("--out", default=DEFAULT_OUT)
    b.add_argument("--level", type=int, choices=[3, 4], default=4, help="4 = validated (two proofreaders), 3 = proofread once")
    b.add_argument("--per-book", type=int, default=4)
    b.add_argument("--max-pages", type=int, default=300)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--width", type=int, default=1280, help="scan width in pixels (a standard Wikimedia thumbnail step)")
    b.add_argument("--min-chars", type=int, default=200)
    b.add_argument("--min-thai", type=float, default=0.6, help="skip pages that are not mostly Thai")
    b.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="benchmark source list whose old-book titles are left out")
    b.add_argument("--pause", type=float, default=0.3, help="seconds between requests")
    b.add_argument("--user-agent", default=DEFAULT_UA)
    b.set_defaults(fn=build)
    r = sub.add_parser("run", help="OCR the pages")
    r.add_argument("--data", default=DEFAULT_OUT)
    r.add_argument("--out", required=True)
    r.add_argument("--config", default="{}", help="JSON of Config options, e.g. '{\"det_model\": \"small\"}'")
    r.set_defaults(fn=run)
    s = sub.add_parser("score", help="per-book CER of one or more runs")
    s.add_argument("preds", nargs="+", help="NAME=predictions.jsonl")
    s.add_argument("--data", default=DEFAULT_OUT)
    s.add_argument("--ref", default="", help="NAME of the run the others are compared with")
    s.add_argument("--json", default="")
    s.set_defaults(fn=score)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
