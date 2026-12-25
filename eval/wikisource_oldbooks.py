"""Old printed Thai books from Thai Wikisource as a development set. Evaluation only.

Thai Wikisource pairs page scans of out-of-copyright books with transcriptions that two volunteers have checked
("validated", quality level 4). That is the one open source of old Thai print with reliable text, and old books are
where this pipeline trails most on OpenThaiOCR-Bench-v1.

The transcriptions are CC-BY-SA-4.0. The pages of this set are used to measure, never to train
(docs/training-data-manifest.md).
The benchmark's own `old_books` set is 61 of these pages; every book it drew from is left out here, so this set can
be used freely during development while the benchmark stays the final test.

    python -m eval.wikisource_oldbooks build                      # fetch ~300 pages into .cache/wikisource_oldbooks
    python -m eval.wikisource_oldbooks run --out base.jsonl       # OCR them with the default pipeline
    python -m eval.wikisource_oldbooks run --out small.jsonl --config '{"det_model": "small"}'
    python -m eval.wikisource_oldbooks score base=base.jsonl small=small.jsonl --ref base

Nothing fetched is committed: `.cache/` is git-ignored. Scores use a simple normalizer defined here, not the
leaderboard's, so they compare runs on this set with each other and are not leaderboard numbers.

Two things keep the absolute numbers high and are the same for every run: a scan is never wider than its source
file, so some books arrive at about 500 px; and a running head is rendered in the order its template lists the
parts (left, right, centre), which is not always the order they are printed in.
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
import urllib.error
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
    s = re.sub(r"(?i)</t[dh]>", " ", s)            # cells of a running head (volume | title | page) stay apart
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


_SEP = "@@PAGESEP{}@@"
_SEP_RE = re.compile(r"@@PAGESEP(\d+)@@")


def join_for_batch_render(wikitexts: list[str]) -> str:
    """Several pages in one parser call, each preceded by a marker paragraph that survives rendering."""
    return "\n\n".join(f"{_SEP.format(i)}\n\n{w}" for i, w in enumerate(wikitexts))


def split_batch_text(text: str, n: int) -> list[str] | None:
    """Undo join_for_batch_render on the rendered plain text. None when a marker went missing or out of order,
    which happens when one page leaves a table or a tag open: the caller then renders that batch page by page."""
    parts = _SEP_RE.split(text)
    marks = parts[1::2]
    if marks != [str(i) for i in range(n)] or parts[0].strip():
        return None
    return [seg.strip() for seg in parts[2::2]]


def page_thumb_url(sample_url: str, sample_page: int, page: int) -> str:
    """Scan URL of another page of the same file, from one URL the API returned (…/page64-1280px-Name.djvu.jpg)."""
    out, n = re.subn(rf"/page{sample_page}-(\d+px-)", rf"/page{page}-\1", sample_url.split("?")[0])
    if n != 1:
        raise ValueError(f"unexpected thumbnail URL: {sample_url}")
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


def shared_text(reference: str, output: str, n: int = 4) -> float:
    """Share of the reference's character n-grams that also occur in the output. A badly read page of the right
    text still shares most of them; a page whose reference is a translation of the scan, or belongs to another
    scan, shares almost none."""
    g, o = norm(reference), norm(output)
    grams = {g[i:i + n] for i in range(len(g) - n + 1)}
    return len(grams & {o[i:i + n] for i in range(len(o) - n + 1)}) / len(grams) if grams else 0.0


UNRELATED_BELOW = 0.2   # the pages seen so far fall at 0.05 or less (translations) or at 0.4 and above (real pages)

# Spellings that old print uses and today's does not: (as printed, today's form or None).
OLD_SPELLINGS = (("เปน", "เป็น"), ("ฃ", None))


def old_spelling_kept(pages: list[dict], runs: dict[str, dict[str, str]], forms=OLD_SPELLINGS) -> dict:
    """On the pages whose reference prints an old spelling: how often the reference and each run write the old form
    and how often today's. A reader that turns เปน into เป็น produces text that looks right and is not what the page
    says, and CER hardly notices, because the same reader may fix more characters elsewhere than it rewrites here."""
    out = {}
    for old, modern in forms:
        sel = [p for p in pages if old in norm(p["reference"])]
        texts = {"reference": [norm(p["reference"]) for p in sel]}
        texts.update({name: [norm(preds.get(p["id"], "")) for p in sel] for name, preds in runs.items()})
        out[old] = {"modern": modern, "pages": len(sel),
                    "counts": {name: {"old": sum(t.count(old) for t in ts), "modern": sum(t.count(modern) for t in ts) if modern else None}
                               for name, ts in texts.items()}}
    return out


def score_runs(pages: list[dict], runs: dict[str, dict[str, str]], ref: str | None = None, n_boot: int = 2000, seed: int = 7) -> dict:
    """Per-book and overall CER for each run. The headline is the mean over books, so one long book cannot carry
    the result. With `ref`, also the paired difference to that run with a bootstrap interval over books.

    A page whose reference shares almost no text with any run's output is not a transcription of its scan (Thai
    Wikisource also hosts Thai translations set beside a foreign-language scan). Such pages are left out and listed
    under "unrelated". A page that some run did not produce at all is kept: that is a lost page, not a bad pair."""
    unrelated = [p["id"] for p in pages
                 if any(preds.get(p["id"]) for preds in runs.values())
                 and all(shared_text(p["reference"], preds.get(p["id"], "")) < UNRELATED_BELOW for preds in runs.values() if preds.get(p["id"]))]
    pages = [p for p in pages if p["id"] not in set(unrelated)]
    per_page = {name: {p["id"]: page_cer(p["reference"], preds.get(p["id"], "")) for p in pages} for name, preds in runs.items()}
    books = sorted({p["book"] for p in pages})
    ids_of = {b: [p["id"] for p in pages if p["book"] == b] for b in books}
    report: dict = {"pages": len(pages), "books": len(books), "unrelated": unrelated, "runs": {}}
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
    report["old_spelling"] = old_spelling_kept(pages, runs)
    return report


# ---------------------------------------------------------------- network
class Wiki:
    """Serial, paced access. The API throttles anonymous bursts with HTTP 429, so requests are spaced out, batched
    where the API allows it, and a 429 is waited out (Retry-After when given) instead of retried at once."""

    def __init__(self, user_agent: str, pause: float):
        self.ua, self.pause = user_agent, pause

    def _open(self, req: urllib.request.Request, timeout: int) -> bytes:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503) or attempt == 5:
                    raise
                wait = int(e.headers.get("Retry-After") or 0) or 60 * (attempt + 1)
                print(f"  HTTP {e.code}: waiting {wait}s", flush=True)
                time.sleep(wait)
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(10 * (attempt + 1))
        raise RuntimeError("unreachable")

    def call(self, post: bool = False, **params) -> dict:
        params.update(format="json", formatversion="2")
        q = urllib.parse.urlencode(params)
        req = urllib.request.Request(API if post else f"{API}?{q}", data=q.encode() if post else None, headers={"User-Agent": self.ua})
        out = json.loads(self._open(req, 60))
        time.sleep(self.pause)
        return out

    def fetch(self, url: str) -> bytes:
        data = self._open(urllib.request.Request(url, headers={"User-Agent": self.ua}), 120)
        time.sleep(min(self.pause, 0.3))
        return data

    def category_pages(self, category: str) -> list[str]:
        titles, cont = [], {}
        while True:
            d = self.call(action="query", list="categorymembers", cmtitle=category, cmnamespace="250", cmlimit="500", **cont)
            titles += [m["title"] for m in d["query"]["categorymembers"]]
            if "continue" not in d:
                return titles
            cont = d["continue"]

    def wikitexts(self, titles: list[str]) -> dict[str, tuple[int, str]]:
        """title -> (page id, stored text), one request for the whole batch."""
        d = self.call(post=True, action="query", titles="|".join(titles), prop="revisions", rvprop="content", rvslots="main")
        return {pg["title"]: (pg["pageid"], pg["revisions"][0]["slots"]["main"]["content"])
                for pg in d["query"]["pages"] if "revisions" in pg}

    def render(self, wikitexts: list[str]) -> list[str]:
        """Plain text of each page, rendered by the wiki's own parser: one request when the batch splits cleanly."""
        if len(wikitexts) > 1:
            d = self.call(post=True, action="parse", text=join_for_batch_render(wikitexts), contentmodel="wikitext", prop="text", disablelimitreport="1")
            parts = split_batch_text(html_to_text(d["parse"]["text"]), len(wikitexts))
            if parts is not None:
                return parts
        return [html_to_text(self.call(post=True, action="parse", text=w, contentmodel="wikitext", prop="text", disablelimitreport="1")["parse"]["text"])
                for w in wikitexts]

    def scan(self, book: str, page: int, width: int) -> dict:
        ii = self.call(action="query", titles=f"File:{book}", prop="imageinfo", iiprop="url|size|extmetadata", iiurlwidth=str(width),
                       iiurlparam=f"page{page}-{width}px", iiextmetadatafilter="LicenseShortName")["query"]["pages"][0]
        return (ii.get("imageinfo") or [{}])[0]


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
    todo = [c for c in chosen if c[2] not in have]
    n_kept = len(have)
    scans: dict[str, tuple[dict, int]] = {}      # book -> (one imageinfo answer, the page it was asked for)
    with index.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), a.batch):
            if n_kept >= a.max_pages:
                break
            chunk = todo[start:start + a.batch]
            stored = wiki.wikitexts([t for _, _, t in chunk])
            rows = []
            for book, no, title in chunk:
                if title in stored:
                    head, body, foot = split_page_wikitext(stored[title][1])
                    wikitext = "\n\n".join(x for x in (head, body, foot) if x)
                    if wikitext:
                        rows.append((book, no, title, stored[title][0], wikitext))
            if not rows:
                continue
            for (book, no, title, pageid, _), reference in zip(rows, wiki.render([r[4] for r in rows])):
                if n_kept >= a.max_pages:
                    break
                if len(reference) < a.min_chars or thai_ratio(reference) < a.min_thai:
                    continue
                if book not in scans:
                    scans[book] = (wiki.scan(book, no, a.width), no)
                ii, asked = scans[book]
                if not ii.get("thumburl"):
                    continue
                try:
                    image = wiki.fetch(ii["thumburl"].split("?")[0] if no == asked else page_thumb_url(ii["thumburl"], asked, no))
                except (urllib.error.HTTPError, ValueError):   # this page is scaled differently: ask for it by name
                    one = wiki.scan(book, no, a.width)
                    if not one.get("thumburl"):
                        continue
                    image = wiki.fetch(one["thumburl"].split("?")[0])
                pid = f"ws{a.level}_{pageid}"
                (out / "images" / f"{pid}.jpg").write_bytes(image)
                row = {
                    "id": pid, "book": book, "page": no, "title": title, "quality": a.level, "reference": reference,
                    "image": f"images/{pid}.jpg",
                    "scan_licence": ((ii.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value"),
                    "text_licence": "CC-BY-SA-4.0 (Thai Wikisource contributors)",
                    "source_url": "https://th.wikisource.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n_kept += 1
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
    if rep["unrelated"]:
        print(f"  left out, reference is not a transcription of the scan: {len(rep['unrelated'])} pages")
    for name, r in rep["runs"].items():
        line = f"  {name:24} by book {r['cer_by_book_mean']:.4f}   by page {r['cer_by_page_mean']:.4f}   missing {r['missing']}"
        if "vs_ref" in r:
            v = r["vs_ref"]
            line += (f"   vs {v['ref']} {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
                     f"  books better {v['books_better']} / worse {v['books_worse']}")
        print(line)
    for form, r in rep["old_spelling"].items():
        if not r["pages"]:
            continue
        ref_n = r["counts"]["reference"]["old"]
        print(f"  old spelling {form}: printed {ref_n} times on {r['pages']} pages; written as printed"
              + (f" / as {r['modern']}" if r["modern"] else "") + ":")
        for name in rep["runs"]:
            c = r["counts"][name]
            print(f"    {name:22} {c['old']:5}" + (f" / {c['modern']}" if r["modern"] else ""))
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
    b.add_argument("--pause", type=float, default=1.5, help="seconds between API requests")
    b.add_argument("--batch", type=int, default=8, help="pages fetched and rendered per API request")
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
