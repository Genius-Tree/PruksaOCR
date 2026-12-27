"""What the website keeps: counts of its use, and the pages visitors let it keep to improve the reading.

Nothing is kept unless the server names a folder in PRUKSAOCR_DATA_DIR:

    stats.jsonl                     one line for a visit or a page read; no text, file name or address of a visitor
    contributed/<day>/<id>.jpg      the page as it was read: no file name, and no place or camera from the photo
    contributed/<day>/<id>.json     what was read on it

`python site_data.py [days]` prints the counts of the last days (30 when not given).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import sys
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA_DIR = os.getenv("PRUKSAOCR_DATA_DIR", "").strip()
BANGKOK = timezone(timedelta(hours=7))
NEVER_KEPT = {"thai_id_card", "mobile_card"}   # doc_type of the router: ID cards, licences, passports. Whatever the box says
MIN_FREE_BYTES = 20 * 1024**3           # pages are no longer kept when the disk has less than this left

_LOCK = threading.Lock()
_SALT = ("", b"")                       # (day, random bytes): only in memory, so a visitor cannot be found again later


def enabled() -> bool:
    return bool(DATA_DIR)


def _append(record: dict) -> None:
    """Add a line to the statistics. A full or read-only disk must not stop a page from being read."""
    if not enabled():
        return
    line = json.dumps({"at": datetime.now(BANGKOK).isoformat(timespec="seconds"), **record}, ensure_ascii=False)
    try:
        with _LOCK:
            Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
            with open(Path(DATA_DIR) / "stats.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except OSError as exc:
        print(f"site_data: statistics not written: {exc}", file=sys.stderr)


def count_visit(address: str, browser: str) -> None:
    """Count a visit. The visitor becomes a code that holds for one day and cannot be turned back into an address."""
    global _SALT
    today = datetime.now(BANGKOK).date().isoformat()
    with _LOCK:
        if _SALT[0] != today:
            _SALT = today, secrets.token_bytes(16)
        salt = _SALT[1]
    _append({"event": "visit", "visitor": hashlib.sha256(salt + f"{address}\n{browser}".encode()).hexdigest()[:12]})


def count_read(source: str, seconds: float, *, reading: dict | None = None, contributed: bool = False,
               engine: str = "", error: str = "") -> None:
    """Count a page read, or one that failed. `reading` is the JSON the site shows, of which only counts are taken."""
    record = {"event": "read", "source": source, "engine": engine, "seconds": round(seconds, 2), "contributed": contributed}
    if error:
        record["error"] = error
    if reading:
        audit = reading.get("audit_summary") or {}
        record.update(
            doc_type=(reading.get("document_classification") or {}).get("doc_type", ""),
            engine_used=(reading.get("hybrid_routing") or {}).get("engine_used", ""),
            width=reading.get("width"), height=reading.get("height"), lines=len(reading.get("lines") or []),
            flagged=audit.get("flagged_lines"),
        )
    _append(record)


def keep_page(jpeg: bytes, reading: dict) -> bool:
    """Keep a page a visitor contributed with what was read on it. The same page read again takes the place of the first."""
    if not enabled() or (reading.get("document_classification") or {}).get("doc_type") in NEVER_KEPT:
        return False
    page_id = hashlib.sha256(jpeg).hexdigest()[:16]
    try:
        root = Path(DATA_DIR) / "contributed"
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < MIN_FREE_BYTES:
            print("site_data: page not kept, the disk is nearly full", file=sys.stderr)
            return False
        with _LOCK:
            before = next(root.glob(f"*/{page_id}.jpg"), None)
            folder = before.parent if before else root / datetime.now(BANGKOK).date().isoformat()
            folder.mkdir(exist_ok=True)
            (folder / f"{page_id}.jpg").write_bytes(jpeg)
            (folder / f"{page_id}.json").write_text(json.dumps(reading, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        print(f"site_data: page not kept: {exc}", file=sys.stderr)
        return False
    return True


def clear_old_uploads(folder: str | Path, before: float) -> int:
    """Delete the temporary files an earlier run of the site left behind: Gradio only knows those of its own run."""
    gone = 0
    for path in Path(folder).rglob("*"):
        try:
            if path.is_file() and max(path.stat().st_mtime, path.stat().st_ctime) < before:
                path.unlink()
                gone += 1
        except OSError:
            continue
    return gone


def summary(days: int = 30) -> str:
    """The counts of the last days as text."""
    path = Path(DATA_DIR) / "stats.jsonl"
    if not enabled() or not path.is_file():
        return "ยังไม่มีสถิติ (ดูว่าตั้ง PRUKSAOCR_DATA_DIR แล้วหรือยัง)"
    first = (datetime.now(BANGKOK).date() - timedelta(days=days - 1)).isoformat()
    per_day: dict[str, Counter] = {}
    visitors: dict[str, set] = {}
    kinds: dict[str, Counter] = {"doc_type": Counter(), "source": Counter(), "engine": Counter(), "error": Counter()}
    seconds = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:              # a line cut short when the server went down
            continue
        day = r["at"][:10]
        if day < first:
            continue
        n = per_day.setdefault(day, Counter())
        n[r["event"]] += 1
        if r["event"] == "visit":
            visitors.setdefault(day, set()).add(r["visitor"])
            continue
        n["contributed"] += bool(r.get("contributed"))
        n["error"] += bool(r.get("error"))
        if not r.get("error"):
            seconds.append(r["seconds"])
        for key, counter in kinds.items():
            if r.get(key):
                counter[r[key]] += 1
    out = [f"{'day':<12}{'visits':>8}{'visitors':>10}{'pages':>8}{'kept':>8}{'failed':>8}"]
    for day in sorted(per_day):
        n = per_day[day]
        out.append(f"{day:<12}{n['visit']:>8}{len(visitors.get(day, ())):>10}{n['read']:>8}{n['contributed']:>8}{n['error']:>8}")
    if seconds:
        out.append(f"\nseconds per page: median {sorted(seconds)[len(seconds) // 2]:.1f}, longest {max(seconds):.1f}")
    out += [f"{key}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()) for key, c in kinds.items() if c]
    kept = list((Path(DATA_DIR) / "contributed").glob("*/*.jpg"))
    out.append(f"contributed pages on disk: {len(kept)} ({sum(p.stat().st_size for p in kept) / 1e6:.1f} MB)")
    return "\n".join(out)


if __name__ == "__main__":
    print(summary(int(sys.argv[1]) if len(sys.argv) > 1 else 30))
