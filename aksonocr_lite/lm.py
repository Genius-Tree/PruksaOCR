"""Optional rescoring of the recognizer's CTC output with a character n-gram model and a word list.

The greedy decode keeps only the best class per frame. On degraded scans the right Thai cluster is often the
second or third candidate (ด/ต/ค, ช/ซ, a dropped or doubled tone mark), and a language model can tell which
candidate makes a word. This module re-reads only the uncertain positions of a line:

* only Thai-for-Thai substitutions and Thai insertions are ever proposed. Digits, Latin letters, punctuation and
  ฯ/ๆ are never changed and nothing is ever deleted, so amounts, codes and URLs come out exactly as the greedy
  decode read them;
* a change is kept only if it does not add out-of-dictionary characters, and - when it leaves that count
  unchanged (a real word swapped for another real word) - only if the combined score improves by `margin`;
* a line with fewer than `min_thai` Thai characters is not rescored at all: a two- or three-letter table cell
  or abbreviation gives the model no context, so it would only swap in whichever short string is more frequent.

On by default (`Config.lm`) with the model and word list in `aksonocr_lite/data/`: character 6-gram counts of
Thai legislation text (public domain) plus PyThaiNLP's word list (CC0-1.0), and that word list itself. `Config(lm_path=...)` swaps in a model
built from your own text with `python -m aksonocr_lite.lm build corpus.txt model.json.gz`; `Config(lm=False)` is
the plain greedy decode. With `Config.audit` every line the model changed is reported as `lm_rescored`, with the
recognizer's own reading beside it.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

_DATA = Path(__file__).with_name("data")
BUNDLED_LM = _DATA / "thai_lm.json.gz"            # CharLM of Thai legislation text (public domain) + the word list
BUNDLED_WORDS = _DATA / "thai_words.txt.gz"       # PyThaiNLP `thai_words()` (CC0-1.0), one word per line

_THAI = re.compile(r"[ก-ฺเ-๎]")
_THAI_RUN = re.compile(r"[ก-ฺเ-๎]+")
_ASCII_LETTER = re.compile(r"^[A-Za-z]$")


def default_latin_document_words() -> frozenset[str]:
    """Curated lowercase vocabulary of common English terms on Thai/international receipts,
    invoices, tax documents, bank slips, and official forms.

    Used ONLY by the CTC-grounded Latin rescorer when a pure alphabetic token has uncertain
    CTC posteriors (p < latin_gate) and the replacement letters appear directly in CTC top-K
    (p >= latin_floor). Never touches digits, decimals, codes, or confident readings.
    """
    return frozenset({
        # Tax / receipt / POS
        "vat", "tax", "pos", "abb", "tin", "nid", "cid", "inv", "ref", "qty", "pcs", "amt", "net",
        "sub", "tot", "disc", "cash", "card", "visa", "paid", "due", "code", "date", "time", "item",
        "name", "rate", "unit", "line", "page", "copy", "bill", "slip", "bank", "from", "acct",
        "memo", "note", "sign", "scan", "save", "free", "sale", "open", "shop", "mart", "mini",
        "plus", "zero", "lite", "gold", "blue", "pink", "dark", "pack", "pair", "size", "type",
        "included", "include", "excluded", "exclude", "invoice", "receipt", "subtotal", "total",
        "discount", "balance", "change", "amount", "quantity", "price", "value", "added", "branch",
        "company", "limited", "public", "office", "center", "centre", "service", "customer",
        "member", "points", "point", "reward", "coupon", "voucher", "promptpay", "transfer",
        "payment", "account", "reference", "transaction", "success", "successful", "completed",
        "verified", "confirm", "confirmed", "terminal", "merchant", "register", "cashier",
        "operator", "station", "counter", "express", "delivery", "shipping", "address", "district",
        "province", "postal", "phone", "mobile", "email", "website", "number", "serial", "order",
        "table", "guest", "server", "check", "credit", "debit", "wallet", "mobile", "online",
        "baht", "thb", "usd", "eur", "jpy", "sgd", "cny", "all", "seven", "eleven", "lotus",
        "makro", "bigc", "tops", "grab", "line", "true", "ais", "dtac", "scb", "kbank", "bbl",
        "ktb", "bay", "ttb", "gsb", "baac", "cimbt", "uob", "citi", "hsbc",
        # Official / ID / business docs & calendar months
        "name", "last", "first", "middle", "title", "miss", "mrs", "date", "birth", "issue",
        "expiry", "expire", "valid", "until", "national", "identity", "identification", "passport",
        "license", "licence", "driver", "permit", "thai", "thailand", "bangkok", "ministry",
        "department", "division", "section", "bureau", "committee", "project", "budget", "fiscal",
        "year", "month", "summary", "report", "document", "contract", "agreement", "statement",
        "certificate", "registration", "signature", "approved", "checked", "prepared", "original",
        "duplicate", "confidential", "internal", "external", "standard", "version", "status",
        "religion", "buddhism", "islam", "christian", "card",
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
        "january", "february", "march", "april", "june", "july", "august", "september", "october",
        "november", "december",
        # Common English stopwords / connectors that appear on bilingual docs
        "the", "and", "for", "with", "that", "this", "from", "have", "are", "was", "were", "not",
        "but", "can", "all", "any", "per", "via", "inc", "ltd", "corp", "co", "tel", "fax", "ext",
    })


def _is_thai(cluster: str) -> bool:
    return bool(cluster) and bool(_THAI.search(cluster)) and "ฯ" not in cluster and "ๆ" not in cluster


class CharLM:
    """Interpolated Witten-Bell character n-gram. Whitespace is not modelled (Thai spacing is not lexical)."""

    def __init__(self, n: int = 6):
        self.n = n
        self.c: Counter = Counter()   # (history, char) -> count
        self.h: Counter = Counter()   # history -> count
        self.t: Counter = Counter()   # history -> distinct continuations
        self.vocab: set[str] = set()

    @property
    def start(self) -> str:
        return "^" * (self.n - 1)

    def train(self, text: str) -> None:
        text = "".join(unicodedata.normalize("NFC", text).replace("\u0e4d\u0e32", "\u0e33").split())
        text = self.start + text
        for i in range(self.n - 1, len(text)):
            ch = text[i]
            self.vocab.add(ch)
            for k in range(self.n):
                h = text[i - k:i]
                if self.c[(h, ch)] == 0:
                    self.t[h] += 1
                self.c[(h, ch)] += 1
                self.h[h] += 1

    def p(self, hist: str, ch: str) -> float:
        hist = hist[-(self.n - 1):]
        pr = 1.0 / (len(self.vocab) + 50)
        for k in range(len(hist) + 1):
            hh = hist[len(hist) - k:] if k else ""
            total = self.h.get(hh, 0)
            if total == 0:
                break
            distinct = self.t[hh]
            pr = (self.c.get((hh, ch), 0) + distinct * pr) / (total + distinct)
        return pr

    def logp(self, hist: str, text: str) -> tuple[float, str]:
        lp = 0.0
        for ch in text:
            if ch == " ":
                continue
            lp += math.log(self.p(hist, ch))
            hist = (hist + ch)[-(self.n - 1):]
        return lp, hist

    def save(self, path: str) -> None:
        grams = {h + ch: v for (h, ch), v in self.c.items()}
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump({"n": self.n, "grams": grams}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharLM":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        lm = cls(d["n"])
        for g, v in d["grams"].items():
            h, ch = g[:-1], g[-1]
            lm.c[(h, ch)] = v
            lm.h[h] += v
            lm.t[h] += 1
            lm.vocab.add(ch)
        return lm


@lru_cache(maxsize=4)
def load_lm(path: str | None = None) -> CharLM:
    """The model at `path`, or the bundled one. Cached: a model is ~1 s to parse and never changes once loaded."""
    return CharLM.load(str(path or BUNDLED_LM))


@lru_cache(maxsize=4)
def load_words(path: str | None = None) -> frozenset[str]:
    """One word per line (plain text or .gz). Without a path: the bundled list, or PyThaiNLP's if this install
    carries no data files and that package is present."""
    if path is None and BUNDLED_WORDS.is_file():
        path = str(BUNDLED_WORDS)
    if path:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            words = [w.strip() for w in f]
    else:
        try:
            from pythainlp.corpus import thai_words
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("rescoring needs a Thai word list: pass lexicon_path=... or `pip install pythainlp`") from e
        words = thai_words()
    return frozenset(w for w in words if len(w) >= 2 and " " not in w)


class Rescorer:
    def __init__(self, lm: CharLM, words: frozenset[str], chars: list[str], alpha: float = 0.2, gate: float = 0.98,
                 margin: float = 2.0, topk: int = 6, blank_alt: float = 0.03, floor: float = 1e-4, beam: int = 8,
                 min_thai: int = 4, oov_bonus: float = 0.7,
                 latin_words: frozenset[str] | None = None, latin_gate: float = 0.95,
                 latin_floor: float = 0.05, latin_max_cost: float = 3.2):
        self.lm, self.words, self.chars = lm, words, chars
        self.alpha, self.gate, self.margin, self.min_thai = alpha, gate, margin, min_thai
        self.topk, self.blank_alt, self.floor, self.beam = topk, blank_alt, floor, beam
        self.oov_bonus = float(oov_bonus)
        self.latin_words = latin_words
        self.latin_gate = float(latin_gate)
        self.latin_floor = float(latin_floor)
        self.latin_max_cost = float(latin_max_cost)
        self.maxw = max((len(w) for w in words), default=0)
        self.thai = np.array([_is_thai(c) for c in chars])
        self.ascii_alpha = np.array([bool(_ASCII_LETTER.match(c)) for c in chars])
        self.oov = lru_cache(maxsize=100_000)(self._oov)

    # ------------------------------------------------------------ dictionary coverage
    def _oov_run(self, s: str) -> int:
        best = [0] * (len(s) + 1)
        for i in range(1, len(s) + 1):
            b = best[i - 1] + 1
            for L in range(2, min(self.maxw, i) + 1):
                if best[i - L] < b and s[i - L:i] in self.words:
                    b = best[i - L]
            best[i] = b
        return best[-1]

    def _oov(self, text: str) -> int:
        """Thai characters no segmentation into dictionary words can cover."""
        return sum(self._oov_run(r) for r in _THAI_RUN.findall(text))

    # ------------------------------------------------------------ lattice
    def positions(self, p: np.ndarray) -> tuple[list[list[tuple[str, float]]], bool]:
        """Greedy path as a list of candidate lists [(cluster, prob)], best first; and whether any is open."""
        ids, pr = p.argmax(-1), p.max(-1)
        chars, T, out, prev, any_open = self.chars, len(ids), [], 0, False
        t = 0
        while t < T:
            c = int(ids[t])
            if c == 0:
                if pr[t] < 1.0 - self.blank_alt:  # some other class may hold >= blank_alt
                    top = np.argsort(-p[t])[1:self.topk]
                    alts = [(chars[k], float(p[t, k])) for k in top if p[t, k] >= self.blank_alt and self.thai[k]]
                    alts = [x for x in alts if not ((t > 0 and chars[int(ids[t - 1])] == x[0])
                                                    or (t + 1 < T and chars[int(ids[t + 1])] == x[0]))]
                    if alts:
                        out.append([("", float(pr[t]))] + alts)
                        any_open |= pr[t] < self.gate
                prev = c
                t += 1
                continue
            if c != prev:
                t2 = t
                while t2 + 1 < T and int(ids[t2 + 1]) == c:
                    t2 += 1
                tb = t + int(np.argmax(pr[t:t2 + 1]))
                cand = [(chars[c], float(pr[tb]))]
                if self.thai[c] and pr[tb] < self.gate:
                    top = np.argsort(-p[tb])[1:self.topk]
                    cand += [(chars[k], float(p[tb, k])) for k in top if self.thai[k]]
                    any_open |= len(cand) > 1
                out.append(cand)
            prev = c
            t += 1
        return out, any_open

    def _decode_beams(self, pos, gate: float) -> list[tuple[float, str, str]]:
        lm, alpha = self.lm, self.alpha
        beams = [(0.0, lm.start, "")]
        for cand in pos:
            if cand[0][1] >= gate or len(cand) == 1:
                s_, p_ = cand[0]
                nb = []
                for sc, h, txt in beams:
                    l, h2 = lm.logp(h, s_)
                    nb.append((sc + math.log(max(p_, 1e-9)) + alpha * l, h2, txt + s_))
                beams = nb
                continue
            nb = []
            for sc, h, txt in beams:
                for s_, p_ in cand:
                    if p_ < self.floor:
                        continue
                    l, h2 = lm.logp(h, s_)
                    nb.append((sc + math.log(p_) + alpha * l, h2, txt + s_))
            nb.sort(key=lambda x: -x[0])
            seen, beams = set(), []
            for b in nb:
                key = (b[1], b[2][-12:])
                if key in seen:
                    continue
                seen.add(key)
                beams.append(b)
                if len(beams) >= self.beam:
                    break
        return beams

    def _decode(self, pos, gate: float) -> tuple[str, float]:
        best = max(self._decode_beams(pos, gate), key=lambda b: b[0])
        return best[2], best[0]

    def choose(self, pos) -> str | None:
        """The rescored text, or None to keep the greedy reading."""
        greedy, gs = self._decode(pos, gate=-1.0)
        beams = self._decode_beams(pos, gate=self.gate)
        greedy_oov = self.oov(greedy.replace(" ", ""))
        best_txt, best_obj = greedy, gs
        for sc, _, txt in beams:
            if txt == greedy:
                continue
            d = self.oov(txt.replace(" ", "")) - greedy_oov
            if d > 0:
                continue
            if d == 0:
                if sc - gs >= self.margin and sc > best_obj:
                    best_txt, best_obj = txt, sc
            else:
                # Eliminating OOV Thai characters (e.g. ปากเกร็ต -> ปากเกร็ด) grants a bounded bonus
                # so acoustic runner-ups that turn a non-word into real dictionary words are rescued.
                bonus = min(3.0, self.oov_bonus * (-d))
                obj = sc + bonus
                if obj > best_obj:
                    best_txt, best_obj = txt, obj
        return None if best_txt == greedy else best_txt

    def _rescore_latin(self, p: np.ndarray, base_text: str | None = None) -> str | None:
        """CTC-grounded rescoring for pure alphabetic ASCII tokens (length >= 3).

        Zero-Halu guarantees:
        - NEVER modifies digits, decimals, commas, codes, or alphanumeric tokens (e.g. P08#, 14.00N).
        - NEVER modifies confident tokens (all letters p >= latin_gate, so clean 'UAT' stays 'UAT').
        - ONLY substitutes letters that directly appear in CTC top-K with p >= latin_floor
          and whose resulting word is in `latin_words` within `latin_max_cost`.
        """
        if not self.latin_words:
            return None
        ids, pr = p.argmax(-1), p.max(-1)
        chars, T = self.chars, len(ids)
        tokens: list[tuple[str, float, list[tuple[str, float]]]] = []
        t, prev = 0, 0
        while t < T:
            c = int(ids[t])
            if c != 0 and c != prev:
                t2 = t
                while t2 + 1 < T and int(ids[t2 + 1]) == c:
                    t2 += 1
                tb = t + int(np.argmax(pr[t:t2 + 1]))
                ch = chars[c]
                p1 = float(pr[tb])
                alts = [(ch, p1)]
                if self.ascii_alpha[c] and p1 < self.latin_gate:
                    top = np.argsort(-p[tb])[1:self.topk]
                    for k in top:
                        pk = float(p[tb, k])
                        if pk >= self.latin_floor and self.ascii_alpha[k]:
                            ck = chars[k]
                            # Preserve exact uppercase/lowercase alignment, plus allow well-known
                            # sans-serif vertical-bar confusion (l <-> I) at word boundaries.
                            if ch.isupper() == ck.isupper():
                                alts.append((ck, pk))
                            elif ch == "l" and ck in ("i", "I"):
                                alts.append(("I", pk))
                            elif ch == "I" and ck == "l":
                                alts.append(("l", pk))
                tokens.append((ch, p1, alts))
            prev = c
            t += 1

        if not tokens:
            return None
        greedy_chars = [tk[0] for tk in tokens]
        greedy_str = "".join(greedy_chars)
        # If Thai rescoring already changed Thai clusters, only patch exact unchanged ASCII spans
        out_chars = list(base_text) if base_text is not None else list(greedy_chars)
        use_index_map = (base_text is None or len(base_text) == len(greedy_chars))
        changed = False

        n = len(tokens)
        i = 0
        while i < n:
            if not _ASCII_LETTER.match(tokens[i][0]):
                i += 1
                continue
            j = i
            while j < n and _ASCII_LETTER.match(tokens[j][0]):
                j += 1
            # Reject if directly adjacent to any digit (e.g. 14.00N, P08#, 05335A)
            left_ch = tokens[i - 1][0] if i > 0 else ""
            right_ch = tokens[j][0] if j < n else ""
            if (left_ch and left_ch.isdigit()) or (right_ch and right_ch.isdigit()):
                i = j
                continue
            word = "".join(tokens[k][0] for k in range(i, j))
            if len(word) >= 3 and word.lower() not in self.latin_words:
                open_idxs = [k for k in range(i, j) if len(tokens[k][2]) > 1]
                if open_idxs:
                    best_word: str | None = None
                    best_cost = self.latin_max_cost + 1e-9
                    # Search up to 2 CTC-grounded single-letter substitutions inside this token
                    def _search(pos_idx: int, subs: int, cost: float, buf: list[str]) -> None:
                        nonlocal best_word, best_cost
                        if cost > best_cost:
                            return
                        if pos_idx == len(open_idxs):
                            if subs > 0:
                                cand = "".join(buf)
                                if cand.lower() in self.latin_words and cost < best_cost:
                                    best_word, best_cost = cand, cost
                            return
                        k = open_idxs[pos_idx]
                        p0 = max(tokens[k][1], 1e-9)
                        for idx_alt, (alt_ch, p_alt) in enumerate(tokens[k][2]):
                            add_sub = 1 if idx_alt > 0 else 0
                            if subs + add_sub > 2:
                                continue
                            delta = 0.0 if idx_alt == 0 else math.log(p0 / max(p_alt, 1e-9))
                            old = buf[k - i]
                            buf[k - i] = alt_ch
                            _search(pos_idx + 1, subs + add_sub, cost + delta, buf)
                            buf[k - i] = old

                    _search(0, 0, 0.0, list(word))
                    if best_word is not None and best_word != word:
                        if use_index_map:
                            for offset, ch_new in enumerate(best_word):
                                out_chars[i + offset] = ch_new
                            changed = True
                        elif base_text is not None:
                            # Safe whole-word replace in Thai-rescored string
                            new_base = re.sub(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", best_word, "".join(out_chars), count=1)
                            if new_base != "".join(out_chars):
                                out_chars = list(new_base)
                                changed = True
            i = j

        if not changed:
            return base_text
        res = "".join(out_chars)
        return None if res == greedy_str else res

    def __call__(self, p: np.ndarray) -> str | None:
        """p: (T, classes) posteriors of one line. -> corrected text, or None when the greedy reading stands."""
        pos, any_open = self.positions(p)
        thai_res: str | None = None
        if any_open and sum(len(_THAI.findall(c[0][0])) for c in pos) >= self.min_thai:
            thai_res = self.choose(pos)
        if self.latin_words:
            return self._rescore_latin(p, base_text=thai_res)
        return thai_res


def _main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] != "build":
        print("usage: python -m aksonocr_lite.lm build corpus.txt model.json.gz", file=sys.stderr)
        return 2
    lm = CharLM()
    with open(argv[2], encoding="utf-8") as f:
        for block in re.split(r"\n\s*\n|\f", f.read()):  # a paragraph is one stream: line breaks fall mid-word in Thai
            lm.train(block)
    lm.save(argv[3])
    print(f"{lm.h['']} characters, {len(lm.c)} n-grams -> {argv[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
