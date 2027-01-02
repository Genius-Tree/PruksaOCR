"""Optional rescoring of the recognizer's CTC output with a character n-gram model and a word list.

The greedy decode keeps only the best class per frame. On degraded scans the right Thai cluster is often the
second or third candidate (ด/ต/ค, ช/ซ, a dropped or doubled tone mark), and a language model can tell which
candidate makes a word. This module re-reads only the uncertain positions of a line:

* plain Thai rescoring proposes only Thai-for-Thai substitutions and Thai insertions. Separate bounded
  CTC-grounded passes additionally handle uncertain Latin document words, Thai-context `Al -> AI`,
  double-dot/dropped-decimal currency punctuation, and directly attached `ๆ -> ฯ`, never deleting text or
  touching confident readings, codes, or URLs;
* a change is kept only if it does not add out-of-dictionary characters, and - when it leaves that count
  unchanged (a real word swapped for another real word) - only if the combined score improves by `margin`
  (reduced when consolidating multiple short dictionary words into fewer words, down to `min_word_margin`);
* a line with fewer than `min_thai` Thai characters is not rescored at all: a two- or three-letter table cell
  or abbreviation gives the model no context, so it would only swap in whichever short string is more frequent.

On by default (`Config.lm`) with the model and word list in `aksonocr_lite/data/`: character 6-gram counts of
Thai legislation text (public domain) plus PyThaiNLP's word list (CC0-1.0), and that word list itself. `Config(lm_path=...)` swaps in a model
built from your own text with `python -m aksonocr_lite.lm build corpus.txt model.npz`; `Config(lm=False)` is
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
from array import array
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

_DATA = Path(__file__).with_name("data")
BUNDLED_LM = _DATA / "thai_lm.npz"                # CharLM of Thai legislation text (public domain) + the word list
BUNDLED_WORDS = _DATA / "thai_words.txt.gz"       # PyThaiNLP `thai_words()` (CC0-1.0), one word per line

_THAI = re.compile(r"[ก-ฺเ-๎]")
_THAI_SCRIPT = re.compile(r"[ก-ฺเ-๎๐-๙]")
_THAI_RUN = re.compile(r"[ก-ฺเ-๎]+")
_ASCII_LETTER = re.compile(r"^[A-Za-z]$")
_ASCII_RUN = re.compile(r"[A-Za-z]+")
_DOUBLE_DOT_AMOUNT_RE = re.compile(r"(?<![0-9.,])(\d{1,3}(?:[,.]\d{3})+\.\d{2})(?![0-9.,])")
_DROPPED_DECIMAL_AMOUNT_RE = re.compile(r"(?<![0-9.,])(\d{1,3}(?:,\d{3})*,\d{5})(?![0-9.,])")
_CODE_PREFIX_RE = re.compile(r"(?:\b(?:ICS|ISO|TIS|IP|ver|version)\b|มอก\.?)", re.IGNORECASE)
# One to three Latin letters glued to a Thai one: no word is written that way ("IWศ" is เพศ misread)
MIXED_SCRIPT = re.compile(r"(?<=[ก-ฺเ-๎])[A-Za-z]{1,3}(?![A-Za-z])|(?<![A-Za-z])[A-Za-z]{1,3}(?=[ก-ฮเ-ไ])")
# Books printed before about 1940 have เปน for เป็น. Without it in the dictionary the mark was added where none is printed:
# wrong on 24 of the 28 lines where that happened, out of 1,800 lines of old books, and on no line of newer print.
_OLD_SPELLING = frozenset({"เปน"})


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
        "mon", "tue", "wed", "thu", "fri", "sat", "sun",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        # Everyday document words one letter away from a word above. Without them a correct reading with one
        # uncertain letter is "repaired" into its neighbour (Thu -> The, Doc -> Dec, Data -> Date, Day -> May).
        "doc", "docs", "data", "day", "days", "form", "mode", "male", "female", "sex", "age",
        "new", "now", "out", "has", "had", "ten", "sec", "min", "max",
        # Bilingual insurance/legal/form/instruction terms (balanced 1-letter neighbors: tear/wear/near;
        # intentionally omits "road" so OCR "Read" is never flipped to "Road").
        "insurance", "assistance", "services", "provided", "claim", "plain", "building",
        "authorized", "person", "director", "schedule", "coverage", "policy", "travel",
        "personal", "hospital", "medicine", "faculty", "internet", "international",
        "general", "tear", "wear", "near",
        # Common English stopwords / connectors that appear on bilingual docs
        "the", "and", "for", "with", "that", "this", "from", "have", "are", "was", "were", "not",
        "but", "can", "all", "any", "per", "via", "inc", "ltd", "corp", "co", "tel", "fax", "ext",
    })


def _is_thai(cluster: str) -> bool:
    return bool(cluster) and bool(_THAI.search(cluster)) and "ฯ" not in cluster and "ๆ" not in cluster


class CharLM:
    """Interpolated Witten-Bell character n-gram. Whitespace is not modelled (Thai spacing is not lexical).

    A model has two forms. While it is trained, the counts live in Counters (`c`, `h`, `t`). A model read from a
    file is *packed*: every n-gram is one integer (its characters as digits in base `len(chars) + 1`, first
    character most significant) in a sorted array searched by bisection, and the totals of each history are
    derived from those. The packed form returns the same probabilities bit for bit; the bundled model then loads
    in tens of milliseconds and takes ~30 MB, where a million tuple-keyed Counter entries take over a second and
    ~400 MB. A packed model is read-only.
    """

    def __init__(self, n: int = 6):
        self.n = n
        self.c: Counter = Counter()   # (history, char) -> count
        self.h: Counter = Counter()   # history -> count
        self.t: Counter = Counter()   # history -> distinct continuations
        self.vocab: set[str] = set()
        self._ids: dict[str, int] | None = None   # packed form: character -> digit (1-based; 0 is "no such char")

    @property
    def start(self) -> str:
        return "^" * (self.n - 1)

    @property
    def packed(self) -> bool:
        return self._ids is not None

    def __len__(self) -> int:
        """Number of n-grams (all orders)."""
        return len(self._gk) if self.packed else len(self.c)

    def train(self, text: str) -> None:
        if self.packed:
            raise RuntimeError("a model loaded from a file is read-only: train a new CharLM instead")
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
        if self._ids is not None:
            return self._p_packed(hist, ch)
        pr = 1.0 / (len(self.vocab) + 50)
        for k in range(len(hist) + 1):
            hh = hist[len(hist) - k:] if k else ""
            total = self.h.get(hh, 0)
            if total == 0:
                break
            distinct = self.t[hh]
            pr = (self.c.get((hh, ch), 0) + distinct * pr) / (total + distinct)
        return pr

    def _p_packed(self, hist: str, ch: str) -> float:
        """`p` on the packed arrays: the same interpolation, from the empty history up to the longest one seen."""
        ids, base = self._ids, self._base
        gk, gc, hk, ht, hd = self._gk, self._gc, self._hk, self._ht, self._hd
        ng, nh = len(gk), len(hk)
        pr = self._p0
        ci = ids.get(ch, 0)               # 0 never occurs in a key: an unseen character simply has count 0
        key, mult, n_hist = 0, 1, len(hist)
        for k in range(n_hist + 1):
            if k:
                hi = ids.get(hist[n_hist - k])
                if hi is None:
                    break                 # a history with a character the model never saw
                key += hi * mult
                mult *= base
            i = bisect_left(hk, key)
            if i == nh or hk[i] != key:
                break
            distinct = hd[i]
            g = key * base + ci
            j = bisect_left(gk, g)
            pr = ((gc[j] if j < ng and gk[j] == g else 0) + distinct * pr) / (ht[i] + distinct)
        return pr

    def logp(self, hist: str, text: str) -> tuple[float, str]:
        lp = 0.0
        for ch in text:
            if ch == " ":
                continue
            lp += math.log(self.p(hist, ch))
            hist = (hist + ch)[-(self.n - 1):]
        return lp, hist

    # ------------------------------------------------------------ packed form
    def _set_packed(self, chars: str, n_vocab: int, gk: np.ndarray, gc: np.ndarray) -> "CharLM":
        """Install the packed tables. `gk`: sorted int64 n-gram keys, `gc`: their counts."""
        base = len(chars) + 1
        if base ** self.n >= 2 ** 63:
            raise ValueError(f"{len(chars)} distinct characters at n={self.n} do not fit a 64-bit n-gram key")
        gk = np.ascontiguousarray(gk, dtype=np.int64)
        gc = np.ascontiguousarray(gc, dtype=np.int64)
        if len(gk):
            hk, first = np.unique(gk // base, return_index=True)       # an n-gram's history is its key without
            ht = np.add.reduceat(gc, first)                            # the last digit; gk is sorted, so are these
            hd = np.diff(np.append(first, len(gk)))
        else:
            hk = ht = hd = np.zeros(0, dtype=np.int64)
        self._base, self._chars, self._p0 = base, chars, 1.0 / (n_vocab + 50)
        self._n_vocab = int(n_vocab)
        self._gk, self._gc = array("q", gk.tobytes()), array("q", gc.tobytes())
        self._hk = array("q", np.ascontiguousarray(hk, dtype=np.int64).tobytes())
        self._ht = array("q", np.ascontiguousarray(ht, dtype=np.int64).tobytes())
        self._hd = array("q", np.ascontiguousarray(hd, dtype=np.int64).tobytes())
        self._ids = {ch: i + 1 for i, ch in enumerate(chars)}
        self.c, self.h, self.t, self.vocab = Counter(), Counter(), Counter(), set()
        return self

    def _tables(self) -> tuple[str, int, np.ndarray, np.ndarray]:
        """(characters, vocabulary size, sorted n-gram keys, counts) of this model, whichever form it is in."""
        if self.packed:
            return (self._chars, self._n_vocab, np.frombuffer(self._gk, dtype=np.int64),
                    np.frombuffer(self._gc, dtype=np.int64))
        chars = "".join(sorted({ch for (h, c) in self.c for ch in h + c}))
        base = len(chars) + 1
        if base ** self.n >= 2 ** 63:
            raise ValueError(f"{len(chars)} distinct characters at n={self.n} do not fit a 64-bit n-gram key")
        ids = {ch: i + 1 for i, ch in enumerate(chars)}
        keys = np.empty(len(self.c), dtype=np.int64)
        for j, (h, c) in enumerate(self.c):
            k = 0
            for ch in h:
                k = k * base + ids[ch]
            keys[j] = k * base + ids[c]
        counts = np.fromiter(self.c.values(), dtype=np.int64, count=len(self.c))
        order = np.argsort(keys, kind="stable")
        return chars, len(self.vocab), keys[order], counts[order]

    def pack(self) -> "CharLM":
        """Switch a trained model to the packed, read-only form (same probabilities, a fraction of the memory)."""
        if not self.packed:
            self._set_packed(*self._tables())
        return self

    def _grams(self) -> dict[str, int]:
        """n-gram string -> count, for the JSON form."""
        if not self.packed:
            return {h + ch: v for (h, ch), v in self.c.items()}
        chars, base, out = self._chars, self._base, {}
        for key, v in zip(self._gk, self._gc):
            g = []
            while key:
                key, d = divmod(key, base)
                g.append(chars[d - 1])
            out["".join(reversed(g))] = v
        return out

    def save(self, path: str) -> None:
        """`*.npz`: the packed tables (loads in milliseconds). Anything else: gzipped JSON of n-gram -> count."""
        if str(path).endswith(".npz"):
            chars, n_vocab, gk, gc = self._tables()
            small = gc.astype(np.uint32) if (len(gc) == 0 or int(gc.max()) < 2 ** 32) else gc
            with open(path, "wb") as f:
                np.savez_compressed(f, n=np.int64(self.n), chars=np.array(chars), vocab=np.int64(n_vocab),
                                    gk=gk, gc=small)
            return
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump({"n": self.n, "grams": self._grams()}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharLM":
        """Read a model written by `save` (either format, told apart by content) into the packed form."""
        with open(path, "rb") as f:
            magic = f.read(2)
        if magic == b"PK":
            with np.load(path, allow_pickle=False) as z:
                lm = cls(int(z["n"]))
                return lm._set_packed(str(z["chars"]), int(z["vocab"]), z["gk"], z["gc"])
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        lm = cls(d["n"])
        for g, v in d["grams"].items():
            h, ch = g[:-1], g[-1]
            lm.c[(h, ch)] = v
            lm.h[h] += v
            lm.t[h] += 1
            lm.vocab.add(ch)
        del d
        try:
            return lm.pack()
        except ValueError:      # too many distinct characters for a 64-bit key: keep the Counters
            return lm


def _file_key(path) -> tuple[str, int, int]:
    """Cache key of a file: a model rebuilt at the same path is read again."""
    st = Path(path).stat()
    return str(path), st.st_mtime_ns, st.st_size


@lru_cache(maxsize=4)
def _load_lm(path: str, _mtime_ns: int, _size: int) -> CharLM:
    return CharLM.load(path)


def load_lm(path: str | None = None) -> CharLM:
    """The model at `path`, or the bundled one. Cached per file (path, mtime, size)."""
    return _load_lm(*_file_key(path or BUNDLED_LM))


@lru_cache(maxsize=4)
def _load_words(path: str | None, _mtime_ns: int = 0, _size: int = 0) -> frozenset[str]:
    if path:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            words = [w.strip() for w in f]
    else:
        try:
            from pythainlp.corpus import thai_words
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("rescoring needs a Thai word list: pass lexicon_path=... or `pip install pythainlp`") from e
        words = thai_words()
    return frozenset(w for w in words if len(w) >= 2 and " " not in w)


def load_words(path: str | None = None) -> frozenset[str]:
    """One word per line (plain text or .gz). Without a path: the bundled list, or PyThaiNLP's if this install
    carries no data files and that package is present. Cached per file (path, mtime, size)."""
    if path is None and BUNDLED_WORDS.is_file():
        path = BUNDLED_WORDS
    return _load_words(*_file_key(path)) if path else _load_words(None)


def _non_thai_backoff_penalty(lm: CharLM, text: str) -> float:
    """Extra Witten-Bell backoff penalty incurred on non-Thai characters where `lm.p(hist, ch) < lm.p('', ch)`.

    Single abbreviation periods attached directly after a Thai character (e.g. `ผอ.`, `รศ.`, `ผศ.`)
    are lexical punctuation and are excluded so dictionary words (`ขอ.`, `รส.`, `ผล.`) cannot win."""
    h, pen, n = lm.start, 0.0, len(text)
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        if not _THAI_SCRIPT.match(ch):
            is_abbr_dot = (
                ch == "."
                and i > 0
                and bool(_THAI.match(text[i - 1]))
                and not (i + 1 < n and text[i + 1] == ".")
            )
            if not is_abbr_dot:
                p = lm.p(h, ch)
                u = lm.p("", ch)
                if p < u:
                    pen += math.log(u) - math.log(p)
        h = (h + ch)[-(lm.n - 1):]
    return pen


class Rescorer:
    def __init__(self, lm: CharLM, words: frozenset[str], chars: list[str], alpha: float = 0.2, gate: float = 0.98,
                 margin: float = 2.0, topk: int = 6, blank_alt: float = 0.03, floor: float = 1e-4, beam: int = 12,
                 min_thai: int = 4, oov_bonus: float = 0.7, word_margin_drop: float = 1.0,
                 min_word_margin: float = 0.2,
                 latin_words: frozenset[str] | None = None, latin_gate: float = 0.95,
                 latin_floor: float = 0.05, latin_max_cost: float = 3.2):
        old_pen = _OLD_SPELLING | {w.replace("เป็น", "เปน") for w in words if "เป็น" in w}
        self.lm, self.words, self.chars = lm, words | old_pen, chars
        self.alpha, self.gate, self.margin, self.min_thai = alpha, gate, margin, min_thai
        self.topk, self.blank_alt, self.floor, self.beam = topk, blank_alt, floor, beam
        self.oov_bonus = float(oov_bonus)
        self.word_margin_drop = float(word_margin_drop)
        self.min_word_margin = float(min_word_margin)
        self.latin_words = latin_words
        self.latin_gate = float(latin_gate)
        self.latin_floor = float(latin_floor)
        self.latin_max_cost = float(latin_max_cost)
        self.maxw = max((len(w) for w in self.words), default=0)
        self.thai = np.array([_is_thai(c) for c in chars])
        self.ascii_alpha = np.array([bool(_ASCII_LETTER.match(c)) for c in chars])
        # Single closure-based cache over (self.words, self.maxw): avoids redundant caches and `self` cycles.
        dict_words, max_len = self.words, self.maxw

        @lru_cache(maxsize=100_000)
        def _seg_run_cached(s: str) -> tuple[int, int]:
            n = len(s)
            dp_o = [0] * (n + 1)
            dp_w = [0] * (n + 1)
            for i in range(1, n + 1):
                bo, bw = dp_o[i - 1] + 1, dp_w[i - 1] + 1
                for L in range(2, min(max_len, i) + 1):
                    if s[i - L:i] in dict_words:
                        co, cw = dp_o[i - L], dp_w[i - L] + 1
                        if co < bo or (co == bo and cw < bw):
                            bo, bw = co, cw
                dp_o[i], dp_w[i] = bo, bw
            return dp_o[n], dp_w[n]

        self._seg_run = _seg_run_cached

    # ------------------------------------------------------------ dictionary coverage
    def seg(self, text: str) -> tuple[int, int]:
        oov, nw = 0, 0
        for run in _THAI_RUN.findall(text):
            ro, rw = self._seg_run(run)
            oov += ro
            nw += rw
        return oov, nw

    def oov(self, text: str) -> int:
        """Thai characters no segmentation into dictionary words can cover."""
        return self.seg(text)[0]

    def _oov(self, text: str) -> int:
        return self.seg(text)[0]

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
                key = b[2]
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
        greedy_compact = greedy.replace(" ", "")
        greedy_oov, greedy_w = self.seg(greedy) if greedy_compact == greedy else (self.oov(greedy_compact), self.seg(greedy)[1])
        use_backoff_guard = greedy_oov > 0 and any(ch != " " and not _THAI_SCRIPT.match(ch) for ch in greedy)
        g_pen = self.alpha * _non_thai_backoff_penalty(self.lm, greedy) if use_backoff_guard else 0.0
        best_txt, best_obj = greedy, gs
        for sc, _, txt in beams:
            if txt == greedy:
                continue
            cand_compact = txt.replace(" ", "")
            cand_oov, cand_w = self.seg(txt) if cand_compact == txt else (self.oov(cand_compact), self.seg(txt)[1])
            d = cand_oov - greedy_oov
            if d > 0:
                continue
            adj = (self.alpha * _non_thai_backoff_penalty(self.lm, txt) - g_pen) if use_backoff_guard else 0.0
            if d == 0:
                dw = cand_w - greedy_w
                req = self.margin if dw >= 0 else max(self.min_word_margin, self.margin - self.word_margin_drop * (-dw))
                obj = sc + adj
                if obj - gs >= req and obj > best_obj:
                    best_txt, best_obj = txt, obj
            else:
                # Eliminating OOV Thai characters (e.g. ปากเกร็ต -> ปากเกร็ด) grants a bounded bonus
                # so acoustic runner-ups that turn a non-word into real dictionary words are rescued.
                # Compensate Witten-Bell backoff below unigram on non-Thai chars (e.g. ขนาด 20X15).
                bonus = min(3.0, self.oov_bonus * (-d))
                obj = sc + adj + bonus
                if obj > best_obj:
                    best_txt, best_obj = txt, obj
        return None if best_txt == greedy else best_txt

    def unmix(self, p: np.ndarray, text: str, floor: float = 0.003, label: float = 0.6) -> str | None:
        """`IWศ` for `เพศ`: no word changes script halfway. Up to three Latin letters glued to Thai ones are read again as
        Thai letters the recognizer also saw there (probability `floor` or more), if that makes the whole run a word of the
        dictionary. After a whole Thai word the Latin letter is a label (`ปลาL`, `ตึกB`) and stays. Before a word or between
        two it goes only if it is less than `label` sure and the picture does not speak against the Thai letter too much
        (`latin_max_cost`). Returns the new text, or None."""
        if not MIXED_SCRIPT.search(text):
            return None
        ids, toks, t = p.argmax(-1), [], 0                       # toks: (cluster, first frame, last frame)
        while t < len(ids):
            e = t
            while e + 1 < len(ids) and ids[e + 1] == ids[t]:
                e += 1
            if ids[t]:
                toks.append((self.chars[int(ids[t])], t, e))
            t = e + 1
        out = [k[0] for k in toks]
        if "".join(out) != text:
            return None
        thai, letter = lambda c: bool(_THAI.search(c)), lambda c: bool(_THAI.search(c) or _ASCII_LETTER.match(c))
        changed, i = False, 0
        while i < len(toks):
            j = i
            while j < len(toks) and letter(out[j]):
                j += 1
            latin = [k for k in range(i, j) if not thai(out[k])]
            if latin and len(latin) <= 3 and len(latin) < j - i:
                rest = [w for w in _ASCII_RUN.split("".join(out[i:j])) if w]
                sure = [float(p[toks[k][1]:toks[k][2] + 1, ids[toks[k][1]]].max()) for k in latin]
                words = all(w in self.words for w in rest)
                if words and (latin[0] == j - len(latin) or max(sure) >= label):
                    i = j
                    continue
                beams: list[tuple[float, dict[int, str]]] = [(0.0, {})]
                for k in latin:
                    q = p[toks[k][1]:toks[k][2] + 1].max(0)
                    seen = [(math.log(float(q[z])), self.chars[z]) for z in np.argsort(-q)[:12] if q[z] >= floor and thai(self.chars[z])]
                    beams = [(s + v, {**m, k: c}) for s, m in beams for v, c in seen]
                for s, m in sorted(beams, key=lambda b: -b[0]):
                    if words and sum(map(math.log, sure)) - s > self.latin_max_cost:
                        break
                    if "".join(m.get(k, out[k]) for k in range(i, j)) in self.words:
                        for k, c in m.items():
                            out[k] = c
                        changed = True
                        break
            i = max(j, i + 1)
        return "".join(out) if changed else None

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
        if not (self.ascii_alpha[ids] & (pr < self.latin_gate)).any():
            return base_text      # no ASCII letter in doubt on any frame: nothing here can change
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
        # Where each token's letter goes in the output. Without Thai rescoring the output is the token list.
        # With it, the output is `base_text`: the Thai rescoring re-reads and inserts Thai clusters only, so the
        # ASCII letters are the same ones in the same order, and the k-th letter token is the k-th letter there.
        if base_text is None:
            out_chars = list(greedy_chars)
            slot = range(len(tokens))
        else:
            out_chars = list(base_text)
            letter_tokens = [k for k, tk in enumerate(tokens) if _ASCII_LETTER.match(tk[0])]
            letter_slots = [i for i, ch in enumerate(out_chars) if _ASCII_LETTER.match(ch)]
            if len(letter_tokens) != len(letter_slots) or any(
                    out_chars[i] != tokens[k][0] for k, i in zip(letter_tokens, letter_slots)):
                return base_text   # not the same letters: leave the Thai-rescored line as it is
            slot = dict(zip(letter_tokens, letter_slots))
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
            if (
                word == "Al"
                and right_ch != "-"
                and _THAI.search(base_text if base_text is not None else greedy_str)
                and tokens[i + 1][1] < self.latin_gate
            ):
                p_i = max(
                    (pk for ck, pk in tokens[i + 1][2][1:] if ck == "I"),
                    default=0.0,
                )
                if p_i >= self.latin_floor and math.log(max(tokens[i + 1][1], 1e-9) / p_i) <= self.latin_max_cost:
                    out_chars[slot[i + 1]] = "I"
                    changed = True
                i = j
                continue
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
                        for offset, ch_new in enumerate(best_word):
                            out_chars[slot[i + offset]] = ch_new
                        changed = True
            i = j

        if not changed:
            return base_text
        res = "".join(out_chars)
        return None if res == greedy_str else res

    def _greedy_spans(self, p: np.ndarray) -> list[tuple[str, int, int, int]]:
        """Extract greedy CTC tokens as (cluster, first_frame, last_frame, peak_frame)."""
        ids, pr = p.argmax(-1), p.max(-1)
        chars, T, out, prev, t = self.chars, len(ids), [], 0, 0
        while t < T:
            c = int(ids[t])
            if c != 0 and c != prev:
                t2 = t
                while t2 + 1 < T and int(ids[t2 + 1]) == c:
                    t2 += 1
                tb = t + int(np.argmax(pr[t:t2 + 1]))
                out.append((chars[c], t, t2, tb))
            prev = c
            t += 1
        return out

    def _align_numeric_spans(self, spans: list[tuple[str, int, int, int]], text: str) -> dict[int, tuple[int, int, int]] | None:
        """Align `[0-9.,]` character positions in `text` 1-to-1 to their greedy CTC (first, last, peak) frames."""
        num_chars = "0123456789.,"
        g_nums = [(ch, t1, t2, tb) for ch, t1, t2, tb in spans if len(ch) == 1 and ch in num_chars]
        t_slots = [i for i, ch in enumerate(text) if ch in num_chars]
        if len(t_slots) != len(g_nums) or any(text[i] != g[0] for i, g in zip(t_slots, g_nums)):
            return None
        return {i: (g[1], g[2], g[3]) for i, g in zip(t_slots, g_nums)}

    def _rescore_double_dot_amounts(self, p: np.ndarray, text: str) -> str | None:
        """CTC-grounded repair for thousands dots misread in amounts like `63.000.00` -> `63,000.00`."""
        if "." not in text or "." not in self.chars or "," not in self.chars:
            return None
        if not _DOUBLE_DOT_AMOUNT_RE.search(text):
            return None
        spans = self._greedy_spans(p)
        slot_span = self._align_numeric_spans(spans, text)
        if slot_span is None:
            return None
        dot_idx = self.chars.index(".")
        comma_idx = self.chars.index(",")
        out = list(text)
        changed = False
        for m in _DOUBLE_DOT_AMOUNT_RE.finditer(text):
            prefix = text[max(0, m.start(1) - 16):m.start(1)]
            if _CODE_PREFIX_RE.search(prefix):
                continue
            tok = m.group(1)
            dot_positions = [m.start(1) + k for k, ch in enumerate(tok) if ch == "."][:-1]
            if not dot_positions:
                continue
            if all(
                float(p[slot_span[pos][2], dot_idx]) < 0.99
                and float(p[slot_span[pos][2], comma_idx]) >= 0.01
                for pos in dot_positions
            ):
                for pos in dot_positions:
                    out[pos] = ","
                changed = True
        return "".join(out) if changed else None

    def _rescore_dropped_decimal_amounts(self, p: np.ndarray, text: str) -> str | None:
        """CTC blank-frame repair for dropped decimal points like `25,90000` -> `25,900.00`."""
        if "," not in text or "." not in self.chars or not _DROPPED_DECIMAL_AMOUNT_RE.search(text):
            return None
        spans = self._greedy_spans(p)
        slot_span = self._align_numeric_spans(spans, text)
        if slot_span is None:
            return None
        dot_idx = self.chars.index(".")
        inserts: list[int] = []
        for m in _DROPPED_DECIMAL_AMOUNT_RE.finditer(text):
            pos_d3 = m.end(1) - 3
            pos_d4 = m.end(1) - 2
            gap_start = slot_span[pos_d3][1] + 1
            gap_end = slot_span[pos_d4][0]
            if gap_start < gap_end and float(p[gap_start:gap_end, dot_idx].max()) >= 0.01:
                inserts.append(pos_d4)
        if not inserts:
            return None
        out = list(text)
        for pos in reversed(inserts):
            out.insert(pos, ".")
        return "".join(out)

    def _rescore_paiyannoi(self, p: np.ndarray, text: str) -> str | None:
        """CTC + CharLM disambiguation of Thai `ๆ` -> `ฯ` when directly attached to a Thai character."""
        if "ๆ" not in text or "ฯ" not in self.chars or "ๆ" not in self.chars:
            return None
        spans = self._greedy_spans(p)
        mai_frames = [tb for ch, _t1, _t2, tb in spans if ch == "ๆ"]
        mai_positions = [i for i, ch in enumerate(text) if ch == "ๆ"]
        if not mai_frames or len(mai_frames) != len(mai_positions):
            return None
        mai_idx = self.chars.index("ๆ")
        pai_idx = self.chars.index("ฯ")
        out = list(text)
        changed = False
        for char_idx, tb in zip(mai_positions, mai_frames):
            if char_idx == 0 or text[char_idx - 1].isspace() or not _THAI.search(text[char_idx - 1]):
                continue
            p_mai = float(p[tb, mai_idx])
            p_pai = float(p[tb, pai_idx])
            left_compact = "".join("".join(out[:char_idx]).split())
            hist = (self.lm.start + left_compact)[-(self.lm.n - 1):]
            diff_lm = math.log(self.lm.p(hist, "ฯ")) - math.log(self.lm.p(hist, "ๆ"))
            if (left_compact.endswith("ฯล") and p_mai < 0.99 and p_pai >= 0.01) or (
                diff_lm >= 10.0 and p_mai < 0.95 and p_pai >= 0.03
            ):
                out[char_idx] = "ฯ"
                changed = True
        return "".join(out) if changed else None

    def __call__(self, p: np.ndarray) -> str | None:
        """p: (T, classes) posteriors of one line. -> corrected text, or None when the greedy reading stands."""
        pos, any_open = self.positions(p)
        greedy = "".join(c[0][0] for c in pos)
        res: str | None = None
        if any_open and sum(len(_THAI.findall(c[0][0])) for c in pos) >= self.min_thai:
            res = self.choose(pos)
        if res is None:
            res = self.unmix(p, greedy)
        if self.latin_words:
            res = self._rescore_latin(p, base_text=res)
        cur = res if res is not None else greedy
        dd = self._rescore_double_dot_amounts(p, cur)
        if dd is not None:
            cur = dd
        dec = self._rescore_dropped_decimal_amounts(p, cur)
        if dec is not None:
            cur = dec
        pai = self._rescore_paiyannoi(p, cur)
        if pai is not None:
            cur = pai
        return None if cur == greedy else cur


def _main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] != "build":
        print("usage: python -m aksonocr_lite.lm build corpus.txt model.npz   (or model.json.gz)", file=sys.stderr)
        return 2
    lm = CharLM()
    with open(argv[2], encoding="utf-8") as f:
        for block in re.split(r"\n\s*\n|\f", f.read()):  # a paragraph is one stream: line breaks fall mid-word in Thai
            lm.train(block)
    lm.save(argv[3])
    print(f"{lm.h['']} characters, {len(lm)} n-grams -> {argv[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
