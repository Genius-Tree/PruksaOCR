"""Context-sensitive name protection for the optional Thai repeat-bonus mode."""
from __future__ import annotations

from collections import Counter
from copy import copy
import re

from .thai_repeat import ThaiWords


_EXTRA_CUE = re.compile(
    r"(?:พระนาม|ทรงพระนาม|แซ่|ฉายา|บรรดาศักดิ์|ราชสกุล|สกุล|พระบรม|กรมพระ|กรมหมื่น|"
    r"พลเอก|พลโท|พลตรี|ร้อยเอก|ศาสตราจารย์|สำนักพิมพ์|สโมสร|โรงแรม|อุทยาน|มณฑล|"
    r"เทศบาล|สถานี|เกาะ|คลอง|นคร|(?:ม\.ร\.ว|ม\.ล|พ\.ต|ร\.ต|พล\.อ|ศ|ผศ|รศ)\.)[^\n]{0,30}$"
)
_THAI_GAP = re.compile(r"(?<=[ก-๛]) +(?=[ก-๛])")


class ContextThaiWords(ThaiWords):
    def __init__(self):
        super().__init__()
        from pythainlp.corpus import thai_stopwords

        self.function_words = thai_stopwords()
        self.max_name = max(map(len, self.names))

    @staticmethod
    def _name_context(prefix):
        # Ignore the title inside the first-person pronoun. Keep earlier cues
        # at their original distances and leave every other เจ้า intact.
        prefix = prefix.replace("ข้าพเจ้า", " " * len("ข้าพเจ้า"))
        return ThaiWords._name_context(prefix) or _EXTRA_CUE.search(prefix)

    def _lexical_veto(self, text, start, end, previous):
        prefix = previous[-48:] + text[:end]
        if self._name_context(prefix) or text[start:end] in self.names:
            return True
        # A name may be split into smaller dictionary words by the tokenizer.
        # Look for a longer name enclosing the target, even across a line break.
        joined = prefix + text[end:end + self.max_name]
        right = len(prefix)
        left = right - (end - start)
        return any(joined[i:j] in self.names
                   for i in range(max(0, right - self.max_name), left + 1)
                   for j in range(max(right, i + 5), min(len(joined), i + self.max_name) + 1))

    def protected(self, text, start, end, previous=""):
        # Witnesses always require the strict tagger check.
        return (self._lexical_veto(text, start, end, previous)
                or super().protected(text, start, end, previous))

    def _overlong_person(self, text, start, end):
        # Only reconsider the interior of a long PERSON run containing
        # multiple grammatical words. A distinct entity start always vetoes.
        tagged = self.ner.get_ner(text)
        if "".join(t for t, _, _ in tagged) != text:
            return False
        pos = 0
        first = last = None
        for i, (token, part, tag) in enumerate(tagged):
            if pos < end and pos + len(token) > start:
                if tag != "I-PERSON" or part in {"NNP", "PROPN"} or token in self.names:
                    return False
                first = i if first is None else first
                last = i
            pos += len(token)
        if first is None:
            return False
        a, b = first, last + 1
        while a > 0 and tagged[a][2] == "I-PERSON":
            a -= 1
        if tagged[a][2] != "B-PERSON":
            return False
        while b < len(tagged) and tagged[b][2] == "I-PERSON":
            b += 1
        tokens = [t for i, (t, _, _) in enumerate(tagged[a:b], a)
                  if t.strip() and not first <= i <= last]
        return len(tokens) >= 4 and sum(t in self.function_words for t in tokens) >= 2

    def blocks_edit(self, original, trial, start, end, previous=""):
        for text in (original, trial):
            if self._lexical_veto(text, start, end, previous):
                return True
            if not super().protected(text, start, end, previous):
                continue
            if trial[start:end] not in self.function_words or not self._overlong_person(text, start, end):
                return True
            # A second segmentation is used only to classify the span. It
            # never becomes the OCR output or a source of repeated evidence.
            view = _THAI_GAP.sub("", text)
            offset = len(_THAI_GAP.sub("", text[:start + 1])) - 1
            stop = offset + end - start
            if (view == text or view[offset:stop] != text[start:end]
                    or self.protected(view, offset, stop, previous)):
                return True
        return False


_NUMBER = re.compile(r"[๐-๙0-9]+")
_TITLE_CUE = re.compile(
    r"(?:หมื่น|หลวงพ่อ|นายพัน|ทิด|ชื่อเรื่อง|นวนิยายเรื่อง|บทละครเรื่อง|หนังสือเรื่อง|"
    r"ภาพยนตร์เรื่อง|บทประพันธ์เรื่อง|ราชกิจจานุเบกษา)[^\n]{0,30}$"
)
_CLAUSE = re.compile(r"(?<=\s)(?:เนื่องจาก|ดังนั้น|ต่อมา|จนกระทั่ง|เพื่อให้|จึงได้|มีความประสงค์)|[;!?]")


class TitleAwareThaiWords(ContextThaiWords):
    """Protect complete words, work titles and running heads within one document."""

    headings = frozenset()

    def for_document(self, pages):
        scoped = copy(self)
        headings, top_lines = set(), Counter()
        for page, _ in pages:
            # First lines in physical order, independent of column reading order.
            lines = [line.text.strip() for line in sorted(page.lines, key=lambda line: line.bbox[1])[:3]]
            seen = set()
            for i, text in enumerate(lines):
                if not (4 <= len(text) <= 60 and re.search("[ก-ฮ]", text)):
                    continue
                seen.add(text)
                if any(_NUMBER.fullmatch(s) for s in lines[max(0, i - 1):i + 2]):
                    headings.add(text)
            top_lines.update(seen)
            for block in page.blocks:
                if block.label in {"doc_title", "paragraph_title", "header"}:
                    headings.update(line.strip() for line in block.text.splitlines()
                                    if 4 <= len(line.strip()) <= 60)
        scoped.headings = frozenset(headings | {t for t, n in top_lines.items() if n > 1})
        return scoped

    @staticmethod
    def _name_context(prefix):
        # A cue before a clear clause break does not extend into the next
        # clause. Independent lexical checks and the NER veto still apply.
        clause = _CLAUSE.split(prefix)[-1]
        return ContextThaiWords._name_context(clause) or _TITLE_CUE.search(clause)

    def _lexical_veto(self, text, start, end, previous):
        if super()._lexical_veto(text, start, end, previous):
            return True
        # Check a line below a standalone page number, including plain text
        # input where the page layout detector did not supply a title label.
        prior, _, fragment = text[:start].rpartition("\n")
        number = prior.rsplit("\n", 1)[-1] if "\n" in text[:start] else previous
        if _NUMBER.fullmatch(number.strip()) and len(fragment + text[start:].split("\n", 1)[0]) <= 60:
            return True
        for heading in self.headings:
            pos = text.find(heading, max(0, start - len(heading) + 1))
            if 0 <= pos < end:
                return True
        return False

    def splits_word(self, original, trial, start, end):
        # Do not split a known compound into words to make a substitution
        # appear legitimate. The trial tokenizer may choose new boundaries.
        i = next((i for i in range(start, end) if original[i] != trial[i]), None)
        if i is None:
            return False
        for a, b, token in self.spans(original):
            if a <= i < b:
                return (a < start or b > end) and token in self.common
        return True


_SITE = re.compile(
    r"(?:พระเจดีย์|เจดีย์|พระธาตุ|มหาธาตุ|อนุสาวรีย์|พระราชวัง|พระตำหนัก|พระที่นั่ง|"
    r"อุโบสถ|วิหาร|ปราสาท|ศาลเจ้า|พระบรมรูป|อาคาร|สะพาน|ป้อม|ประตูเมือง|อาราม)"
    r"[^\n]{0,40}$"
)


class ThaiNameGuard(TitleAwareThaiWords):
    """Keep site names intact across layout blocks and isolated OCR noise."""

    continuations = frozenset()

    @staticmethod
    def _name_context(prefix):
        return _SITE.search(prefix) or TitleAwareThaiWords._name_context(prefix)

    def for_document(self, pages):
        scoped = super().for_document(pages)
        continuations = set()
        for page, _ in pages:
            prior = ""
            for block in page.blocks:
                if block.label != "text" or block.html:
                    prior = ""
                    continue
                for idx in block.line_ids:
                    text = page.lines[idx].text
                    # An isolated number or ornament may interrupt a wrapped
                    # name. Do not treat it as a new piece of Thai context.
                    if not re.search("[ก-ฮ]", text):
                        continue
                    if _SITE.search(prior):
                        continuations.add(text)
                    prior = text.rstrip(" -‐–")
        scoped.continuations = frozenset(continuations)
        return scoped

    def _lexical_veto(self, text, start, end, previous):
        if text in self.continuations and start < 40:
            return True
        return super()._lexical_veto(text, start, end, previous)
