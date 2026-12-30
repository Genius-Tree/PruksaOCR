"""Document-local confirmation of visual + LM consonant proposals."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from .schema import AuditSpan
from .thai_visual import alternatives, peaks

# Reject uncertain contexts as well as names tagged on either spelling. Include
# titles used in older texts, addresses, personal names and organization names.
_NAME_CONTEXT = re.compile(
    r"(?:นาย|นาง|นางสาว|ด\.ช\.|ด\.ญ\.|น\.ส\.|ดร\.|คุณ|เจ้าพระยา|พระยา|พระเจ้า|"
    r"สมเด็จ|เจ้าฟ้า|เจ้าชาย|เจ้าหญิง|ขุน|หลวง|ท้าว|หม่อม|นามสกุล|ชื่อว่า|ชื่อ|นามว่า|"
    r"พระองค์|พระบาท|ราชวงศ์|มหานคร|กรุง|อำเภอ|ตำบล|จังหวัด|หมู่บ้าน|แขวง|เขต|เมือง|"
    r"แม่น้ำ|ถนน|ซอย|ประเทศ|วัด|โรงเรียน|มหาวิทยาลัย|บริษัท|ห้างหุ้นส่วน|มูลนิธิ|"
    r"สำนักงาน|กระทรวง|โรงพยาบาล|สมาคม|ธนาคาร|(?:จ|ต|อ|บจก|บมจ)\.)[^\n]{0,30}$"
)
# Older books also use short titles for an individual, family or group.
# The following word can look like an ordinary noun or even a number.
_TITLE_CONTEXT = re.compile(
    r"(?:เจ้า|พระครู|เจ้าคุณ|พญา|เจ้าจอม|หม่อมราชวงศ์|คุณหญิง|ท่านผู้หญิง)[^\n]{0,30}$"
)


@dataclass
class Observation:
    trial: str | None
    confidence: tuple[float, ...]
    margin: float = 0.


class Capture:
    """Observe greedy lines without letting the proposed edits enter the evidence."""

    def __init__(self, verifier):
        self.verifier = verifier
        self.observations = {}

    def propose(self, x, width, timesteps, p, ids, confidence, chars):
        proposal = self.verifier.propose(x, width, timesteps, p, ids, confidence, chars, with_margin=True)
        trial, margin = proposal if proposal else (None, 0.)
        runs = [(chars[ids[t]], float(confidence[t])) for t in peaks(ids, confidence)]
        text = "".join(token for token, _ in runs)
        # Never guess which of two identical line readings a crop belongs to.
        if text in self.observations:
            self.observations[text] = None
        else:
            self.observations[text] = Observation(trial, tuple(q for token, q in runs for _ in token), margin)
        return None


class ThaiWords:
    def __init__(self):
        try:
            from pythainlp.corpus import (countries, provinces, thai_family_names, thai_female_names,
                                          thai_male_names, thai_orst_words, thai_words)
            from pythainlp.tag.thainer import ThaiNameTagger
            from pythainlp.tokenize import word_tokenize

            self.ner = ThaiNameTagger(version="1.5")
        except ImportError as exc:
            raise ImportError("Install pruksaocr[thai-repeat] to enable Thai repeat confirmation") from exc
        self.tokenize = word_tokenize
        self.names = set().union(thai_family_names(), thai_male_names(), thai_female_names(),
                                 countries(), provinces())
        self.common = thai_orst_words() - self.names
        # Admit common compounds (e.g. ปลา + ช่อน) only if both parts are known
        # non-name words and the whole form is also a dictionary entry.
        self.common |= {word for word in thai_words() - self.names
                        if any(word[:i] in self.common and word[i:] in self.common
                               for i in range(3, len(word) - 2))}

    def spans(self, text):
        offset = 0
        for word in self.tokenize(text, engine="newmm", keep_whitespace=True):
            if not word or not text.startswith(word, offset):
                return
            yield offset, offset + len(word), word
            offset += len(word)

    @staticmethod
    def _name_context(prefix):
        return _NAME_CONTEXT.search(prefix) or _TITLE_CONTEXT.search(prefix)

    def protected(self, text, start, end, previous=""):
        if text[start:end] in self.names or self._name_context(previous[-32:] + text[:end]):
            return True
        offset = 0
        for token, pos, tag in self.ner.get_ner(text):
            if not text.startswith(token, offset):
                return True
            stop = offset + len(token)
            if offset < end and stop > start and (tag != "O" or pos in {"NNP", "PROPN"} or token in self.names):
                return True
            offset = stop
        return offset != len(text)

    def blocks_edit(self, original, trial, start, end, previous=""):
        return any(self.protected(t, start, end, previous) for t in (original, trial))

    def for_document(self, pages):
        return self

    def splits_word(self, original, trial, start, end):
        return False


def _word(words, original, trial):
    if len(original) != len(trial):
        return None
    positions = [i for i, (a, b) in enumerate(zip(original, trial)) if a != b]
    if len(positions) != 1:
        return None
    i = positions[0]
    pair = alternatives(original[i], trial[i])
    if not pair or pair[0] != 0:
        return None
    return next(((a, b, word) for a, b, word in words.spans(trial)
                 if a <= i < b and len(word) >= 3 and word in words.common), None)


def _readings(pages):
    for page, observations in pages:
        for block in page.blocks:
            if block.label != "text" or block.html:
                continue
            previous = ""
            for idx in block.line_ids:
                line = page.lines[idx]
                source = line.text
                obs = observations.get(source)
                if (source and obs and block.text.count(source) == 1 and page.markdown.count(source) == 1
                        and len(obs.confidence) == len(source)):
                    yield page, block, idx, line, obs, previous
                previous = source


def confirm(pages, words, *, bonus=False):
    """Resolve one document from its frozen original readings, then apply only approved edits."""
    words = words.for_document(pages)
    stats = Counter()
    pending = []
    readings = list(_readings(pages))
    for page, block, idx, line, obs, previous in readings:
        if not obs.trial:
            continue
        stats["proposed"] += 1
        target = _word(words, line.text, obs.trial)
        if not target:
            stats["outside_common_words"] += 1
            continue
        start, end, word = target
        if words.blocks_edit(line.text, obs.trial, start, end, previous):
            stats["protected"] += 1
            continue
        if words.splits_word(line.text, obs.trial, start, end):
            stats["split_word"] += 1
            continue
        pending.append((page, block, idx, line, obs, word))
    # A proposed line cannot be a witness, even if its own change is rejected.
    wanted = {item[-1] for item in pending}
    evidence = {}
    if wanted:
        for page, _, idx, line, obs, previous in readings:
            if obs.trial or not any(w in line.text for w in wanted):
                continue
            for a, b, word in words.spans(line.text):
                if (word in wanted and min(obs.confidence[a:b]) >= .95
                        and not words.protected(line.text, a, b, previous)):
                    evidence.setdefault(word, (page.index, idx))
    for page, block, idx, line, obs, word in pending:
        trial = obs.trial
        witness = evidence.get(word)
        if bonus:
            # Independent corroboration contributes at most one point. Neither
            # repeated OCR noise nor a high margin can override the name veto.
            score = obs.margin + (1.0 if witness else 0.0)
            if not score > 1.0:
                stats["insufficient_margin"] += 1
                continue
        elif not witness:
            stats["no_witness"] += 1
            continue
        source = line.text
        if block.text.count(source) != 1 or page.markdown.count(source) != 1:
            stats["ambiguous"] += 1
            continue
        line.text = trial
        block.text = block.text.replace(source, trial, 1)
        page.markdown = page.markdown.replace(source, trial, 1)
        stats["accepted"] += 1
        if witness:
            witness_page, witness_line = witness
            stats["other_page" if page.index != witness_page else "same_page"] += 1
            if bonus and obs.margin <= 1.0:
                stats["needed_bonus"] += 1
            reason = f"confirmed by '{word}' at page {witness_page + 1}, line {witness_line + 1}"
        else:
            stats["without_witness"] += 1
            reason = f"supported by image and LM for '{word}' without a repeated word"
        if bonus:
            reason += f" (margin {obs.margin:.3f}, bonus {int(bool(witness))})"
        if line.audit is not None:
            span = AuditSpan(
                kind="visual_rescored", severity="low", bbox=line.bbox, text=trial,
                message=f"Thai consonant {reason}",
                candidates=[[source, line.char_confidence]], line_id=idx, block_id=block.id,
            )
            line.audit.spans.append(span)
            page.audit_issues.append(span)
            summary = page.audit_summary
            summary["total_issues"] = len(page.audit_issues)
            kinds = summary.setdefault("issues_by_kind", {})
            kinds[span.kind] = kinds.get(span.kind, 0) + 1
    return stats
