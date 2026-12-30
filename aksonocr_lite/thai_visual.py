"""Optional local visual evidence for ambiguous Thai CTC emissions."""
from __future__ import annotations

import math

import numpy as np

# Only compare bases within a group, or marks on the same base.
GROUPS = ("ดตค", "นบข", "ชซ", "สล")
BASES = "".join(GROUPS)
MARKS = ("", "ั", "ิ", "ี", "ึ", "ื", "ุ", "ู", "่", "้", "็", "์", "ั่", "ั้", "ี่", "ี้", "ื่", "ื้")
VOWELS = "ัิีึืุู"
TONES = "่้๊๋"


def peaks(ids, confidence):
    """Time indices of maximum confidence within each nonblank CTC run."""
    if not len(ids):
        return
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(ids)]):
        if ids[a]:
            yield a + int(confidence[a:b].argmax())


def windows(x, steps, width, timesteps):
    """24-pixel-wide patches around CTC peaks on the actual, unpadded 48px input."""
    center = ((np.asarray(steps) + .5) * width / timesteps).astype(int)
    columns = np.clip(center[:, None] + np.arange(-12, 12), 0, x.shape[-1] - 1)
    return x.mean(axis=0).T[columns].transpose(0, 2, 1)


def features(patches):
    """Local low-frequency shape (including phase) and unsigned directional gradients."""
    ink = patches.mean(axis=(1, 2), keepdims=True) - patches
    ink /= np.maximum(ink.std(axis=(1, 2), keepdims=True), .12)
    spectrum = np.fft.rfft2(ink, norm="ortho")[:, :10, :6]
    dy, dx = np.gradient(ink, axis=(1, 2))
    pooled = [np.abs(d).reshape(len(d), 12, 4, 6, 4).mean((2, 4)) for d in (dy, dx)]
    return np.concatenate([v.reshape(len(ink), -1) for v in
                           (spectrum.real, spectrum.imag, *pooled)], axis=1).astype(np.float32)


def alternatives(first, second):
    """Allow one substitution, preserving every vowel and tone slot in the cluster."""
    if not first or len(first) != len(second) or first == second:
        return None
    if first[1:] == second[1:] and any(first[0] in g and second[0] in g for g in GROUPS):
        return 0, BASES.index(first[0]), BASES.index(second[0])
    if (first[0] == second[0] and "ก" <= first[0] <= "ฮ"
            and first[1:] in MARKS and second[1:] in MARKS):
        diff = [(a, b) for a, b in zip(first[1:], second[1:]) if a != b]
        if len(diff) == 1:
            a, b = diff[0]
            if (a in VOWELS and b in VOWELS) or (a in TONES and b in TONES):
                return 1, MARKS.index(first[1:]), MARKS.index(second[1:])
    return None


class ThaiVisual:
    """Reconsider the runner-up at uncertain peaks. Leave original CTC scores intact."""

    _pair = staticmethod(alternatives)
    require_lm = False
    consonants_only = False

    def __init__(self, path, rescorer=None, *, consonants_only=False):
        self.consonants_only = consonants_only
        with np.load(path, allow_pickle=False) as model:
            if str(model["bases"]) != BASES or tuple(model["marks"]) != MARKS:
                raise ValueError("Thai visual model uses a different alphabet")
            self.require_lm = bool(model.get("require_lm", False))
            self.mean, self.std = model["mean"], model["std"]
            self.w, self.b, self.v, self.c = (model[key] for key in ("w", "b", "v", "c"))
        self.rescorer = rescorer
        if self.require_lm and rescorer is None:
            raise ValueError("These Thai visual weights require an active Thai language model")
        width = self.b.size
        outputs = len(BASES) + len(MARKS)
        if (self.mean.shape != (264,) or self.std.shape != (264,) or np.any(self.std <= 0)
                or self.w.shape != (264, width) or self.b.shape != (width,)
                or self.v.shape != (width, outputs) or self.c.shape != (outputs,)
                or not all(np.isfinite(a).all() for a in (self.mean, self.std, self.w, self.b, self.v, self.c))):
            raise ValueError("Invalid Thai visual model weights")

    def logits(self, patches):
        x = np.clip((features(patches) - self.mean) / self.std, -5, 5)
        scores = np.maximum(0, x @ self.w + self.b) @ self.v + self.c
        return scores[:, :len(BASES)], scores[:, len(BASES):]

    def propose(self, x, width, timesteps, p, ids, confidence, chars, *, with_margin=False):
        gate, floor = (.98, .02) if self.require_lm else (.82, .12)
        if not np.any((ids != 0) & (confidence < gate)):
            return None
        tokens, candidates = [], []
        for t in peaks(ids, confidence):
            first = chars[ids[t]]
            tokens.append(first)
            if confidence[t] >= gate or not first or not "ก" <= first[0] <= "ฮ":
                continue
            runner = np.argpartition(p[t], -2)[-2]
            if runner == ids[t] or p[t, runner] < floor:
                continue
            second = chars[runner]
            pair = self._pair(first, second)
            # Filter before ranking so an ineligible mark never displaces a consonant.
            if pair and (not self.consonants_only or pair[0] == 0):
                cost = math.log(confidence[t] / p[t, runner])
                candidates.append((t, len(tokens)-1, second, cost, pair))
        if not candidates:
            return None
        patches = windows(x, [c[0] for c in candidates], width, timesteps)
        heads = self.logits(patches)
        if self.require_lm:
            return self._confirmed(tokens, candidates, heads, with_margin=with_margin)
        changed = False
        for i, (_, pos, second, cost, (head, a, b)) in enumerate(candidates):
            scores = heads[head][i]
            if scores.argmax() == b and scores[b] - scores[a] > 2 + 3 * cost:
                tokens[pos] = second
                changed = True
        return "".join(tokens) if changed else None

    def _confirmed(self, tokens, candidates, heads, *, with_margin=False):
        """Require agreement from pixels and the sentence context on one substitution."""
        original = "".join(tokens)
        if sum("ก" <= c <= "๎" for c in original) < self.rescorer.min_thai:
            return None
        lm = self.rescorer.lm
        original_score = None
        best_gain, best = 0., None
        for i, (_, pos, second, cost, (head, a, b)) in enumerate(candidates):
            scores = heads[head][i]
            if scores.argmax() != b or scores[b] - scores[a] <= cost:
                continue
            trial = "".join(tokens[:pos]) + second + "".join(tokens[pos+1:])
            if self.rescorer.oov(trial) > self.rescorer.oov(original):
                continue
            if original_score is None:
                original_score = lm.logp(lm.start, original)[0]
            gain = lm.logp(lm.start, trial)[0] - original_score
            if gain > max(2., cost, best_gain):
                best_gain, best = gain, trial
                if with_margin:
                    # Use the weaker of the two surpluses for the winning candidate.
                    # This is a decision score, not a calibrated probability.
                    margin = min(float(scores[b] - scores[a]) - cost, gain - max(2., cost))
                    best = (trial, margin)
        return best
