"""Dependency-free text processing: sentence splitting, tokenisation, stemming,
number and entity extraction.

These utilities power the offline lexical verifier and the rule-based claim
extractor. They are deliberately conservative and deterministic.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from hallucination_verifier.lexicon import IRREGULAR, NEGATION_CUES, STOPWORDS

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def normalize(text: str) -> str:
    """Unicode-normalise text and unify quotes/dashes (length preserving)."""
    return unicodedata.normalize("NFC", text).translate(_QUOTES)


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

_ABBREVIATIONS = frozenset(
    """mr mrs ms dr prof sr jr st vs etc inc ltd co corp e.g i.e u.s u.k no fig al approx
    jan feb mar apr jun jul aug sep sept oct nov dec mt ft gen gov sen rep lt col capt
    dept est vol ca cf""".split()
)
_BOUNDARY_RE = re.compile(r"[.!?]+[\"')\]]*(?=\s+|$)|\n\s*\n|\n(?=\s*(?:[-*\u2022]|\d+[.)])\s)|\n")


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int


def split_sentences(text: str) -> list[Sentence]:
    """Split ``text`` into sentences, returning character offsets."""
    sentences: list[Sentence] = []
    start = 0
    n = len(text)
    for m in _BOUNDARY_RE.finditer(text):
        end = m.end()
        token = m.group(0)
        if token[0] == ".":
            before = text[start : m.start()].split()
            prev = before[-1].lower().rstrip(".") if before else ""
            nxt = text[end:].lstrip()[:1]
            if prev in _ABBREVIATIONS or (len(prev) == 1 and prev.isalpha()):
                continue
            if nxt and (nxt.islower() or nxt in ",;:"):
                continue
            if prev.replace(".", "").isdigit() and nxt.isdigit():
                continue
        _push(sentences, text, start, end)
        start = end
    if start < n:
        _push(sentences, text, start, n)
    return sentences


def _push(out: list[Sentence], text: str, start: int, end: int) -> None:
    seg = text[start:end]
    stripped = seg.strip()
    if not stripped:
        return
    lead = len(seg) - len(seg.lstrip())
    s = start + lead
    out.append(Sentence(stripped, s, s + len(stripped)))


# ---------------------------------------------------------------------------
# Tokenisation and stemming
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?(?:[.,]\d+)*%?")


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens; possessive ``'s`` is stripped."""
    out = []
    for tok in _TOKEN_RE.findall(normalize(text).lower()):
        if tok.endswith("'s"):
            tok = tok[:-2]
        out.append(tok)
    return out


_SUFFIXES = ("ingly", "edly", "ing", "ed", "ment", "ness", "ly", "est", "er")
_KEEP_DOUBLE = frozenset("lsz")


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """A small, aggressive suffix stripper. Consistency matters more than accuracy."""
    w = IRREGULAR.get(word, word)
    if len(w) <= 3 or not w.isalpha():
        return w
    if w.endswith(("ies", "ied")) and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith(("ss", "us", "is")):
        pass
    elif w.endswith("es") and len(w) > 4 and w[-3] in "sxz":
        w = w[:-2]
    elif w.endswith("s") and len(w) > 3:
        w = w[:-1]
    if w.endswith("ion") and len(w) > 6 and w[-4] in "ts":
        w = w[:-3]
    else:
        for suf in _SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[: -len(suf)]
                break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiou" and w[-1] not in _KEEP_DOUBLE:
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def content_stems(tokens: list[str]) -> list[str]:
    """Stems of non-stopword, non-numeric tokens."""
    return [stem(t) for t in tokens if t not in STOPWORDS and not t[0].isdigit() and not t.endswith("n't")]


def is_negation(token: str) -> bool:
    return token in NEGATION_CUES or token.endswith("n't")


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

_WORD_NUMBERS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "dozen": 12,
}  # fmt: skip
_ORDINALS = {
    "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
    "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "twentieth": 20,
}  # fmt: skip
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
           "k": 1e3, "mn": 1e6, "bn": 1e9, "tn": 1e12}  # fmt: skip
_APPROX = frozenset(
    "about approximately around roughly nearly almost over under some circa ca estimated approx more less".split()
)
_NUM_RE = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<ord>st|nd|rd|th)?"
    r"(?P<pct>\s*%|\s*percent\b|\s*per\s*cent\b)?"
    r"(?:\s+(?P<scale>thousand|million|billion|trillion)\b|(?P<abbr>k|mn|bn|tn)\b)?",
    re.IGNORECASE,
)
_WORDNUM_RE = re.compile(
    r"\b(?P<w>(?:"
    + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    + r"|one(?=\s+(?:thousand|million|billion|trillion)\b))(?:[- ](?:"
    + "|".join(["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])
    + r"))?)(?!\w)(?:\s+(?P<scale>thousand|million|billion|trillion)\b)?",
    re.IGNORECASE,
)
_ORD_RE = re.compile(r"\b(" + "|".join(_ORDINALS) + r")\b", re.IGNORECASE)
_UNITS_1 = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}


@dataclass(frozen=True)
class Number:
    value: float
    kind: str  # "year" | "percent" | "ordinal" | "quantity"
    text: str
    approximate: bool = False

    def matches(self, other: Number) -> bool:
        if (self.kind == "ordinal" or other.kind == "ordinal") and self.kind != other.kind:
            return False
        tol = 0.1 if (self.approximate or other.approximate) else 1e-9
        if self.value == other.value:
            return True
        denom = max(abs(self.value), abs(other.value), 1e-12)
        return abs(self.value - other.value) / denom <= tol


def extract_numbers(text: str) -> list[Number]:
    """Extract numeric mentions (digits, number words, scales, percents, ordinals)."""
    text = normalize(text)
    found: list[tuple[int, int, Number]] = []
    lowered = text.lower()

    def approx_before(pos: int) -> bool:
        window = lowered[max(0, pos - 24) : pos].split()[-3:]
        return any(w.strip(",~") in _APPROX for w in window) or lowered[max(0, pos - 1) : pos] == "~"

    for m in _NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            value = float(raw)
        except ValueError:  # pragma: no cover - regex guarantees digits
            continue
        scale = (m.group("scale") or m.group("abbr") or "").lower()
        if scale:
            value *= _SCALES[scale]
        if m.group("ord"):
            kind = "ordinal"
        elif m.group("pct"):
            kind = "percent"
        elif not scale and "," not in m.group("num") and "." not in raw and 1000 <= value <= 2100:
            kind = "year"
        else:
            kind = "quantity"
        found.append((m.start(), m.end(), Number(value, kind, m.group(0).strip(), approx_before(m.start()))))

    for m in _WORDNUM_RE.finditer(text):
        if any(s <= m.start() < e for s, e, _ in found):
            continue
        parts = re.split(r"[- ]", m.group("w").lower())
        value = float(_WORD_NUMBERS.get(parts[0], 1 if parts[0] == "one" else 0))
        if len(parts) > 1:
            value += _UNITS_1.get(parts[1], 0)
        scale = (m.group("scale") or "").lower()
        if scale:
            value *= _SCALES[scale]
        tail = lowered[m.end() : m.end() + 9]
        kind = "percent" if tail.lstrip().startswith(("percent", "per cent", "%")) else "quantity"
        found.append((m.start(), m.end(), Number(value, kind, m.group(0), approx_before(m.start()))))

    for m in _ORD_RE.finditer(text):
        word = m.group(1).lower()
        if word == "second" and re.match(r"\s+(?:time|half|hand)\b", lowered[m.end() :]):
            continue
        found.append((m.start(), m.end(), Number(float(_ORDINALS[word]), "ordinal", m.group(0))))

    found.sort(key=lambda x: x[0])
    return [n for _, _, n in found]


# ---------------------------------------------------------------------------
# Named entities (capitalisation heuristics)
# ---------------------------------------------------------------------------

_WORD_SPAN_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")
_CONNECTORS = frozenset({"of", "de", "da", "del", "van", "von", "der", "le", "la", "du", "di", "y", "bin", "al"})
_NON_ENTITY_CAPS = frozenset({"i", "however", "also", "moreover", "furthermore", "additionally", "yes", "no"})


def extract_entities(text: str) -> list[str]:
    """Return lower-cased capitalised spans (proper-noun approximations)."""
    entities: list[str] = []
    for sent in split_sentences(normalize(text)):
        words = list(_WORD_SPAN_RE.finditer(sent.text))
        current: list[str] = []
        pending: list[str] = []
        for i, m in enumerate(words):
            w = m.group(0)
            if w.endswith("'s"):
                w = w[:-2]
            low = w.lower()
            is_cap = w[:1].isupper() and not w.isdigit()
            if is_cap and i == 0 and (low in STOPWORDS or low in _NON_ENTITY_CAPS):
                is_cap = False
            if is_cap and low in _NON_ENTITY_CAPS:
                is_cap = False
            if is_cap:
                if current and pending:
                    current.extend(pending)
                pending = []
                current.append(low)
            elif current and low in _CONNECTORS and not pending:
                pending.append(low)
            else:
                if current:
                    entities.append(" ".join(current))
                current, pending = [], []
        if current:
            entities.append(" ".join(current))
    out: list[str] = []
    for e in entities:
        toks = [t for t in e.split() if t not in ("the",)]
        if toks:
            joined = " ".join(toks)
            if joined not in out:
                out.append(joined)
    return out
