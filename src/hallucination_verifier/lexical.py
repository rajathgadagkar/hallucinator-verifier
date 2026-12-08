"""Offline lexical verification.

This module implements a fully deterministic, dependency-free approximation of
natural language inference. It aligns a hypothesis (a claim) with the most
relevant sentence(s) of a premise (evidence) and then looks for targeted
contradiction signals that neural NLI models are known to miss:

* numeric mismatches (dates, quantities, percentages, ordinals)
* named-entity substitutions
* antonym swaps ("largest" vs "smallest")
* negation scope mismatches ("is visible" vs "is not visible")

The same conflict detectors are reused by :mod:`hallucination_verifier.detector` to harden
neural backends ("fact checks").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from hallucination_verifier.lexicon import ANTONYM_PAIRS, DEMONYMS, NEGATION_CUES, STOPWORDS, SYNONYM_GROUPS
from hallucination_verifier.text import (
    Number,
    extract_entities,
    extract_numbers,
    is_negation,
    split_sentences,
    stem,
    tokenize,
)
from hallucination_verifier.types import NLIResult

_BIDIRECTIONAL_CUES = frozenset({"false", "untrue", "incorrect", "myth", "denied", "deny", "denies", "refuted"})


def _build_synonyms() -> dict[str, frozenset[str]]:
    table: dict[str, set[str]] = {}
    groups = [set(g) for g in SYNONYM_GROUPS] + [{a, b} for a, b in DEMONYMS.items()]
    for group in groups:
        stems = {stem(w) for w in group} | set(group)
        for s in stems:
            table.setdefault(s, set()).update(stems)
    return {k: frozenset(v - {k}) for k, v in table.items()}


def _build_antonyms() -> dict[str, frozenset[str]]:
    table: dict[str, set[str]] = {}
    for a, b in ANTONYM_PAIRS:
        if " " in a or " " in b:
            continue
        for x, y in ((a, b), (b, a)):
            for xs in {x, stem(x)}:
                table.setdefault(xs, set()).update({y, stem(y)})
    return {k: frozenset(v) for k, v in table.items()}


SYNONYMS = _build_synonyms()
ANTONYMS = _build_antonyms()


@dataclass(frozen=True)
class Analysis:
    """Pre-computed lexical view of a piece of text."""

    text: str
    tokens: tuple[str, ...]
    stems: frozenset[str]
    content: tuple[str, ...]
    numbers: tuple[Number, ...]
    entities: tuple[str, ...]
    entity_stems: frozenset[str]
    negation_scopes: tuple[frozenset[str], ...]


@lru_cache(maxsize=16384)
def analyze(text: str) -> Analysis:
    tokens = tuple(tokenize(text))
    stems = [stem(t) for t in tokens]
    content: list[str] = []
    for tok, st in zip(tokens, stems):
        if tok in STOPWORDS or tok in NEGATION_CUES or tok[0].isdigit() or tok.endswith("n't"):
            continue
        if st not in content:
            content.append(st)
    entities = tuple(extract_entities(text))
    entity_stems = frozenset(stem(t) for e in entities for t in e.split())
    scopes: list[frozenset[str]] = []
    for i, tok in enumerate(tokens):
        if not is_negation(tok):
            continue
        after = [stems[j] for j in range(i + 1, min(len(tokens), i + 7)) if tokens[j] not in STOPWORDS]
        before: list[str] = []
        if tok in _BIDIRECTIONAL_CUES:
            before = [stems[j] for j in range(max(0, i - 8), i) if tokens[j] not in STOPWORDS]
        scopes.append(frozenset(after[:5] + before))
    return Analysis(
        text=text,
        tokens=tokens,
        stems=frozenset(stems) | frozenset(tokens),
        content=tuple(content),
        numbers=tuple(extract_numbers(text)),
        entities=entities,
        entity_stems=entity_stems,
        negation_scopes=tuple(scopes),
    )


# ---------------------------------------------------------------------------
# Matching primitives
# ---------------------------------------------------------------------------


def term_match(term: str, stems: frozenset[str]) -> float:
    """Return a match strength in [0, 1] for ``term`` against a stem set."""
    if term in stems:
        return 1.0
    syn = SYNONYMS.get(term)
    if syn and not syn.isdisjoint(stems):
        return 0.9
    if len(term) >= 6:
        prefix = term[:6]
        for s in stems:
            if len(s) >= 6 and s[:6] == prefix:
                return 0.8
    return 0.0


def coverage(h: Analysis, stems: frozenset[str], exclude: frozenset[str] = frozenset()) -> tuple[float, list[str]]:
    """Weighted fraction of hypothesis content terms present in ``stems``."""
    total = 0.0
    matched = 0.0
    missing: list[str] = []
    for term in h.content:
        if term in exclude:
            continue
        w = 1.5 if term in h.entity_stems else 1.0
        total += w
        m = term_match(term, stems)
        matched += w * m
        if m == 0.0:
            missing.append(term)
    if total == 0.0:
        return 1.0, missing
    return matched / total, missing


_GENERIC_ENTITY_SUFFIXES = frozenset(
    """museum university college school institute hospital company corp corporation inc ltd
    city town village state county province district country republic kingdom empire
    river lake sea ocean mountain mount island desert forest park bay gulf strait
    tower bridge palace castle church temple cathedral building station airport hotel bank
    street road avenue square boulevard plaza center centre theater theatre hall
    war battle treaty act prize award cup league team party committee council
    research laboratory lab press journal times post news group foundation trust""".split()
)


def entity_found(entity: str, target: Analysis) -> bool:
    toks = [stem(t) for t in entity.split() if t not in STOPWORDS]
    if not toks:
        return True
    if all(term_match(t, target.stems) > 0 for t in toks):
        return True
    last = toks[-1]
    raw_last = entity.split()[-1]
    if raw_last in _GENERIC_ENTITY_SUFFIXES or last in _GENERIC_ENTITY_SUFFIXES:
        return False
    return len(last) > 3 and last in target.stems and len(toks) > 1


def numbers_match(n: Number, pool: tuple[Number, ...]) -> bool:
    return any(n.matches(m) for m in pool)


def _compatible(a: Number, b: Number) -> bool:
    return a.kind == b.kind


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------


@dataclass
class Conflict:
    kind: str
    strength: float
    reason: str
    tokens: frozenset[str] = field(default_factory=frozenset)


def find_conflicts(h: Analysis, window: Analysis, full: Analysis) -> list[Conflict]:
    """Detect contradiction signals between a hypothesis and an aligned window."""
    conflicts: list[Conflict] = []

    # Numbers --------------------------------------------------------------
    for n in h.numbers:
        if numbers_match(n, full.numbers):
            continue
        rivals = [m for m in window.numbers if _compatible(n, m) and not numbers_match(m, h.numbers)]
        if rivals:
            msg = f"number mismatch: claim says '{n.text}', evidence says '{rivals[0].text}'"
            conflicts.append(Conflict("number", 0.92, msg))

    # Entities -------------------------------------------------------------
    for e in h.entities:
        if entity_found(e, full):
            continue
        entity_rivals = [w for w in window.entities if not entity_found(w, h)]
        if entity_rivals:
            conflicts.append(
                Conflict(
                    "entity",
                    0.8,
                    f"entity mismatch: '{e}' not in evidence (evidence mentions '{entity_rivals[0]}')",
                    frozenset(stem(t) for t in e.split()),
                )
            )

    # Antonyms -------------------------------------------------------------
    seen: set[str] = set()
    for tok in h.tokens:
        st = stem(tok)
        opp = ANTONYMS.get(tok) or ANTONYMS.get(st)
        if not opp or st in seen:
            continue
        if st in full.stems or tok in full.stems:
            continue
        hit = (opp & window.stems) or (opp & full.stems)
        if hit:
            seen.add(st)
            msg = f"opposite meaning: claim says '{tok}', evidence says '{sorted(hit)[0]}'"
            conflicts.append(Conflict("antonym", 0.85, msg, frozenset({st, tok})))

    # Negation -------------------------------------------------------------
    h_content = frozenset(h.content)
    w_content = frozenset(window.content)
    h_neg = any(not scope.isdisjoint(w_content) for scope in h.negation_scopes)
    w_neg = any(not scope.isdisjoint(h_content) for scope in window.negation_scopes)
    if h_neg != w_neg:
        who = "claim" if h_neg else "evidence"
        conflicts.append(Conflict("negation", 0.85, f"negation mismatch: only the {who} is negated"))
    return conflicts


def _noisy_or(values: list[float]) -> float:
    p = 1.0
    for v in values:
        p *= 1.0 - max(0.0, min(1.0, v))
    return 1.0 - p


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def best_window(h: Analysis, premise: str) -> tuple[Analysis, float]:
    """Find the sentence (or adjacent sentence pair) that best covers ``h``."""
    sents = [s.text for s in split_sentences(premise)] or [premise]
    candidates = list(sents)
    candidates += [sents[i] + " " + sents[i + 1] for i in range(len(sents) - 1)]
    best: Analysis | None = None
    best_cov = -1.0
    for cand in candidates:
        a = analyze(cand)
        cov, _ = coverage(h, a.stems)
        cov += 0.05 * sum(1 for n in h.numbers if numbers_match(n, a.numbers))
        # Prefer single sentences on ties: they come first and need strict improvement.
        if cov > best_cov + 1e-9:
            best, best_cov = a, cov
    assert best is not None
    return best, best_cov


def lexical_nli(premise: str, hypothesis: str) -> NLIResult:
    """Estimate entailment / neutral / contradiction probabilities lexically."""
    if not premise.strip() or not hypothesis.strip():
        return NLIResult(0.0, 1.0, 0.0, ["empty input"])
    h = analyze(hypothesis)
    full = analyze(premise)
    window, _ = best_window(h, premise)

    cov_window, missing = coverage(h, window.stems)
    cov_full, missing_full = coverage(h, full.stems)
    cov = max(cov_window, 0.92 * cov_full)
    if cov_full * 0.92 > cov_window:
        missing = missing_full

    reasons: list[str] = []
    unmatched_numbers = [n for n in h.numbers if not numbers_match(n, full.numbers)]
    unmatched_entities = [e for e in h.entities if not entity_found(e, full)]

    if not h.content:
        cov = 1.0 if h.numbers and not unmatched_numbers else 0.5

    support = cov * (0.3 ** len(unmatched_numbers)) * (0.45 ** len(unmatched_entities))
    conflicts = find_conflicts(h, window, full)

    contra_parts: list[float] = []
    for c in conflicts:
        rest, _ = coverage(h, window.stems, exclude=c.tokens)
        q = _clamp((rest - 0.25) / 0.45)
        contra_parts.append(c.strength * q)
        if c.strength * q >= 0.3:
            reasons.append(c.reason)
    contra = _noisy_or(contra_parts)

    entail = _clamp((support - 0.55) / 0.35) * (1.0 - contra)
    neutral = max(0.0, 1.0 - entail - contra)

    if unmatched_numbers and not any(c.kind == "number" for c in conflicts):
        reasons.append("unsupported number(s): " + ", ".join(n.text for n in unmatched_numbers))
    if unmatched_entities and not any(c.kind == "entity" for c in conflicts):
        reasons.append("unsupported entity: " + ", ".join(unmatched_entities))
    if missing and entail < 0.5 and contra < 0.5:
        reasons.append("terms not found in evidence: " + ", ".join(missing[:6]))
    return NLIResult(entail, neutral, contra, reasons).normalized()
