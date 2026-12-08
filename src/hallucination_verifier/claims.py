"""Claim extraction: decompose a response into atomic, verifiable statements.

The default :class:`RuleBasedExtractor` needs no models. It

1. splits text into sentences (with character offsets),
2. strips markdown, discourse markers and citation markers (``[1]``),
3. drops non-factual sentences (questions, pleasantries, meta commentary),
4. splits compound sentences into independent clauses, re-attaching the
   subject to verb-initial fragments ("He was born in Ulm and died in
   Princeton" -> two claims), and
5. resolves sentence-initial pronouns to the most recent subject entity.

:class:`LLMExtractor` delegates decomposition to an LLM for maximum recall.
"""

from __future__ import annotations

import re
from typing import Protocol

from hallucination_verifier.lexicon import STOPWORDS
from hallucination_verifier.llm import ChatClient
from hallucination_verifier.text import Sentence, extract_entities, split_sentences, tokenize
from hallucination_verifier.types import Claim

_CITATION_RE = re.compile(r"\s*\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]")
_TRAILING_CITES_RE = re.compile(r"(?:\s*\[\d+(?:\s*[,\u2013-]\s*\d+)*\])+\s*[.!]?\s*$")
_MARKDOWN_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*\u2022]\s+|\d+[.)]\s+|>\s+)|\*\*|__|`")
_DISCOURSE_RE = re.compile(
    r"^(?:however|moreover|furthermore|additionally|also|in addition|in fact|indeed|notably|importantly|"
    r"overall|in summary|in conclusion|to summarize|to sum up|for example|for instance|specifically|"
    r"interestingly|actually|basically|essentially|finally|first|firstly|second|secondly|third|thirdly|"
    r"lastly|today|historically|according to (?:the )?(?:context|sources?|documents?))\s*,\s*",
    re.IGNORECASE,
)
_NON_FACTUAL_RE = re.compile(
    r"^(?:sure|certainly|of course|absolutely|great question|good question|thanks|thank you|hello|hi|"
    r"i hope|hope this|let me know|feel free|please|here(?:'s| is| are)|below is|in this (?:answer|response)|"
    r"i(?:'m| am) (?:happy|glad)|as an ai|i(?:'d| would) (?:recommend|suggest)|you (?:can|should|may|might))\b",
    re.IGNORECASE,
)
_SPLIT_RE = re.compile(
    r";\s+|,\s+(?:and|but|while|whereas|yet|although)\s+|\s+(?:whereas|while)\s+|\s+(?:and|but)\s+",
    re.IGNORECASE,
)
_PRONOUNS = {
    "he": False, "she": False, "it": False, "they": False,
    "his": True, "her": True, "its": True, "their": True,
}  # fmt: skip
_AUX = frozenset(
    """is are was were has have had will would can could did does do may might must shall should
    became becomes become remains remained won lost led made took gave wrote built founded discovered
    invented died lived served began started received developed created published moved married
    joined left returned became contains includes covers lies sits flows runs""".split()
)


def _verbish(word: str) -> bool:
    w = word.lower()
    if w in _AUX:
        return True
    return len(w) > 4 and w.endswith("ed") and w not in STOPWORDS


def _subject(text: str) -> str | None:
    """Words before the first verb-like token (a crude subject NP)."""
    words = text.split()
    for i, w in enumerate(words):
        if i > 0 and _verbish(w.strip(",.;:")):
            return " ".join(words[:i])
    return None


class ClaimExtractor(Protocol):
    def extract(self, text: str) -> list[Claim]: ...


class RuleBasedExtractor:
    """Fast deterministic claim extractor (no models required)."""

    def __init__(self, split_compound: bool = True, resolve_pronouns: bool = True, min_words: int = 3) -> None:
        self.split_compound = split_compound
        self.resolve_pronouns = resolve_pronouns
        self.min_words = min_words

    def extract(self, text: str) -> list[Claim]:
        claims: list[Claim] = []
        last_entity: str | None = None
        for sent in split_sentences(text):
            raw = sent.text
            tail = _TRAILING_CITES_RE.search(raw)
            end_cites = tuple(_parse_citations(tail.group(0))) if tail else ()
            body = _DISCOURSE_RE.sub("", _MARKDOWN_RE.sub("", raw).strip()).strip()
            plain = _CITATION_RE.sub("", body).strip()
            if not plain or plain.endswith("?") or plain.endswith(":") or _NON_FACTUAL_RE.match(plain):
                continue
            parts = self._split(body) if self.split_compound else [(body, body)]
            for part, fragment in parts:
                citations = tuple(_parse_citations(part)) or end_cites
                part = _CITATION_RE.sub("", part).strip(" ,;")
                fragment = _CITATION_RE.sub("", fragment).strip(" ,;")
                if not part:
                    continue
                part = part[0].upper() + part[1:]
                if not part.endswith((".", "!")):
                    part += "."
                if len(tokenize(part)) < self.min_words:
                    continue
                original = part
                if self.resolve_pronouns and last_entity:
                    part = _resolve(part, last_entity)
                start, end = _locate(text, sent.start, sent.end, fragment)
                claims.append(
                    Claim(
                        text=part,
                        start=start,
                        end=end,
                        index=len(claims),
                        sentence=_CITATION_RE.sub("", raw).strip(),
                        original=original if original != part else None,
                        citations=citations,
                    )
                )
                ent = _subject_entity(part)
                if ent:
                    last_entity = ent
        return claims

    def _split(self, body: str) -> list[tuple[str, str]]:
        """Return ``(claim_text, fragment_in_source)`` pairs."""
        subject = _subject(_CITATION_RE.sub("", body))
        pieces = _SPLIT_RE.split(body)
        if len(pieces) == 1:
            return [(body, body)]
        merged: list[tuple[str, str]] = [(pieces[0], pieces[0])]
        for piece in pieces[1:]:
            words = piece.split()
            first = words[0].lower() if words else ""
            if len(words) >= 3 and _verbish(first) and subject:
                merged.append((f"{subject} {piece}", piece))
            elif len(words) >= 3 and (first in _PRONOUNS or any(_verbish(w) for w in words[1:4])):
                merged.append((piece, piece))
            else:
                # list item or short fragment: keep attached to the previous clause
                text, frag = merged[-1]
                merged[-1] = (f"{text} and {piece}", f"{frag} and {piece}")
        return merged


def _parse_citations(sentence: str) -> list[int]:
    out: list[int] = []
    for m in _CITATION_RE.finditer(sentence):
        for chunk in re.split(r"\s*,\s*", m.group(1)):
            if re.search(r"[\u2013-]", chunk):
                a, b = re.split(r"\s*[\u2013-]\s*", chunk)[:2]
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(chunk))
    return sorted(set(out))


def _resolve(part: str, entity: str) -> str:
    m = re.match(r"^(\w+)\b", part)
    if not m:
        return part
    word = m.group(1).lower()
    if word not in _PRONOUNS:
        return part
    if word == "it" and re.match(
        r"^it\s+(?:is|was)\s+(?:\w+\s+)?(?:that|to|believed|said|thought|known)\b", part, re.I
    ):
        return part
    replacement = entity + "'s" if _PRONOUNS[word] else entity
    return replacement + part[m.end() :]


def _subject_entity(claim: str) -> str | None:
    subj = _subject(claim) or claim
    ents = extract_entities(subj)
    if ents:
        return _titlecase_from(claim, ents[0])
    return None


def _titlecase_from(text: str, entity_lower: str) -> str:
    idx = text.lower().find(entity_lower)
    if idx >= 0:
        return text[idx : idx + len(entity_lower)]
    return entity_lower.title()


def _locate(text: str, s_start: int, s_end: int, part: str) -> tuple[int, int]:
    """Best-effort character span of ``part`` inside the original sentence."""
    seg = text[s_start:s_end]
    probe = part.rstrip(".!").strip()
    idx = seg.lower().find(probe.lower()[: max(8, len(probe) // 2)])
    if idx >= 0:
        end = seg.lower().find(probe.lower()[-12:], idx)
        end = end + len(probe[-12:]) if end >= 0 else s_end - s_start
        return s_start + idx, min(s_end, s_start + max(end, idx + 1))
    return s_start, s_end


LLM_SYSTEM_PROMPT = """Decompose the user's text into a list of atomic, self-contained factual claims.
Rules: one fact per claim; replace pronouns with the entities they refer to; keep numbers, dates and
names exactly as written; skip opinions, questions, greetings and meta commentary.
Respond with a JSON array of strings only."""


class LLMExtractor:
    """Use an LLM to decompose text into atomic claims (higher recall)."""

    def __init__(self, client: ChatClient | None = None, fallback: ClaimExtractor | None = None) -> None:
        self.client = client or ChatClient()
        self.fallback = fallback or RuleBasedExtractor()

    def extract(self, text: str) -> list[Claim]:
        try:
            data = self.client.complete_json(LLM_SYSTEM_PROMPT, text)
            items = [str(x).strip() for x in data if str(x).strip()] if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            items = []
        if not items:
            return self.fallback.extract(text)
        sentences = split_sentences(text)
        claims: list[Claim] = []
        for i, item in enumerate(items):
            sent = _best_sentence(item, sentences)
            claims.append(
                Claim(
                    text=item,
                    start=sent.start if sent else 0,
                    end=sent.end if sent else len(text),
                    index=i,
                    sentence=sent.text if sent else "",
                    citations=tuple(_parse_citations(sent.text)) if sent else (),
                )
            )
        return claims


def _best_sentence(item: str, sentences: list[Sentence]) -> Sentence | None:
    target = set(tokenize(item)) - STOPWORDS
    best: Sentence | None = None
    best_score = 0.0
    for s in sentences:
        toks = set(tokenize(s.text)) - STOPWORDS
        score = len(target & toks) / (len(target) or 1)
        if score > best_score:
            best, best_score = s, score
    return best


def extract_claims(
    text: str, split_compound: bool = True, resolve_pronouns: bool = True, min_words: int = 3
) -> list[Claim]:
    """Convenience wrapper around :class:`RuleBasedExtractor`."""
    return RuleBasedExtractor(split_compound, resolve_pronouns, min_words).extract(text)
