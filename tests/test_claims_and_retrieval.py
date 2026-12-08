"""Tests for claim extraction and hybrid retrieval."""

from __future__ import annotations

import json
from typing import Any

from hallucination_verifier.claims import LLMExtractor, extract_claims
from hallucination_verifier.llm import ChatClient
from hallucination_verifier.retrieval import HybridRetriever, chunk_documents


def test_extract_claims_splits_compound_resolves_pronouns_and_parses_citations() -> None:
    text = (
        "Sure! Here is a summary:\n\n"
        "**Albert Einstein** was born in Ulm in 1879 [1] and died in Princeton in 1955 [2]. "
        "He developed relativity and won the Nobel Prize in 1921 [2, 3]. "
        "His wife was Mileva Marić [1-2]. "
        "Would you like to know more?"
    )
    claims = extract_claims(text)
    texts = [c.text for c in claims]
    assert "Albert Einstein was born in Ulm in 1879." in texts
    assert "Albert Einstein died in Princeton in 1955." in texts
    assert "Albert Einstein developed relativity." in texts
    assert "Albert Einstein won the Nobel Prize in 1921." in texts
    assert "Albert Einstein's wife was Mileva Marić." in texts
    assert not any("Sure" in t or "Would you" in t for t in texts)
    assert claims[0].citations == (1,)
    assert claims[1].citations == (2,)
    assert claims[2].citations == (2, 3)
    assert claims[4].citations == (1, 2)


def test_extract_claims_preserves_pleonastic_it_and_lists() -> None:
    text = "Einstein liked apples, pears, and oranges. It is widely believed that he failed math."
    claims = extract_claims(text)
    assert len(claims) == 2
    assert "apples" in claims[0].text and "oranges" in claims[0].text
    assert claims[1].text.startswith("It is widely believed")


def test_llm_extractor_success_and_fallback() -> None:
    def ok_transport(_url: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> dict[str, Any]:
        return {"choices": [{"message": {"content": json.dumps(["Mars has two moons.", "Phobos is a moon."])}}]}

    client = ChatClient(model="mock", transport=ok_transport)
    claims = LLMExtractor(client=client).extract("Mars has two moons, including Phobos.")
    assert [c.text for c in claims] == ["Mars has two moons.", "Phobos is a moon."]

    def bad_transport(_url: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> dict[str, Any]:
        raise RuntimeError("network down")

    fallback_claims = LLMExtractor(client=ChatClient(model="mock", transport=bad_transport)).extract(
        "Mars has two moons."
    )
    assert len(fallback_claims) == 1
    assert "Mars has two moons" in fallback_claims[0].text


def test_chunk_documents_and_hybrid_retriever() -> None:
    docs = [
        "Python was created by Guido van Rossum. It was released in 1991. It emphasizes readability. "
        "Python supports multiple paradigms.",
        "Rust was created by Graydon Hoare. It focuses on memory safety without a garbage collector.",
    ]
    chunks = chunk_documents(docs, window=2, stride=1)
    assert len(chunks) >= 3
    retriever = HybridRetriever(docs, window=2, stride=1)
    hits = retriever.search("Who created Rust?", k=2)
    assert hits[0].source == 1
    assert "Graydon Hoare" in hits[0].text

    filtered = retriever.search("Who created Rust?", k=2, sources=[0])
    assert all(h.source == 0 for h in filtered)
