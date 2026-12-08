"""Tests for text utilities and offline lexical NLI."""

from __future__ import annotations

from hallucination_verifier.lexical import lexical_nli
from hallucination_verifier.text import extract_entities, extract_numbers, split_sentences, stem, tokenize
from hallucination_verifier.types import Label


def test_split_sentences_preserves_offsets_and_abbreviations() -> None:
    text = "Dr. Smith arrived at 3.5 p.m. in Washington. He met J. K. Rowling!\n- item one\n- item two"
    sents = split_sentences(text)
    assert [s.text for s in sents] == [
        "Dr. Smith arrived at 3.5 p.m. in Washington.",
        "He met J. K. Rowling!",
        "- item one",
        "- item two",
    ]
    for s in sents:
        assert text[s.start : s.end] == s.text


def test_tokenize_and_stem() -> None:
    assert tokenize("Einstein's theory, 1905!") == ["einstein", "theory", "1905"]
    assert stem("invented") == stem("inventing")
    assert stem("won") == stem("win")
    assert stem("countries") == stem("country")


def test_extract_numbers_variants() -> None:
    text = "About 3.2 million users joined in 2024, up 15% from twenty-five thousand in the 3rd quarter."
    nums = extract_numbers(text)
    values = [(n.value, n.kind, n.approximate) for n in nums]
    assert (3_200_000.0, "quantity", True) in values
    assert (2024.0, "year", False) in values
    assert (15.0, "percent", False) in values
    assert (25_000.0, "quantity", False) in values
    assert (3.0, "ordinal", False) in values


def test_approximate_number_matching() -> None:
    a = extract_numbers("approximately 15%")[0]
    b = extract_numbers("14.8%")[0]
    c = extract_numbers("25%")[0]
    assert a.matches(b)
    assert not a.matches(c)


def test_extract_entities() -> None:
    ents = extract_entities("Albert Einstein was born in Ulm in the Kingdom of Württemberg. However, he moved.")
    assert "albert einstein" in ents
    assert "ulm" in ents
    assert "kingdom of württemberg" in ents
    assert "however" not in ents


def test_lexical_nli_supported_and_conflicts() -> None:
    ctx = (
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
        "It was completed in 1889 and stands 330 metres tall. "
        "It is the tallest structure in Paris."
    )
    assert lexical_nli(ctx, "The Eiffel Tower is in Paris.").label == Label.SUPPORTED
    assert lexical_nli(ctx, "The Eiffel Tower is located in France.").label == Label.SUPPORTED

    num_err = lexical_nli(ctx, "The Eiffel Tower was completed in 1887.")
    assert num_err.label == Label.CONTRADICTED
    assert any("number mismatch" in r for r in num_err.reasons)

    ent_err = lexical_nli(ctx, "The Eiffel Tower is in Berlin.")
    assert ent_err.label == Label.CONTRADICTED
    assert any("entity mismatch" in r for r in ent_err.reasons)

    neg_err = lexical_nli(ctx, "The Eiffel Tower is not in Paris.")
    assert neg_err.label == Label.CONTRADICTED
    assert any("negation mismatch" in r for r in neg_err.reasons)

    ant_err = lexical_nli(ctx, "The Eiffel Tower is the shortest structure in Paris.")
    assert ant_err.label == Label.CONTRADICTED
    assert any("opposite meaning" in r for r in ant_err.reasons)

    unver = lexical_nli(ctx, "The Eiffel Tower serves croissants on the top floor.")
    assert unver.label != Label.SUPPORTED


def test_lexical_nli_generic_entity_suffix_not_false_match() -> None:
    ctx = "The Mona Lisa is displayed at the Louvre Museum in Paris."
    res = lexical_nli(ctx, "The Mona Lisa is displayed at the Prado Museum.")
    assert res.label == Label.CONTRADICTED


def test_lexical_nli_empty_inputs() -> None:
    res = lexical_nli("", "Some claim.")
    assert res.label == Label.UNVERIFIABLE
    assert res.neutral == 1.0
