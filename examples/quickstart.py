"""Quickstart examples demonstrating every mode of hallucination_verifier."""

from __future__ import annotations

from hallucination_verifier import Detector, coverage_score, detect


def main() -> None:
    print("=== 1. Grounded verification (RAG + NLI + targeted fact checks) ===")
    context = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
        "It was completed in 1889 as the centerpiece of the 1889 World's Fair and stands 330 metres tall."
    )
    response = "The Eiffel Tower is located in Paris, France. It was completed in 1887 and stands 330 metres tall."
    report = detect(response, context=context)
    print(report.to_text())

    print("\n=== 2. Citation verification (ALCE-style) ===")
    sources = [
        "Python was created by Guido van Rossum and first released in 1991.",
        "Rust was designed by Graydon Hoare and reached version 1.0 in 2015.",
    ]
    cited = "Python was released in 1991 [1]. Rust was created by Guido van Rossum [2]."
    cite_report = detect(cited, sources=sources)
    print(cite_report.to_text())

    print("\n=== 3. Reference-free self-consistency (SelfCheck) ===")
    primary = "Marie Curie was born in Warsaw in 1867. She won the Nobel Prize in Literature in 1911."
    samples = [
        "Marie Curie was born in Warsaw in 1867. She won the Nobel Prize in Chemistry in 1911.",
        "Born in Warsaw in 1867, Marie Curie received the 1911 Nobel Prize in Chemistry.",
        "Marie Curie, born in Warsaw in 1867, was awarded the Nobel Prize in Chemistry in 1911.",
    ]
    sc_report = detect(primary, samples=samples)
    print(sc_report.to_text())

    print("\n=== 4. Coverage & omission risk ===")
    evidence = [
        "The drug reduced symptoms by 40% in the trial.",
        "Side effects included nausea in 12% of patients.",
        "The trial lasted 6 months with 500 participants.",
    ]
    cov = coverage_score("The drug reduced symptoms by 40% in the trial.", evidence)
    print(f"coverage={cov.coverage:.0%}, omission_risk={cov.omission_risk:.0%}, missing={len(cov.missing)}")

    print("\n=== 5. Combined pipeline with HTML export ===")
    det = Detector(compute_coverage=True)
    full = det.detect(response, context=context)
    print(f"Generated {len(full.to_html())} bytes of self-contained HTML.")


if __name__ == "__main__":
    main()
