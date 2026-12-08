"""Evidence retrieval over caller-supplied reference documents.

Documents are chunked into overlapping sentence windows and indexed with two
complementary sparse retrievers, fused with Reciprocal Rank Fusion (RRF):

* **BM25** over stemmed content words - precise lexical matching.
* **Character n-gram TF-IDF** - robust to morphology, typos and compounds.

An optional dense retriever (``sentence-transformers``) can be added to the
fusion with ``dense_model=...``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hallucination_verifier.text import normalize, split_sentences, stem, tokenize
from hallucination_verifier.types import Evidence


@dataclass(frozen=True)
class Chunk:
    text: str
    source: int
    start: int
    end: int


def chunk_documents(documents: Sequence[str], window: int = 3, stride: int = 2) -> list[Chunk]:
    """Split documents into overlapping windows of ``window`` sentences."""
    chunks: list[Chunk] = []
    window = max(1, window)
    stride = max(1, min(stride, window))
    for source, doc in enumerate(documents):
        sents = split_sentences(doc)
        if not sents:
            continue
        if len(sents) <= window:
            chunks.append(Chunk(doc[sents[0].start : sents[-1].end], source, sents[0].start, sents[-1].end))
            continue
        i = 0
        while i < len(sents):
            group = sents[i : i + window]
            chunks.append(Chunk(doc[group[0].start : group[-1].end], source, group[0].start, group[-1].end))
            if i + window >= len(sents):
                break
            i += stride
    return chunks


def _terms(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]


class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in set(query):
                f = d.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1))
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out.append(s)
        return out


class CharNgramTfidf:
    def __init__(self, docs: Sequence[str], n: int = 4) -> None:
        self.n = n
        grams = [self._grams(d) for d in docs]
        df: Counter[str] = Counter()
        for g in grams:
            df.update(g.keys())
        total = len(docs)
        self.idf = {t: math.log((1 + total) / (1 + f)) + 1 for t, f in df.items()}
        self.vecs = [self._weigh(g) for g in grams]

    def _grams(self, text: str) -> Counter[str]:
        t = " " + " ".join(tokenize(normalize(text))) + " "
        return Counter(t[i : i + self.n] for i in range(max(0, len(t) - self.n + 1)))

    def _weigh(self, grams: Counter[str]) -> dict[str, float]:
        vec = {g: (1 + math.log(c)) * self.idf.get(g, 1.0) for g, c in grams.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    def scores(self, query: str) -> list[float]:
        q = self._weigh(self._grams(query))
        return [sum(w * d.get(g, 0.0) for g, w in q.items()) for d in self.vecs]


class DenseIndex:  # pragma: no cover - optional dependency
    def __init__(self, docs: Sequence[str], model: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Dense retrieval requires: pip install 'hallucination-verifier[transformers]'"
            ) from exc
        self.model: Any = SentenceTransformer(model)
        self.emb: Any = self.model.encode(list(docs), normalize_embeddings=True)

    def scores(self, query: str) -> list[float]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return [float(x) for x in self.emb @ q]


def _rank(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


class HybridRetriever:
    """BM25 + char-n-gram (+ optional dense) retrieval with RRF fusion."""

    def __init__(
        self,
        documents: Sequence[str] | str,
        window: int = 3,
        stride: int = 2,
        dense_model: str | None = None,
        rrf_k: int = 60,
    ) -> None:
        docs = [documents] if isinstance(documents, str) else [d for d in documents if d and d.strip()]
        self.documents = docs
        self.chunks = chunk_documents(docs, window=window, stride=stride)
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25([_terms(t) for t in texts])
        self.char = CharNgramTfidf(texts)
        self.dense = DenseIndex(texts, dense_model) if dense_model and texts else None
        self.rrf_k = rrf_k

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 3, sources: Sequence[int] | None = None) -> list[Evidence]:
        if not self.chunks:
            return []
        allowed = set(sources) if sources is not None else None
        rankings = [_rank(self.bm25.scores(_terms(query))), _rank(self.char.scores(query))]
        if self.dense is not None:
            rankings.append(_rank(self.dense.scores(query)))
        fused: dict[int, float] = {}
        for ranking in rankings:
            for pos, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + pos + 1)
        order = sorted(fused, key=lambda i: -fused[i])
        out: list[Evidence] = []
        for idx in order:
            c = self.chunks[idx]
            if allowed is not None and c.source not in allowed:
                continue
            out.append(Evidence(c.text, c.source, c.start, c.end, fused[idx]))
            if len(out) >= k:
                break
        return out
