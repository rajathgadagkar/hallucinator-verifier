"""Hugging Face transformer NLI backend (optional ``[transformers]`` extra)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from hallucination_verifier.types import NLIResult

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class TransformerNLI:
    """Wraps any sequence-classification model trained on MNLI-style labels.

    Label order is read from the model config (``id2label``) so that models
    such as ``cross-encoder/nli-deberta-v3-*``, ``roberta-large-mnli`` and
    ``MoritzLaurer/*`` all work without extra configuration.
    """

    name = "transformer"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "The transformer backend requires extra dependencies: "
                "pip install 'hallucination-verifier[transformers]'"
            ) from exc
        self._torch: Any = torch
        self.model_name = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model)
        self.model: Any = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        self.batch_size = batch_size
        self.max_length = max_length
        self.index = _label_index(self.model.config.id2label)
        self.name = f"transformer:{model}"

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIResult]:
        torch = self._torch
        results: list[NLIResult] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            enc = self.tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation="only_first",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
            for row in probs:
                e = row[self.index["entailment"]]
                c = row[self.index["contradiction"]]
                n = row[self.index["neutral"]] if "neutral" in self.index else max(0.0, 1.0 - e - c)
                results.append(NLIResult(e, n, c).normalized())
        return results


def _label_index(id2label: dict[Any, str]) -> dict[str, int]:
    index: dict[str, int] = {}
    for idx, label in id2label.items():
        low = str(label).lower()
        if low.startswith("entail"):
            index["entailment"] = int(idx)
        elif low.startswith("contra"):
            index["contradiction"] = int(idx)
        elif low.startswith("neutral") or low.startswith("not_entail"):
            index["neutral"] = int(idx)
    if "entailment" not in index or "contradiction" not in index:
        # Fallback used by the original MNLI checkpoints: contradiction, neutral, entailment.
        index = {"contradiction": 0, "neutral": 1, "entailment": 2}
    return index
