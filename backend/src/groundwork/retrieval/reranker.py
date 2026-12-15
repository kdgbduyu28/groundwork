"""Cross-encoder reranking via fastembed (local ONNX, no API key, no per-token cost).

The hybrid arms optimise recall — cast a wide net of `retrieval_candidates`. A
bi-encoder (the dense arm) scores query and chunk independently, so it can't
see how they interact. A cross-encoder reads the (query, chunk) pair together
and is markedly better at precision at the very top, which is what the generator
actually consumes. It's too slow to run over the whole corpus, but perfect for
re-scoring a fused shortlist of 40.

The model (~0.1GB of ONNX weights) downloads once into `model_cache_dir` and
loads lazily on first `rerank`, mirroring `ingest.embed.Embedder`.
"""

from __future__ import annotations

import threading

from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker:
    """Thin wrapper over fastembed's TextCrossEncoder, loaded on first `rerank`."""

    def __init__(self, model_name: str, cache_dir: str) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: TextCrossEncoder | None = None
        self._lock = threading.Lock()

    def load(self) -> TextCrossEncoder:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = TextCrossEncoder(
                        model_name=self._model_name, cache_dir=self._cache_dir
                    )
        return self._model

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Score each document against the query; higher is more relevant.

        Scores are returned in the same order as `documents` (they are logits,
        not probabilities — only their ordering is meaningful).
        """
        if not documents:
            return []
        return list(self.load().rerank(query, documents))
