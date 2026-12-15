"""Dense embeddings via fastembed (local ONNX, no API key, no per-token cost).

The model (~0.4GB of ONNX weights) is downloaded once into `model_cache_dir`
and loaded lazily on first use, so importing this module — and the unit tests
that don't embed — stays cheap.
"""

from __future__ import annotations

import threading

import numpy as np
from fastembed import TextEmbedding


class Embedder:
    """Thin wrapper over fastembed's TextEmbedding, loaded on first `embed`.

    Loading is guarded by a lock: the API runs graph nodes in worker threads,
    and two first requests racing would otherwise each load (and on a fresh
    machine, download) the weights. Inference itself is thread-safe in ONNX.
    """

    def __init__(self, model_name: str, cache_dir: str) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def load(self) -> TextEmbedding:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = TextEmbedding(
                        model_name=self._model_name, cache_dir=self._cache_dir
                    )
        return self._model

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Embed a batch of passages into float32 vectors (for indexing)."""
        model = self.load()
        return [np.asarray(v, dtype=np.float32) for v in model.embed(texts)]

    def embed_query(self, texts: list[str]) -> list[np.ndarray]:
        """Embed search queries.

        bge models are asymmetric: they prepend a retrieval instruction to
        queries but not to passages, so a query must go through `query_embed`
        rather than `embed` to land in the same space as the indexed chunks.
        """
        model = self.load()
        return [np.asarray(v, dtype=np.float32) for v in model.query_embed(texts)]
