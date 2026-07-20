"""Hybrid retrieval: dense + lexical arms, RRF fusion, cross-encoder rerank."""

from groundwork.retrieval.retriever import HybridRetriever
from groundwork.retrieval.types import RetrievalResult, RetrievedChunk

__all__ = ["HybridRetriever", "RetrievalResult", "RetrievedChunk"]
