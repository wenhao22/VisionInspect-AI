"""Retrieve source-linked character knowledge with cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import TextEmbedder
from .paths import INDEX_PATH
from .vector_store import load_index


@dataclass(frozen=True)
class SearchResult:
    text: str
    source: str
    heading: str
    score: float


class CharacterRetriever:
    def __init__(
        self,
        index_path: str | Path = INDEX_PATH,
        min_score: float = 0.25,
    ) -> None:
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        self.index = load_index(index_path)
        self.embedder = TextEmbedder(self.index.model_name)
        self.min_score = min_score

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10")

        query_vector = self.embedder.embed_query(query)
        scores = self.index.embeddings @ query_vector
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        matches: list[SearchResult] = []
        for index in ranked_indices:
            score = float(scores[index])
            if score < self.min_score:
                continue
            chunk = self.index.chunks[int(index)]
            matches.append(
                SearchResult(
                    text=chunk.text,
                    source=chunk.source,
                    heading=chunk.heading,
                    score=score,
                )
            )
        return matches
