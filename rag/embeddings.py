"""Local sentence embeddings for the small character knowledge base."""

from __future__ import annotations

import numpy as np

from .paths import DEFAULT_EMBEDDING_MODEL


class TextEmbedder:
    """Wrap Sentence Transformers and return normalized float32 vectors."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Sentence Transformers is missing. Install requirements with "
                "`pip install -r requirements.txt`."
            ) from error

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot embed an empty document list")
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector[0], dtype=np.float32)
