"""Save and load the small local NumPy vector index."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunking import TextChunk


@dataclass(frozen=True)
class VectorIndex:
    chunks: list[TextChunk]
    embeddings: np.ndarray
    model_name: str


def save_index(
    path: str | Path,
    chunks: list[TextChunk],
    embeddings: np.ndarray,
    model_name: str,
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have exactly one embedding")
    if not chunks:
        raise ValueError("Cannot save an empty vector index")

    index_path = Path(path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": model_name,
        "chunks": [asdict(chunk) for chunk in chunks],
    }
    np.savez_compressed(
        index_path,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )


def load_index(path: str | Path) -> VectorIndex:
    index_path = Path(path)
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Vector index not found: {index_path}. Build it with "
            "`python -m rag.index_documents`."
        )

    with np.load(index_path, allow_pickle=False) as saved:
        embeddings = np.asarray(saved["embeddings"], dtype=np.float32)
        metadata = json.loads(str(saved["metadata"].item()))

    chunks = [TextChunk(**item) for item in metadata["chunks"]]
    if embeddings.ndim != 2 or len(embeddings) != len(chunks):
        raise ValueError(f"Invalid vector index: {index_path}")
    return VectorIndex(chunks=chunks, embeddings=embeddings, model_name=metadata["model_name"])
