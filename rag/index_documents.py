"""Build the local character knowledge index."""

from __future__ import annotations

from .chunking import chunk_sections
from .document_loader import load_markdown_sections
from .embeddings import TextEmbedder
from .paths import DEFAULT_EMBEDDING_MODEL, INDEX_PATH, KNOWLEDGE_DIR
from .vector_store import save_index


def main() -> None:
    sections = load_markdown_sections(KNOWLEDGE_DIR)
    chunks = chunk_sections(sections)
    embedder = TextEmbedder(DEFAULT_EMBEDDING_MODEL)
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
    save_index(INDEX_PATH, chunks, embeddings, embedder.model_name)

    source_count = len({section.source for section in sections})
    print(f"Indexed {source_count} Markdown files into {len(chunks)} chunks.")
    print(f"Embedding model: {embedder.model_name}")
    print(f"Index saved to: {INDEX_PATH}")


if __name__ == "__main__":
    main()
