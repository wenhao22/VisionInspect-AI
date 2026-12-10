"""Split Markdown sections into source-preserving text chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .document_loader import DocumentSection


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    text: str
    source: str
    heading: str


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + max_chars // 2:
                end = boundary
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [piece for piece in pieces if piece]


def chunk_sections(
    sections: list[DocumentSection], max_chars: int = 900, overlap: int = 120
) -> list[TextChunk]:
    """Pack paragraphs into chunks, repeating the section title for context."""
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be non-negative and smaller than max_chars")

    chunks: list[TextChunk] = []
    for section in sections:
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", section.text)
            if paragraph.strip()
        ]
        current: list[str] = []
        current_length = 0

        def save_current() -> None:
            nonlocal current, current_length
            if current:
                body = "\n\n".join(current)
                chunks.append(
                    TextChunk(
                        chunk_id=f"{section.source}::{len(chunks)}",
                        text=f"{section.heading}\n\n{body}",
                        source=section.source,
                        heading=section.heading,
                    )
                )
                current = []
                current_length = 0

        for paragraph in paragraphs:
            if len(paragraph) > max_chars:
                save_current()
                for piece in _split_long_text(paragraph, max_chars, overlap):
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{section.source}::{len(chunks)}",
                            text=f"{section.heading}\n\n{piece}",
                            source=section.source,
                            heading=section.heading,
                        )
                    )
                continue

            added_length = len(paragraph) + (2 if current else 0)
            if current and current_length + added_length > max_chars:
                save_current()
                added_length = len(paragraph)
            current.append(paragraph)
            current_length += added_length
        save_current()

    return chunks
