"""Load Markdown knowledge files as heading-aware sections."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentSection:
    source: str
    heading: str
    text: str


def load_markdown_sections(directory: str | Path) -> list[DocumentSection]:
    """Read Markdown files and preserve each section's heading and filename."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Knowledge directory not found: {root}")

    sections: list[DocumentSection] = []
    for path in sorted(root.glob("*.md")):
        content = path.read_text(encoding="utf-8-sig")
        current_heading = path.stem.replace("_", " ")
        body: list[str] = []

        def save_section() -> None:
            text = "\n".join(body).strip()
            if text:
                sections.append(
                    DocumentSection(
                        source=path.name,
                        heading=current_heading,
                        text=text,
                    )
                )

        for line in content.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("#"):
                save_section()
                current_heading = stripped.lstrip("#").strip() or path.stem
                body = []
            else:
                body.append(line)
        save_section()

    if not sections:
        raise ValueError(f"No non-empty Markdown sections found in {root}")
    return sections

