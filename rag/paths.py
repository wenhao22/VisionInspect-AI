"""Shared paths used by the character knowledge pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "character_knowledge"
INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "character_index.npz"
SYSTEM_GUIDE_PATH = KNOWLEDGE_DIR / "system_guide.md"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
