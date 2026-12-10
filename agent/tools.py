"""Validated local tools available to the character agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag.document_loader import load_markdown_sections
from rag.paths import KNOWLEDGE_DIR, SYSTEM_GUIDE_PATH
from rag.retrieval import CharacterRetriever

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "name": "retrieve_character_knowledge",
        "description": "Search sourced notes about Olaf, the Frozen world, and character abilities. Use this for factual character questions; cite returned source filenames.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A focused knowledge question."},
                "top_k": {"type": "integer", "description": "Number of passages, from 1 to 5."},
            },
            "required": ["query", "top_k"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "list_knowledge_topics",
        "description": "List the knowledge-base documents and section headings. Use this to check what topics are covered before answering.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_system_capabilities",
        "description": "Read the documented implementation status and limitations of the Anima-AI prototype. Use this for questions about what the software can currently do.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
]


class CharacterTools:
    def __init__(self, retriever: CharacterRetriever) -> None:
        self.retriever = retriever

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            return {"error": "Tool arguments must be a JSON object."}

        if name == "retrieve_character_knowledge":
            if set(arguments) != {"query", "top_k"}:
                return {"error": "Expected exactly query and top_k arguments."}
            query = arguments["query"]
            top_k = arguments["top_k"]
            if not isinstance(query, str) or len(query.strip()) < 2:
                return {"error": "query must contain at least two characters."}
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 5:
                return {"error": "top_k must be an integer from 1 to 5."}
            results = self.retriever.search(query.strip(), top_k=top_k)
            if not results:
                return {
                    "found": False,
                    "message": "No sufficiently relevant source passage was found. Do not guess; say the notes do not establish the answer.",
                    "results": [],
                }
            return {
                "found": True,
                "results": [
                    {
                        "text": item.text,
                        "source": item.source,
                        "section": item.heading,
                        "similarity": round(item.score, 4),
                    }
                    for item in results
                ],
            }

        if name == "list_knowledge_topics":
            if arguments:
                return {"error": "This tool takes no arguments."}
            sections = load_markdown_sections(KNOWLEDGE_DIR)
            topics: dict[str, list[str]] = {}
            for section in sections:
                topics.setdefault(section.source, []).append(section.heading)
            return {"topics": topics}

        if name == "get_system_capabilities":
            if arguments:
                return {"error": "This tool takes no arguments."}
            if not SYSTEM_GUIDE_PATH.is_file():
                return {"error": "System capabilities document is unavailable."}
            return {
                "source": SYSTEM_GUIDE_PATH.name,
                "content": SYSTEM_GUIDE_PATH.read_text(encoding="utf-8-sig"),
            }

        return {"error": f"Unknown tool: {name}"}
