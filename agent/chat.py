"""Interactive command-line chat for the Anima-AI knowledge agent."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAIError

from rag.paths import INDEX_PATH, PROJECT_ROOT
from rag.retrieval import CharacterRetriever

from .openai_agent import OpenAICharacterAgent


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is missing. Copy .env.example to .env and add your API key."
        )
    if not Path(INDEX_PATH).is_file():
        raise SystemExit("Knowledge index is missing. Build it first: python -m rag.index_documents")

    retriever = CharacterRetriever()
    agent = OpenAICharacterAgent(retriever)
    history: list[dict[str, str]] = []
    print("Anima-AI knowledge chat. Ask about Olaf, the Frozen world, or the prototype.")
    print("Type /exit to quit. OpenAI API calls may use your account's API credits.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.lower() in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if not question:
            continue

        try:
            reply = agent.answer(question, history=history[-8:])
        except OpenAIError as error:
            print(f"OpenAI API error: {error}")
            continue
        except (ValueError, RuntimeError) as error:
            print(f"Agent error: {error}")
            continue

        print(f"\nAnima-AI: {reply.text}")
        if reply.sources:
            print("Sources: " + ", ".join(reply.sources))
        if reply.tools_used:
            print("Tools used: " + ", ".join(reply.tools_used))
        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply.text},
            ]
        )


if __name__ == "__main__":
    main()
