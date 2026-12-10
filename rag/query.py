"""Search the local character knowledge index from the command line."""

from __future__ import annotations

import argparse

from .retrieval import CharacterRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Olaf's local knowledge base.")
    parser.add_argument("query", nargs="+", help="Question or search phrase")
    parser.add_argument("--top-k", type=int, default=3, help="Maximum passages to show")
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.25,
        help="Initial cosine-similarity cutoff; tune using evaluation examples",
    )
    args = parser.parse_args()

    retriever = CharacterRetriever(min_score=args.min_score)
    results = retriever.search(" ".join(args.query), top_k=args.top_k)
    if not results:
        print("No sufficiently relevant passage found in the knowledge base.")
        return

    for number, result in enumerate(results, start=1):
        print(f"[{number}] {result.source} — {result.heading} (score={result.score:.3f})")
        print(result.text)
        print()


if __name__ == "__main__":
    main()
