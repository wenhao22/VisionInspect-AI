# Anima-AI architecture

## Current flow

```text
Olaf/Frozen source notes (Markdown)
                 |
                 v
       Load and split by headings
                 |
                 v
     Local Sentence Transformer embeddings
                 |
                 v
      NumPy cosine-similarity index
                 |
       retrieve_character_knowledge
                 |
User question -> OpenAI Responses API agent <-> local tool registry
                          |
           list_knowledge_topics / get_system_capabilities
```

The index and embeddings stay on the local machine. The OpenAI agent receives the user's question and tool results, including retrieved text, to compose a grounded answer. The agent is instructed to cite source filenames and abstain when the retrieval tool finds no sufficiently similar passage.

## RAG responsibilities

- `rag/document_loader.py` reads Markdown sections and keeps source filenames/headings.
- `rag/chunking.py` creates bounded chunks with section context and overlap for long paragraphs.
- `rag/embeddings.py` embeds documents and queries with a local Sentence Transformers model.
- `rag/vector_store.py` saves/loads embeddings and chunk metadata in a small `.npz` file.
- `rag/retrieval.py` ranks passages by cosine similarity and returns source-linked results.
- `rag/index_documents.py` builds the index; `rag/query.py` provides a local retrieval-only CLI.

## Agent responsibilities

`agent/tools.py` defines JSON-schema tools and validates every tool name and argument before local execution. The current tools search knowledge, list covered topics, and read the system capability note. `agent/openai_agent.py` uses the OpenAI Responses API function-call loop and sends tool outputs back to the model. `agent/chat.py` provides a small terminal chat.

Later, perception and behavior tools can be added as separate interfaces. A future behavior tool should accept only a small intent allowlist; deterministic behavior/control code must validate actions and map them to bounded simulated movement. The LLM must not issue arbitrary motor signals.

## Data and privacy boundaries

The knowledge base contains concise, original summaries with source links. It should not contain copied scripts, long dialogue, or song lyrics. The local index is generated under `data/processed/` and ignored by Git. OpenAI API requests include user questions and retrieved passages; do not add secrets or unnecessary personal/camera data to prompts.
