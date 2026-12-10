# Anima-AI

An unofficial educational prototype that combines live computer-vision perception with agentic RAG over a concise Olaf/Frozen knowledge base. It retrieves sourced notes, lets an OpenAI model select controlled tools, and will later connect perception and validated behavior to a movement simulation.

## Current status

- OpenCV image preprocessing and still-image YOLO inference have been run.
- Annotated-image and webcam detection code are present; confirm them on your computer before relying on those flows.
- Source-linked character knowledge documents, a local RAG indexer/retriever, and an OpenAI tool-calling agent are implemented. Build and query the index before launching the agent.
- The prototype is unofficial and is not affiliated with Disney. Knowledge files use short summaries in original wording rather than scripts or songs.

## Setup

Use Python 3.10 or later. From the repository folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first RAG index build downloads the local Sentence Transformers model. OpenAI chat uses API credits; set up an API key only when you are ready to make model calls. Never commit `.env` or paste an API key into source code.

## Build and query the local RAG index

```powershell
python -m rag.index_documents
python -m rag.query "How can Olaf enjoy summer?"
```

The index is written to `data/processed/character_index.npz`, which is ignored by Git. Retrieval runs locally and returns source filenames and headings. The similarity cutoff is an initial heuristic; tune it with evaluation examples before treating it as a reliable abstention boundary.

## Run the OpenAI agent

Copy `.env.example` to `.env`, then edit `.env` and enter your own API key. Keep the `.env` file private; it is ignored by Git.

```powershell
Copy-Item .env.example .env
python -m agent.chat
```

Ask questions about Olaf, the Frozen world, or Anima-AI. Type `/exit` to quit. The agent can call three local tools: retrieve character knowledge, list covered topics, and read documented system capabilities. It reports the source files returned by those tools. The current chat sends the user's question and any retrieved passages to OpenAI; the local embedding model is not an API call.

## Live YOLO webcam

After installing the dependencies, run:

```powershell
python -m computer_vision.live_detection --camera 0
```

Press `q` or `Esc` in the video window to stop. Camera access and detection quality depend on the local device and the model's supported classes.

## Repository map

- `app/` — Streamlit interface.
- `computer_vision/` — image preprocessing, YOLO inference, and visualization.
- `rag/` — Markdown loading, chunking, local embeddings, vector index, and retrieval.
- `agent/` — OpenAI Responses API tool loop and validated local tools.
- `data/character_knowledge/` — source-linked Olaf, world, and system notes.
- `data/processed/` — generated local index and previews; ignored by Git.
- `evaluation/` — planned RAG, agent, vision, and behavior evaluation.
- `docs/architecture.md` — component boundaries.
- `PROJECT_PLAN.md` — roadmap and current project scope.
- `LEARNING_NOTES.md` — daily learning log.
