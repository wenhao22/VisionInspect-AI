# VisionInspect AI

A learning project for a visual inspection assistant that combines computer vision, inspection guidance retrieval, and a tool-using LLM. The vision model will report detections; deterministic application code will handle preliminary severity and status; retrieved documents will provide supporting guidance. An LLM will explain evidence without making unsupported inspection decisions.

## Current status

This repository currently contains the Day 1 project skeleton. The inference, retrieval, and agent components will be added incrementally as the project progresses. No model results or evaluation metrics are claimed yet.

## Setup

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, run the app with the environment's executable directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

## Run

```powershell
streamlit run app/main.py
```

The initial UI is a placeholder. Image upload and inspection functionality will be introduced in later project stages.

## Try the OpenCV preprocessing step

Place a supported image in `data/sample_images/`, then run:

```powershell
python -m computer_vision.preprocessing data/sample_images/your_image.jpg --output data/processed/your_image_gray.png
```

The script prints the image dimensions, NumPy array shape, data type, and OpenCV channel order, then saves a grayscale preview. Generated previews under `data/processed/` are ignored by Git.

## Repository map

- `app/` — Streamlit user interface.
- `computer_vision/` — image processing, detection, and CV evaluation.
- `rag/` — inspection document loading, indexing, and retrieval.
- `agent/` — tool definitions and orchestration.
- `evaluation/` — repeatable component and workflow evaluations.
- `data/` — project documents and sample inputs; do not commit restricted or unlicensed data.
- `models/` — model weights, which are ignored by Git.
- `reports/` — generated inspection reports, ignored by Git.
- `docs/` — design notes and architecture.
- `PROJECT_PLAN.md` — the 30-day build plan.
- `LEARNING_NOTES.md` — daily learning log.

See [docs/architecture.md](docs/architecture.md) for the initial component boundaries and [PROJECT_PLAN.md](PROJECT_PLAN.md) for the staged roadmap.
