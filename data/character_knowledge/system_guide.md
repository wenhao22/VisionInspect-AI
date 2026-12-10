# Anima-AI — prototype capabilities and limits

## Project status

This is an unofficial educational prototype inspired by Olaf and the Frozen setting. It is not affiliated with or endorsed by Disney.

## Implemented or present in the codebase

- OpenCV image loading and basic preprocessing.
- Pretrained YOLO image inference has been run on a sample image.
- Code exists to draw detections and save an annotated image; confirm it by running the command before claiming it works end to end.
- Code exists for live webcam YOLO detection; confirm it on the target computer before claiming camera support.
- A local Markdown-to-vector RAG pipeline and OpenAI tool-calling agent exist in code; build the index and run the agent before claiming verified behavior.

## Not yet verified or implemented

- Quality of character-knowledge retrieval and the similarity cutoff.
- OpenAI tool selection and grounded answer behavior with a configured API key.
- Persistent or multi-frame person tracking.
- Face detection, face recognition, speech input/output, and physical movement.

## Grounding rules for the future agent

- Use character knowledge documents for claims about Frozen canon and show source filenames.
- Use this document only for claims about Anima-AI implementation status.
- Do not describe fictional Olaf abilities as features of this software.
- If retrieved material does not answer a question, say the available notes do not establish the answer.
