# Initial architecture

The project keeps four responsibilities separate:

1. **Computer vision** receives an image and returns model detections such as labels, confidence scores, and bounding boxes.
2. **RAG** retrieves relevant passages from inspection guidance and keeps their source references.
3. **Deterministic application logic** calculates preliminary severity and whether human review is recommended.
4. **The LLM agent** selects controlled tools and explains their outputs. It does not invent detections or make unsupported pass/fail decisions.

The Streamlit app will be the initial user interface. Components are being added as each project stage needs them; this document describes intended boundaries, not completed functionality.
