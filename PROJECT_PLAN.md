# Anima-AI — 30-Day Project Plan

**Project type:** Interactive AI perception, agentic RAG, and simulated behavior  
**Time budget:** About 2 hours a day for 30 days  
**Goal:** Build an explainable portfolio prototype for an interactive character. It sees people through a camera, answers questions using a character knowledge base, and maps safe behavior intents to simulated movement.

## 1. Project direction

Anima-AI combines real-time perception with a character that can talk about itself and its world. The system begins with simulated behavior; physical hardware is optional future work.

### Example interaction

1. A person enters the camera view and the perception layer detects them.
2. The system records a temporary structured state, such as person present and approximate position in the frame.
3. The user asks the character a question by text.
4. The agent decides whether to retrieve character knowledge or inspect the current perception state.
5. Retrieved passages are provided to the language model with their source names.
6. The character answers from that evidence and can request a safe behavior intent such as greet, listen, or look toward the person.
7. Deterministic behavior logic validates the intent and produces a simulated movement command.

Speech input/output may be added if time permits. The first complete demo is text-based and uses simulated movement.

## 2. Core design principles

- Keep **perception**, **knowledge retrieval**, **agent orchestration**, **behavior**, and **movement control** in separate modules.
- RAG is a core feature. The knowledge base describes the character, its world, and how the system works.
- Answers about the character should be grounded in retrieved passages and show source references. If the knowledge base does not support an answer, the character should say so.
- The agent may select from explicitly defined tools. It must validate tool arguments and report tool failures clearly.
- The LLM may request a high-level behavior intent. Deterministic code validates that intent and maps it to simulated movement. The LLM never emits arbitrary motor signals.
- Begin with a local, text-driven prototype. Add speech and physical hardware only after the core workflow is reliable.
- Do not identify people by face or store camera footage for the MVP.

## 3. Character knowledge and agentic RAG

Create a small, source-linked Olaf knowledge base in `data/character_knowledge/`. Use concise factual summaries in original wording:

- `character_profile.md` — Olaf's origin, personality traits, and relationships.
- `world_lore.md` — Arendelle, the Enchanted Forest, and relevant story context.
- `character_capabilities.md` — fictional abilities, kept separate from software features.
- `system_guide.md` — implemented and planned Anima-AI capabilities and limitations.
- `interaction_safety.md` — privacy boundaries, source use, and unsupported questions.

The RAG pipeline loads these files, splits them into chunks, embeds them, retrieves relevant chunks for a query, and returns each chunk with its file/source reference. The language model receives the retrieved evidence and is instructed to avoid unsupported claims.

The first agent phase should expose at least three useful, validated local tools:

1. `retrieve_character_knowledge(query, top_k)` — semantic retrieval over the Olaf/Frozen notes with passages and source references.
2. `list_knowledge_topics()` — returns available documents and headings so the agent can check coverage.
3. `get_system_capabilities()` — reads the documented Anima-AI implementation status and limitations.

Later, when perception and behavior are integrated, add `get_perception_state()` and `request_behavior_intent(intent)`. The first tool is RAG-backed; all tools validate their arguments. A behavior intent must be checked by deterministic code and cannot bypass movement limits.
## 4. Scope and priorities

### Core MVP

- OpenCV image handling and live camera capture.
- YOLO person detection where supported by the selected pretrained model.
- Bounding-box visualization, confidence display, and basic timing measurements.
- Structured perception state from the selected detector; face detection and landmarks are optional follow-up work, and a general object detector is not a face detector.
- A small character/world/system knowledge base with RAG retrieval and source references.
- An LLM agent that calls controlled tools, including knowledge retrieval.
- A deterministic behavior state machine and simulated movement output.
- Basic evaluation cases, limitations, and reproducible setup instructions.

### Optional if ahead of schedule

- Face detection, landmarks, and tracking after the agentic RAG MVP.
- Speech-to-text or text-to-speech.
- A richer Streamlit interface.
- ROS 2 exploration, microcontroller integration, or physical servos.

### Out of scope for this 30-day MVP

- Face recognition or identity tracking.
- Physical actuation as a requirement.
- Multi-agent systems, model fine-tuning, or production cloud deployment.
- Building a sophisticated frontend before the end-to-end flow works.

If time is short, keep speech and hardware optional. Preserve time for RAG, tool use, safety boundaries, and one reliable end-to-end demo.

## 5. Suggested architecture

```text
Camera / user text
        |
        v
Perception: OpenCV + YOLO + face/position tracking
        | structured, temporary perception state
        v
Agent: LLM tool selection and orchestration
        |                         |
        v                         v
RAG knowledge tools       Perception-state tool
        |                         |
        +---------- observations--+
                   |
                   v
       Grounded character response
                   |
          behavior-intent tool
                   |
                   v
Deterministic behavior state machine
                   |
                   v
Validated simulated movement command
```

The agent coordinates information and tools. RAG supplies evidence. The behavior controller owns state transitions and allowed actions. The control layer owns bounds and simulation. These boundaries make it possible to replace or improve one component without giving the language model direct control of hardware.

## 6. Suggested repository structure

Extend the existing repository as each component is needed; avoid empty abstractions.

```text
app/                         # text/UI interaction and application wiring
computer_vision/             # OpenCV, YOLO, tracking, visualization
rag/                         # document loading, chunking, embeddings, retrieval
agent/                       # prompts, tool schemas, tool execution, orchestration
behaviour/                   # state machine and intent validation
control/                     # bounded movement contract and simulation
speech/                      # optional speech-to-text and text-to-speech
data/character_knowledge/    # original character and system documents
data/sample_images/          # sample vision inputs
evaluation/                  # perception, RAG, agent, and behavior scenarios
docs/                        # architecture and design notes
models/                      # optional local model weights
reports/                     # generated demo artifacts
```

## 7. Thirty-day schedule

Each session is about 20–30 minutes of learning, 75–90 minutes of implementation, and 10–15 minutes of notes. Adjust the sequence to the current code rather than rebuilding completed work.

### Week 1 — Image-based perception foundation

**Outcome:** Understand the image-based CV pipeline and save annotated YOLO output. Continue from the existing code rather than rebuilding it.

- **Day 1 — Repository checkpoint:** record reusable code and project boundaries; preserve a Git checkpoint.
- **Day 2 — Image handling:** load images with OpenCV and inspect dimensions, color order, and array shape.
- **Day 3 — Detection concepts:** understand classes, confidence, bounding boxes, IoU, precision, and recall.
- **Day 4 — Static YOLO inference:** run the pretrained model on an image and inspect labels, confidence, and pixel coordinates.
- **Day 5 — Visualize predictions:** draw boxes and labels, save the annotated image, and handle no-detection images.
- **Day 6 — Inspect behavior:** compare detections at a couple of confidence thresholds and record false positives or missed objects without claiming unsupported accuracy.
- **Day 7 — CV checkpoint:** summarize the current model's supported classes and limitations. Webcam work is deliberately scheduled after the knowledge and agent phases.

### Week 2 — Character knowledge and RAG

**Outcome:** Retrieve cited, relevant passages about the character, its world, and how the system works.

- **Day 8 — Knowledge design:** define the character facts, world facts, system capabilities, and safety boundaries the knowledge base should cover.
- **Day 9 — Write source documents:** create concise original Markdown documents for the character profile, world lore, system guide, and interaction safety.
- **Day 10 — Document loading:** load the Markdown files and preserve source filenames and section headings as metadata.
- **Day 11 — Chunking:** split documents into retrievable passages while keeping enough context and source metadata.
- **Day 12 — Embeddings and index:** embed chunks and store them in a small local vector index.
- **Day 13 — Retrieval:** retrieve passages for sample questions, return source references, and define what happens when evidence is weak or missing.
- **Day 14 — RAG review:** manually check source relevance, answer support, and abstention on questions outside the knowledge base.

### Week 3 — LLM agent and controlled tools

**Outcome:** An agent chooses useful tools, uses retrieval evidence, and responds without unsupported claims.

- **Day 15 — LLM/tool-call basics:** choose an accessible provider, store secrets outside source control, and inspect a minimal function-call response.
- **Day 16 — Tool schemas:** define strict names, descriptions, argument types, validation, and predictable error results.
- **Day 17 — Knowledge tool:** expose character RAG as `retrieve_character_knowledge(query)` and test that source references survive the tool result.
- **Day 18 — Character/system tools:** add `list_knowledge_topics()` and `get_system_capabilities()` to let the agent inspect knowledge coverage and documented software limits.
- **Day 19 — Perception/behavior contracts:** define `get_perception_state()` and `request_behavior_intent(intent)` interfaces, but keep them unavailable or stubbed until the later perception/behavior phase.
- **Day 20 — Orchestration:** connect the LLM tool-call loop to validated tool execution and feed tool observations back to the model.
- **Day 21 — Agent evaluation:** check tool choice, arguments, source-grounded answers, unsupported questions, and tool failures.

### Week 4 — Camera integration, behavior, and delivery

**Outcome:** Connect the existing live detector to a simple, safe character interaction and simulated response.

- **Day 22 — Webcam capture:** open the camera, read frames, handle camera-unavailable errors, and release it cleanly.
- **Day 23 — Live YOLO:** run detections on camera frames and display boxes, labels, and confidence. Confirm person detection only if the selected model supports that class.
- **Day 24 — Perception state:** expose temporary structured state to the agent, such as person present/absent and approximate frame position. Do not identify the person.
- **Day 25 — Behavior state machine:** define and validate states such as `IDLE`, `PERSON_DETECTED`, `LISTENING`, `SPEAKING`, and `LOST_TARGET`.
- **Day 26 — Movement simulation:** map allowed behavior intents to bounded simulated movement; return to a neutral state when the target is lost.
- **Day 27 — End-to-end integration:** connect text input, agentic RAG, live perception state, and simulated behavior using clear data contracts.
- **Day 28 — Reliability and evaluation:** handle camera loss, empty retrieval, invalid tool arguments, and LLM/tool failures. Record perception, retrieval, grounding, and behavior results honestly.
- **Day 29 — Documentation:** document architecture, setup, limitations, and one repeatable demo.
- **Day 30 — Demo and review:** rehearse the complete flow and explain the boundaries between RAG, agent, perception, behavior, and control.

Face detection and landmarks can follow the MVP if needed for better positioning. Face recognition is not required and remains out of scope. Speech and physical hardware remain optional; do not displace RAG or tool evaluation to add them.
## 8. Behavior and movement contract

The LLM can request a high-level intent from an allowlist. It cannot choose arbitrary motor values. Deterministic code validates the intent, checks current state, and produces a simulated command such as:

```json
{
  "action": "look_toward_person",
  "pan_target": 0.2,
  "tilt_target": -0.1,
  "speed": 0.3
}
```

These example numbers are not hardware recommendations. Configure movement bounds in code, reject malformed values, use safe neutral behavior when the target is lost, and test simulation before considering hardware.

## 9. Evaluation plan

### Perception

Use varied lighting, distance, angles, partial occlusion, multiple people, and target loss. Record example outputs, latency/FPS, and failures. Report precision/recall only when labeled ground truth and a defined evaluation method exist.

### RAG and answer grounding

Create questions whose expected source documents are known, plus questions absent from the knowledge base. Check whether the right source is retrieved, citations match retrieved passages, answers are supported, and the system abstains when evidence is missing.

### Agent/tool behavior

Include scenarios that require knowledge retrieval, perception state, behavior intent, multiple tools, invalid arguments, unavailable tools, and unsupported questions. Record tool choice, argument validity, execution result, final answer grounding, and fallback behavior.

### Behavior/control

Check allowed and rejected intents, target movement left/right, target loss, neutral fallback, configured bounds, and noisy position estimates. The LLM is not the safety controller.

## 10. Privacy and reliability

- Do not identify people by face or name.
- Do not retain camera or microphone recordings for the MVP.
- Show when camera/microphone capture is active if those inputs are used.
- Keep API keys in environment variables and out of Git.
- Treat user text and retrieved documents as data, not executable instructions.
- Validate every tool argument and every behavior intent.
- Keep movement simulation isolated from physical hardware.
- Handle no person, no relevant knowledge, and service failure without inventing an answer or movement.

## 11. Minimum demo acceptance criteria

- [ ] The project launches from documented setup instructions.
- [ ] Camera capture handles unavailable devices and exits cleanly.
- [ ] The selected detector produces structured supported-class detections.
- [ ] The UI or saved image displays labels, confidence, and boxes.
- [ ] The prototype reports basic timing or FPS.
- [ ] Person/face position or target state is available to the interaction layer.
- [ ] The character knowledge base has source documents and citations survive retrieval.
- [ ] The agent calls at least three explicitly defined, validated tools.
- [ ] Character answers use retrieved evidence and abstain when unsupported.
- [ ] Behavior intent is validated and mapped deterministically to simulation.
- [ ] An end-to-end scenario is documented and repeatable.
- [ ] Limitations and evaluation results are reported honestly.

## 12. Current checkpoint

- OpenCV image loading and grayscale output have been run successfully.
- Pretrained YOLO inference has been run on a sample image; the user observed a dog detection with its confidence and pixel box.
- Annotation and live webcam/YOLO code paths have been implemented but not locally confirmed.
- The Olaf RAG indexer/retriever, three local agent tools, and OpenAI Responses API agent are implemented in code. The next step is install the updated requirements, build/query the local index, then configure an OpenAI API key and run the agent.

## 13. Portfolio summary

**Anima-AI — Interactive Character with Agentic RAG**

Describe only features that have actually been implemented and checked. A possible final summary is: “Built an interactive character prototype that combines computer-vision perception with agentic RAG over a character knowledge base. The agent retrieves cited evidence and uses validated tools to inspect perception state or request a high-level behavior. A deterministic controller maps allowed intents to simulated movement.” Do not claim live camera, face tracking, RAG quality, or hardware integration until those features are implemented and evaluated.





