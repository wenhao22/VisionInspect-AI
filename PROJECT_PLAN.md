# VisionInspect AI --- 30-Day Project Plan

**Project type:** Applied AI / Computer Vision / RAG / Tool-using Agent\
**Time budget:** 2 hours per day for 30 days (approximately 60 hours)\
**Primary goal:** Build a working, explainable portfolio MVP that
demonstrates practical AI engineering skills for applied-AI and
computer-vision interviews.

------------------------------------------------------------------------

## 1. Project Overview

### Problem statement

Build a prototype visual-inspection assistant for a manufacturing
environment. A user uploads an image of a manufactured component (for
example, a PCB or metal surface). The system:

1.  Runs a computer-vision model to identify visible defects.
2.  Retrieves relevant inspection guidance from a small document
    knowledge base.
3.  Uses an LLM with tools to coordinate the investigation and explain
    the result.
4.  Applies deterministic rules to produce a preliminary inspection
    outcome.
5.  Generates an inspection report and recommends human review when
    confidence is low or the case is uncertain.

### Important design principle

**The LLM must not pretend to be the vision model or make unsupported
pass/fail decisions.**

-   The computer-vision model detects defects and returns model outputs.
-   Deterministic application logic calculates severity and preliminary
    status.
-   RAG retrieves supporting procedures and references.
-   The agent selects and calls tools, combines their outputs, and
    explains the result.
-   A human reviewer remains responsible for final decisions in
    uncertain or high-impact cases.

This separation is a key architectural decision to explain in
interviews.

### MVP user journey

1.  User opens the Streamlit application.
2.  User uploads an inspection image.
3.  The application runs object detection.
4.  The application displays the image with predicted bounding boxes,
    labels, and confidence scores.
5.  The user asks a question, or clicks an action to investigate the
    inspection.
6.  The agent can call:
    -   `run_visual_inspection`
    -   `retrieve_inspection_guidance`
    -   `lookup_defect_history`
    -   `calculate_inspection_severity`
    -   `generate_inspection_report`
7.  The application displays the evidence, explanation, preliminary
    result, and report.
8.  The user can see when human review is recommended.

------------------------------------------------------------------------

## 2. What the Project Must Demonstrate

Prioritise a complete, understandable workflow over an ambitious feature
list.

  -----------------------------------------------------------------------
  Skill area                          What you should be able to
                                      demonstrate
  ----------------------------------- -----------------------------------
  Python                              Functions, modules, virtual
                                      environments, packages, basic data
                                      handling

  Computer vision                     Image loading, object detection,
                                      bounding boxes, confidence scores,
                                      model inference

  Model evaluation                    Precision, recall, F1, IoU and,
                                      where supported, mAP

  LLM integration                     Calling an LLM API, prompt design,
                                      structured outputs

  RAG                                 Document loading, chunking,
                                      embeddings, vector search, grounded
                                      answers and citations

  Tool-using agent                    Tool definitions, tool selection,
                                      argument validation, execution,
                                      observations and final response

  Evaluation                          Test cases, metrics, failure
                                      analysis and regression tests

  Application engineering             FastAPI or direct Python
                                      integration, Streamlit UI, logging,
                                      error handling

  Delivery                            Git, README, architecture diagram,
                                      demo and interview explanation
  -----------------------------------------------------------------------

### Scope boundaries

**Must have** - A working object-detection inference flow. - A small,
documented inspection-guideline knowledge base. - RAG retrieval with
source references. - An LLM that can call at least three useful tools. -
A simple end-to-end user interface. - Basic evaluation for CV, RAG and
agent behaviour. - Clear limitations and a reproducible README.

**Nice to have, only if ahead of schedule** - FastAPI as a separate
backend. - Persistent inspection history using SQLite. - Downloadable
PDF report. - A small set of historical defect records. - Docker
packaging.

**Do not spend the 30 days on** - Training a large model from scratch. -
Multi-agent architectures. - Complex authentication or user
management. - Production cloud deployment. - Fine-tuning an LLM. -
Building a sophisticated frontend. - Optimising infrastructure before
the MVP works.

------------------------------------------------------------------------

## 3. Recommended Technology Stack

Keep the stack small. Do not add a framework unless it solves a concrete
problem.

  -----------------------------------------------------------------------
  Component               Recommended choice      Purpose
  ----------------------- ----------------------- -----------------------
  Language                Python                  Main implementation
                                                  language

  Computer vision         OpenCV                  Image handling and
                                                  visualisation

  Detection model         Ultralytics YOLO        Object detection and
                                                  bounding boxes

  Model framework         PyTorch (through the    Model
                          selected model stack)   inference/training
                                                  ecosystem

  API (optional)          FastAPI                 Separate service
                                                  boundary if useful

  UI                      Streamlit               Fast portfolio
                                                  interface

  LLM                     An accessible hosted    Reasoning, explanation
                          LLM API                 and tool calling

  Embeddings              Hosted embedding model  Convert text into
                          or a local              vectors
                          sentence-transformer    

  Vector store            Chroma                  Store and retrieve
                                                  document chunks

  Agent orchestration     Start with the          Tool execution and
                          provider's native       workflow control
                          tool-calling API; add   
                          LangGraph only if       
                          needed                  

  Evaluation              Python test scripts;    Repeatable evaluation
                          optionally Ragas        

  Version control         Git and GitHub          Source control and
                                                  portfolio
  -----------------------------------------------------------------------

**API and cost note:** Check current pricing, rate limits and free-tier
conditions before choosing hosted models. Keep API keys in environment
variables. Never commit `.env` or secrets to GitHub. If an API is
unavailable or too expensive, use a small local embedding model and keep
the LLM interface modular.

------------------------------------------------------------------------

## 4. Suggested Repository Structure

Start with this structure, but keep it flexible. Do not create empty
abstractions that are not yet needed.

``` text
VisionInspect-AI/
├── app/
│   ├── main.py
│   └── components/
├── computer_vision/
│   ├── detection.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluation.py
├── rag/
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── retrieval.py
├── agent/
│   ├── orchestrator.py
│   ├── prompts.py
│   └── tools.py
├── evaluation/
│   ├── cv_tests.py
│   ├── rag_tests.py
│   ├── agent_tests.py
│   └── test_cases.json
├── data/
│   ├── inspection_documents/
│   ├── sample_images/
│   └── sample_defect_history.json
├── models/
├── reports/
├── docs/
│   └── architecture.md
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── LEARNING_NOTES.md
```

Add files when they are needed. If the project remains small, it is
acceptable to keep the application in fewer modules.

------------------------------------------------------------------------

## 5. Thirty-Day Schedule (2 Hours Per Day)

Use each two-hour session as: - **20--30 minutes:** learn the concept
needed for today's task. - **75--90 minutes:** implement and test it. -
**10--15 minutes:** write down what you learned, what failed and what
comes next.

Do not spend the entire session watching tutorials. Every day should
produce code, a test, documentation or a concrete learning note.

### Week 1 --- Python and Computer Vision Foundation

**Outcome:** Upload an image, run a pretrained detector, display its
predictions and understand the evaluation basics.

  -----------------------------------------------------------------------------
  Day               Focus              Tasks                  Deliverable
  ----------------- ------------------ ---------------------- -----------------
  1                 Setup and project  Create GitHub          Project runs
                    skeleton           repository; create     locally; first
                                       virtual environment;   commit
                                       install Python         
                                       dependencies; add      
                                       `.gitignore`,          
                                       `requirements.txt` and 
                                       `LEARNING_NOTES.md`;   
                                       learn classification   
                                       vs detection and what  
                                       a bounding box         
                                       represents             

  2                 Python and image   Practise functions,    Image loading
                    handling           imports, dictionaries, utility
                                       lists and exceptions;  
                                       load an image with     
                                       OpenCV; inspect        
                                       dimensions and colour  
                                       channels; display/save 
                                       an image               

  3                 Object-detection   Learn classes,         Short notes
                    concepts           bounding boxes,        explaining
                                       confidence scores,     detection outputs
                                       IoU, precision and     
                                       recall; inspect a few  
                                       annotated detection    
                                       examples               

  4                 Pretrained model   Install and run a      Working inference
                    inference          suitable pretrained    script
                                       YOLO model; pass an    
                                       image to it; inspect   
                                       class labels,          
                                       confidence and         
                                       coordinates            

  5                 Visualise          Draw boxes and labels  Annotated image
                    predictions        on the original image; output
                                       handle no-detection    
                                       cases; save annotated  
                                       images                 

  6                 Dataset and model  Select a small public  Dataset decision
                    choice             defect dataset with    documented
                                       suitable labels;       
                                       inspect its licence,   
                                       class names,           
                                       annotation format and  
                                       sample quality;        
                                       confirm whether labels 
                                       are bounding boxes or  
                                       image-level labels     

  7                 Baseline           Run inference on a     Baseline CV
                    evaluation         small labelled sample; evaluation notes
                                       record predictions and 
                                       errors; calculate or   
                                       report available       
                                       precision/recall/F1 or 
                                       mAP metrics using a    
                                       suitable evaluation    
                                       method                 
  -----------------------------------------------------------------------------

**Dataset guidance** - Prefer a small object-detection dataset with
bounding-box annotations if the goal is to demonstrate YOLO detection. -
PCB defect datasets or manufacturing-defect datasets may be available
through Roboflow Universe or other public research repositories. Check
the dataset's licence and annotation format. - MVTec AD is useful for
industrial anomaly-detection learning, but many MVTec tasks are not
conventional bounding-box object detection. Do not assume it can be used
as a drop-in YOLO detection dataset. - NEU surface defect data is
another possible starting point; verify its task format and labels
before committing. - If a suitable labelled dataset is too difficult to
prepare within the time limit, use a small available dataset and clearly
document the limitation. Do not fabricate evaluation results.

### Week 2 --- RAG and Grounded Answers

**Outcome:** Ask questions about inspection documents and receive
answers supported by retrieved source passages.

  ---------------------------------------------------------------------------------------
  Day               Focus             Tasks                          Deliverable
  ----------------- ----------------- ------------------------------ --------------------
  8                 LLM API basics    Choose an LLM provider; create Working LLM call
                                      a minimal API call; load the   
                                      key from environment           
                                      variables; handle API errors   
                                      and timeouts                   

  9                 Knowledge-base    Write or collect a small set   Small document
                    documents         of clearly labelled sample     collection
                                      inspection procedures, defect  
                                      descriptions and escalation    
                                      guidance; store them in        
                                      `data/inspection_documents/`   

  10                Document loading  Extract text from documents;   Chunking script and
                    and chunking      split into chunks; preserve    sample output
                                      document name and page/section 
                                      metadata where possible;       
                                      inspect chunk sizes            

  11                Embeddings        Generate embeddings for        Embedding script
                                      chunks; understand that        
                                      semantically similar text is   
                                      represented by nearby vectors; 
                                      keep the embedding model       
                                      configurable                   

  12                Vector database   Create a Chroma collection;    Populated vector
                                      store chunk text, embeddings   store
                                      and metadata; verify that data 
                                      can be queried                 

  13                Retrieval         Convert a user question into   Working retrieval
                                      an embedding; retrieve top-k   function
                                      relevant chunks; inspect       
                                      relevance and tune chunk       
                                      size/top-k                     

  14                RAG answer        Pass retrieved passages to the RAG
                    generation        LLM; instruct it to answer     question-answering
                                      only from evidence; show       flow
                                      document/section references;   
                                      test questions with no         
                                      relevant evidence              
  ---------------------------------------------------------------------------------------

**RAG behaviour requirements** - The answer should distinguish retrieved
evidence from model-generated explanation. - Include source references
such as document name and page/section when available. - If the
knowledge base does not contain the answer, say that the information was
not found. - Do not let the model invent inspection standards, defect
thresholds or procedures. - Keep a few known-answer questions for later
evaluation.

### Week 3 --- Tool Calling and Agent Workflow

**Outcome:** The LLM can select and call tools, use their results and
produce a traceable inspection summary.

  ------------------------------------------------------------------------------------------
  Day               Focus                Tasks                             Deliverable
  ----------------- -------------------- --------------------------------- -----------------
  15                Tool-calling         Learn the difference between a    Notes and one
                    concepts             normal LLM response and a tool    minimal tool-call
                                         call; understand tool name,       example
                                         description, schema, arguments    
                                         and tool result                   

  16                Define tools         Define clear tool interfaces and  Two callable
                                         input/output schemas; start with  tools
                                         `run_visual_inspection` and       
                                         `retrieve_inspection_guidance`    

  17                Inspection-history   Create a small sample             History lookup
                    tool                 defect-history JSON file;         tool
                                         implement `lookup_defect_history` 
                                         with filtering by defect type or  
                                         component                         

  18                Deterministic        Implement                         Tested severity
                    severity rules       `calculate_inspection_severity`   function
                                         using explicit, configurable      
                                         rules; validate inputs; keep      
                                         thresholds visible and documented 

  19                Agent orchestration  Connect the LLM to the tools;     Basic tool-using
                                         execute requested tool calls in   agent
                                         application code; return tool     
                                         outputs to the LLM; support a     
                                         final response                    

  20                Multi-step workflow  Test a request that requires      End-to-end agent
                                         visual inspection, guidance       workflow
                                         retrieval and severity            
                                         calculation; record which tools   
                                         were called and why               

  21                Failure handling and Handle invalid tool arguments,    Robustness tests
                    safety               unavailable tools, empty          and known
                                         retrieval, low model confidence   limitations
                                         and API failure; add human-review 
                                         recommendations                   
  ------------------------------------------------------------------------------------------

**Minimum useful tool set** 1. `run_visual_inspection(image_reference)`
--- invokes the CV model and returns structured detections. 2.
`retrieve_inspection_guidance(query, top_k)` --- retrieves relevant
guideline passages and source metadata. 3.
`lookup_defect_history(defect_type, component_type)` --- searches sample
historical records. 4.
`calculate_inspection_severity(detections, rules_version)` --- applies
deterministic rules and returns a preliminary severity/status. 5.
`generate_inspection_report(inspection_data)` --- creates a structured
report from verified outputs.

The first three are the minimum for demonstrating tool use. Add the
others if time permits.

**Agent execution principles** - Validate tool arguments before
execution. - Never allow the LLM to directly execute arbitrary Python or
shell commands. - Restrict tools to explicitly defined functions. - Log
tool name, validated arguments, result status and errors. Avoid logging
secrets or unnecessary personal data. - Keep the actual pass/fail or
severity logic in deterministic code, not in free-form LLM reasoning. -
Require human review when the model output is uncertain, the input is
out of scope or evidence conflicts.

### Week 4 --- Integration, Evaluation and Portfolio Delivery

**Outcome:** A working demo with a clear architecture, test evidence and
interview-ready explanation.

  -------------------------------------------------------------------------
  Day               Focus             Tasks               Deliverable
  ----------------- ----------------- ------------------- -----------------
  22                Streamlit UI      Create the page     Basic UI
                                      layout; add image   
                                      upload; show the    
                                      original image and  
                                      inspection action   

  23                Integrate CV      Connect the UI to   Working visual
                                      the detection       inspection screen
                                      module; show        
                                      annotated image,    
                                      labels and          
                                      confidence scores;  
                                      handle invalid      
                                      uploads             

  24                Integrate RAG and Add a question box  End-to-end AI
                    agent             or investigation    assistant
                                      button; connect the 
                                      agent; display      
                                      answer and          
                                      retrieved           
                                      references          

  25                Report generation Create a structured Report output
                                      inspection report   
                                      with image name,    
                                      detections,         
                                      confidence,         
                                      retrieved evidence, 
                                      preliminary         
                                      severity and review 
                                      status; add         
                                      download if time    
                                      permits             

  26                CV evaluation     Build a small       CV evaluation
                                      repeatable test     results
                                      set; record the     
                                      dataset split and   
                                      metrics; inspect    
                                      false positives and 
                                      false negatives;    
                                      document            
                                      limitations         

  27                RAG evaluation    Create known-answer RAG evaluation
                                      questions; assess   results
                                      whether expected    
                                      passages are        
                                      retrieved; assess   
                                      whether answers are 
                                      supported and       
                                      relevant; record    
                                      failures            

  28                Agent evaluation  Create task         Agent evaluation
                                      scenarios; check    results
                                      correct tool        
                                      selection, valid    
                                      arguments, task     
                                      completion,         
                                      unnecessary calls   
                                      and safe escalation 

  29                Reliability and   Add logging and     README and
                    documentation     clear error         architecture
                                      messages; test      diagram
                                      empty/unsupported   
                                      inputs; document    
                                      architecture,       
                                      setup, sample run   
                                      and limitations;    
                                      tidy repository     

  30                Demo and          Record a short      Portfolio-ready
                    interview         demo; review the    MVP
                    preparation       code; prepare       
                                      explanations of CV, 
                                      RAG, agents and     
                                      evaluation; list    
                                      trade-offs and      
                                      future improvements 
  -------------------------------------------------------------------------

------------------------------------------------------------------------

## 6. Architecture

``` text
                         ┌──────────────────────────┐
                         │      Streamlit UI        │
                         │ Image upload / Q&A /     │
                         │ results / report         │
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │ Application / Agent      │
                         │ Orchestration            │
                         └──────┬─────────┬─────────┘
                                │         │
                  Tool call     │         │ Tool call
                                │         │
                ┌───────────────▼─┐   ┌───▼────────────────┐
                │ Computer Vision │   │ RAG Retrieval      │
                │ YOLO + OpenCV   │   │ Query embedding    │
                │ detections      │   │ Chroma search      │
                └───────────────┬─┘   └───┬────────────────┘
                                │         │
                                │         ▼
                                │   ┌─────────────────────┐
                                │   │ Inspection documents│
                                │   │ chunks + metadata   │
                                │   └─────────────────────┘
                                │
                  ┌─────────────▼────────────────────────┐
                  │ Deterministic business rules          │
                  │ Severity / preliminary status         │
                  └─────────────┬────────────────────────┘
                                │
                         ┌──────▼───────────┐
                         │ LLM response and │
                         │ report generation│
                         └──────┬───────────┘
                                │
                         ┌──────▼───────────┐
                         │ Result + evidence│
                         │ + human review   │
                         └──────────────────┘
```

### Main data flow

**Computer-vision path** 1. Receive an uploaded image. 2. Validate file
type and size. 3. Load and preprocess the image as required by the
model. 4. Run object detection. 5. Return structured detections: class,
confidence, bounding-box coordinates and model identifier. 6. Render
bounding boxes for the user.

**RAG path** 1. Load inspection documents. 2. Extract text and metadata.
3. Split text into chunks. 4. Generate embeddings. 5. Store chunks and
metadata in Chroma. 6. Embed the user's query and retrieve relevant
chunks. 7. Send retrieved evidence to the LLM with grounding
instructions. 8. Return an answer with source references, or state that
evidence was not found.

**Agent path** 1. Receive the user's task. 2. Determine which available
tool(s) are needed. 3. Validate and execute tool calls in application
code. 4. Pass tool results back to the LLM. 5. Produce a response that
distinguishes model predictions, retrieved evidence and deterministic
rule outputs. 6. Recommend human review when appropriate.

------------------------------------------------------------------------

## 7. Data Contracts

Use structured data between modules. Avoid passing long, unstructured
strings when a dictionary or typed model is more appropriate.

### Example detection result

``` json
{
  "image_id": "sample_001",
  "model": "selected-yolo-model",
  "detections": [
    {
      "class_name": "scratch",
      "confidence": 0.91,
      "bbox_xyxy": [120, 80, 260, 190]
    }
  ]
}
```

### Example RAG result

``` json
{
  "query": "What should be done when a scratch is detected?",
  "matches": [
    {
      "text": "Relevant inspection procedure excerpt...",
      "source": "inspection_procedure.pdf",
      "section": "Surface defects",
      "score": 0.82
    }
  ]
}
```

### Example inspection result

``` json
{
  "inspection_id": "inspection_001",
  "image_id": "sample_001",
  "detections": [],
  "preliminary_severity": "review",
  "preliminary_status": "human_review_required",
  "reasons": [
    "The result requires confirmation against the inspection procedure."
  ],
  "rules_version": "1.0"
}
```

These are illustrative contracts. Adapt fields to the actual model and
dataset. Do not fabricate scores or claim that example values came from
real evaluation.

------------------------------------------------------------------------

## 8. Evaluation Plan

A portfolio project should show not only that the system runs, but also
how you checked whether it works.

### A. Computer-vision evaluation

  -----------------------------------------------------------------------
  Metric                              What it tells you
  ----------------------------------- -----------------------------------
  Precision                           Of the predicted defects, how many
                                      were correct?

  Recall                              Of the actual defects, how many did
                                      the model detect?

  F1 score                            Balance between precision and
                                      recall

  IoU                                 Overlap between a predicted box and
                                      its ground-truth box

  mAP                                 Object-detection performance across
                                      classes and confidence thresholds,
                                      according to the evaluation
                                      protocol

  Inference time                      How long inference takes for an
                                      image under the tested setup
  -----------------------------------------------------------------------

Record: - Dataset name, licence and source. - Number of images and
classes. - Train/validation/test split, if applicable. - Model name and
version. - Confidence and IoU thresholds. - Hardware and approximate
inference time. - False positives, false negatives and examples of
failure.

Do not compare metrics from different datasets or evaluation protocols
as if they were directly equivalent.

### B. RAG evaluation

Create approximately 10--20 questions with expected source documents or
expected evidence.

  -----------------------------------------------------------------------
  Dimension                           Question
  ----------------------------------- -----------------------------------
  Retrieval relevance / context       Are the retrieved passages
  precision                           relevant?

  Context recall                      Did retrieval find the evidence
                                      needed to answer?

  Faithfulness                        Is the answer supported by the
                                      retrieved passages?

  Answer relevancy                    Does the answer address the
                                      question?

  Answer correctness                  Does the answer match the expected
                                      answer or reference?

  Abstention                          Does the system say it cannot find
                                      evidence when the knowledge base
                                      does not contain the answer?
  -----------------------------------------------------------------------

Start with a manual test table. If time permits, use Ragas or another
evaluation framework. Automated scores are signals, not proof of
correctness; inspect examples manually.

### C. Agent evaluation

Create approximately 8--12 scenarios, for example: - A clear defect
requiring CV inspection and guideline retrieval. - A question that only
needs RAG. - A request for defect history. - An image with no detected
defects. - An unsupported or corrupted image. - A question not covered
by the knowledge base. - An invalid tool argument. - A case that should
be escalated for human review.

Measure: - Correct tool selection. - Tool argument validity. - Tool
execution success. - Task completion. - Whether the final response
accurately reflects tool outputs. - Whether the agent abstains or
escalates appropriately. - Latency and API/tool failures.

### D. Evaluation versus UAT

These are related but not interchangeable.

-   **Model/system evaluation** measures defined technical behaviours
    using datasets, test cases and metrics. Examples: CV recall, RAG
    faithfulness, correct tool selection.
-   **UAT** checks whether the product meets user and business needs in
    realistic workflows. Examples: can an inspector upload an image,
    understand the result and produce a usable report?
-   UAT may reveal missing requirements or usability problems that
    technical metrics do not capture.
-   Strong delivery uses both: repeatable technical evaluation and
    user-oriented acceptance testing.

------------------------------------------------------------------------

## 9. Minimum Demo Acceptance Criteria

The project is ready to show when all of the following work:

-   [ ] A user can launch the application using documented instructions.
-   [ ] A user can upload a supported image.
-   [ ] The CV model returns structured predictions.
-   [ ] The UI displays the image and predicted bounding boxes.
-   [ ] The user can ask a question about an inspection procedure.
-   [ ] RAG retrieves relevant document chunks and displays their
    sources.
-   [ ] The LLM can call at least three explicitly defined tools.
-   [ ] The system does not invent a defect detection result or
    guideline.
-   [ ] The system handles missing evidence and errors gracefully.
-   [ ] The application can generate a structured inspection
    summary/report.
-   [ ] Evaluation test cases and observed results are documented.
-   [ ] README explains setup, architecture, sample usage, limitations
    and future work.

If time is running out, prioritise a reliable end-to-end demonstration
over adding more features.

------------------------------------------------------------------------

## 10. README and Portfolio Content

The GitHub README should contain:

1.  **Project summary** --- the problem and what the prototype does.
2.  **Demo** --- screenshots or a short video showing the complete flow.
3.  **Architecture** --- a diagram and explanation of CV, RAG, agent and
    rules.
4.  **Technology stack** --- what each technology is used for.
5.  **Setup instructions** --- environment, dependencies and
    configuration.
6.  **How to run** --- exact commands and sample inputs.
7.  **Evaluation** --- dataset details, metrics, test cases and observed
    results.
8.  **Limitations** --- dataset size, model accuracy, domain assumptions
    and API dependency.
9.  **Future improvements** --- better data, anomaly detection, model
    monitoring, database persistence and production deployment.

### Suggested CV project entry

**VisionInspect AI --- Computer Vision & Agentic Inspection Assistant**

-   Built a Python-based visual-inspection prototype using object
    detection to identify and localise manufacturing defects in uploaded
    images.
-   Implemented a Retrieval-Augmented Generation (RAG) pipeline using
    document chunking, embeddings and vector search to retrieve relevant
    inspection guidance with source references.
-   Integrated an LLM tool-calling workflow to coordinate visual
    inspection, guideline retrieval and defect-history lookup.
-   Added deterministic severity rules, human-review escalation and
    evaluation tests for detection, retrieval and agent behaviour.

Only include technologies and features that you personally implemented
and can explain. Add real metrics only after running the evaluation.

------------------------------------------------------------------------

## 11. Interview Preparation

Be prepared to explain these topics without relying on memorised
definitions.

### Computer vision

-   What is the difference between image classification, object
    detection and segmentation?
-   What does a bounding box represent?
-   What are confidence score and IoU?
-   What are precision, recall, F1 and mAP?
-   Why might a model have high precision but low recall?
-   What causes false positives and false negatives?
-   Why is the chosen dataset suitable, and what are its limitations?

### RAG

-   Why use RAG instead of putting all documents in an LLM prompt?
-   What are embeddings?
-   What is chunking and how does chunk size affect retrieval?
-   What is a vector database?
-   What happens during indexing versus query-time retrieval?
-   How do you provide source references?
-   What do you do when no relevant evidence is retrieved?
-   How do you evaluate retrieval and answer quality?

### Agents and tool calling

-   What makes a system an agent rather than a normal chatbot?
-   What is a tool call?
-   How does the application execute a tool call?
-   How do you validate tool arguments?
-   When should you use a fixed workflow instead of an agent?
-   How do you prevent unsafe or unnecessary tool calls?
-   How do you evaluate whether the agent selected the correct tool?

### System design and reliability

-   Why did you separate CV, RAG, deterministic rules and the LLM?
-   What happens if the CV model or LLM API fails?
-   How do you handle uncertainty?
-   What should be logged?
-   What would need to change before production deployment?
-   How would you improve performance with more labelled data?

### A concise project explanation

> I built a visual-inspection assistant that combines computer vision,
> RAG and an LLM tool-calling workflow. The vision model identifies and
> localises potential defects. RAG retrieves relevant inspection
> procedures from a document knowledge base. The agent coordinates these
> capabilities through explicitly defined tools, while deterministic
> application logic handles preliminary severity rules. I also created
> evaluation scenarios to assess detection performance, retrieval
> quality and tool-use reliability. The goal was to demonstrate how
> these AI components can work together in a practical workflow, while
> keeping decisions traceable and escalating uncertain cases to a human
> reviewer.

------------------------------------------------------------------------

## 12. How to Use Codex Effectively

Use Codex as a coding assistant and reviewer, not as a substitute for
understanding the system.

### Rules for working with Codex

1.  Work on one day's scope at a time.
2.  Ask Codex to inspect the existing repository before changing files.
3.  Give it the relevant acceptance criteria from this plan.
4.  Ask it to explain important design decisions before implementing
    complex components.
5.  Ask it to keep modules small and avoid unnecessary frameworks.
6.  Run the code and tests yourself after each change.
7.  Ask Codex to explain code you cannot confidently describe.
8.  Review generated dependencies, API calls, file handling and
    security.
9.  Commit working milestones to Git.
10. Never claim a feature or metric in your CV unless you have verified
    it.

### Reusable Codex instruction

Copy this into Codex at the start of a work session:

> You are assisting me with the VisionInspect AI portfolio project.
> Follow the project plan in this repository's `PROJECT_PLAN.md`. I have
> approximately two hours for this session, so keep the scope small and
> prioritise a working, testable result.
>
> Before making changes: 1. Inspect the existing repository and identify
> what is already implemented. 2. Tell me which project-plan task we are
> working on and the intended outcome. 3. Explain the proposed
> implementation briefly, including important concepts I should
> understand. 4. Identify any assumptions, dependencies or decisions
> that need my approval.
>
> While implementing: - Make only the changes needed for the current
> task. - Prefer simple, readable Python and clear module boundaries. -
> Do not introduce unnecessary frameworks or abstractions. - Do not
> hardcode API keys, credentials or machine-specific paths. - Add input
> validation and useful error handling where appropriate. - Add or
> update tests for important behaviour. - Do not fabricate model
> results, evaluation metrics or dataset facts. - Keep the LLM separate
> from computer-vision inference and deterministic severity rules.
>
> After implementing: 1. Summarise every file changed and why. 2. Give
> me the exact commands to run. 3. Tell me what output I should expect.
> 4. Explain the key code and concepts in beginner-friendly terms. 5.
> List known limitations and the next smallest task.
>
> Do not implement the entire project in one go. Help me build it
> incrementally so I can understand and explain every component in an
> interview.

### Useful prompts for specific sessions

**Start a task** \> Read `PROJECT_PLAN.md` and inspect the repository.
Based on the current state, identify the next incomplete task in the
30-day plan. Propose a two-hour implementation scope and wait for my
approval before making changes.

**Understand unfamiliar code** \> Explain this module line by line at a
practical level. Explain what data enters it, what it returns, why each
important function exists, and how it connects to the rest of
VisionInspect AI. Identify concepts I should be ready to explain in an
interview.

**Review implementation** \> Review this implementation for correctness,
readability, error handling, security and unnecessary complexity. Check
whether it meets the relevant acceptance criteria in `PROJECT_PLAN.md`.
Do not rewrite everything; identify the highest-priority fixes and
explain why.

**Add evaluation** \> Help me create repeatable evaluation cases for
this component. Define the input, expected behaviour, how the result
will be measured and how failures will be recorded. Do not invent
successful results.

**Prepare for interview** \> Act as an applied-AI/computer-vision
interviewer. Ask me one question at a time about the actual
implementation in this repository. Challenge vague answers, correct
misunderstandings and ask follow-up questions about design trade-offs
and limitations.

------------------------------------------------------------------------

## 13. Day 1 --- Exact Starting Checklist

Do not start by asking Codex to build the whole application. First
establish a working development environment.

1.  Create a GitHub repository named `VisionInspect-AI`.
2.  Create and open the local project folder in VS Code.
3.  Create a Python virtual environment.
4.  Activate it.
5.  Create the initial folder structure.
6.  Add `.gitignore`, `requirements.txt`, `README.md`, `PROJECT_PLAN.md`
    and `LEARNING_NOTES.md`.
7.  Make the first Git commit.
8.  Learn and write a short explanation of:
    -   Image classification.
    -   Object detection.
    -   Bounding boxes.
    -   Confidence scores.
    -   Why this project uses computer vision for defect localisation.

Example setup commands (adjust for your operating system and Python
installation):

``` bash
mkdir VisionInspect-AI
cd VisionInspect-AI

python -m venv .venv
```

Activate the environment:

``` bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Create a minimal initial `requirements.txt` and install dependencies
only when needed. For example, the initial environment may include:

``` text
numpy
opencv-python
pillow
streamlit
python-dotenv
```

Install the chosen YOLO package and other dependencies when you reach
the relevant task. Pin tested versions before final delivery.

------------------------------------------------------------------------

## 14. Progress Tracker

Update this tracker at the end of each day. Do not mark a task complete
until you have run and checked the result.

### Week 1

-   [ ] Day 1 --- Environment and repository
-   [ ] Day 2 --- Python and image handling
-   [ ] Day 3 --- Object-detection concepts
-   [ ] Day 4 --- Pretrained model inference
-   [ ] Day 5 --- Visualise predictions
-   [ ] Day 6 --- Dataset selection
-   [ ] Day 7 --- Baseline CV evaluation

### Week 2

-   [ ] Day 8 --- LLM API basics
-   [ ] Day 9 --- Knowledge-base documents
-   [ ] Day 10 --- Document loading and chunking
-   [ ] Day 11 --- Embeddings
-   [ ] Day 12 --- Vector database
-   [ ] Day 13 --- Retrieval
-   [ ] Day 14 --- RAG answer generation

### Week 3

-   [ ] Day 15 --- Tool-calling concepts
-   [ ] Day 16 --- Define tools
-   [ ] Day 17 --- Inspection-history tool
-   [ ] Day 18 --- Deterministic severity rules
-   [ ] Day 19 --- Agent orchestration
-   [ ] Day 20 --- Multi-step workflow
-   [ ] Day 21 --- Failure handling and safety

### Week 4

-   [ ] Day 22 --- Streamlit UI
-   [ ] Day 23 --- Integrate CV
-   [ ] Day 24 --- Integrate RAG and agent
-   [ ] Day 25 --- Report generation
-   [ ] Day 26 --- CV evaluation
-   [ ] Day 27 --- RAG evaluation
-   [ ] Day 28 --- Agent evaluation
-   [ ] Day 29 --- Reliability and documentation
-   [ ] Day 30 --- Demo and interview preparation

### Daily learning log template

Copy this section into `LEARNING_NOTES.md` for each session:

``` markdown
## Day X — [Topic]

### What I intended to build
-

### What I implemented
-

### What I learned
-

### Problems encountered and how I resolved them
-

### What I can explain without assistance
-

### What I still do not understand
-

### Next session
-
```

------------------------------------------------------------------------

## 15. Final Priority If You Fall Behind

If the schedule slips, use this order:

1.  **Working CV inference** --- demonstrate real image input and
    detection output.
2.  **Working RAG** --- demonstrate retrieval from your own inspection
    documents with source references.
3.  **Working tool calling** --- demonstrate an LLM selecting and
    invoking at least three controlled tools.
4.  **End-to-end integration** --- demonstrate one complete inspection
    workflow.
5.  **Evaluation and limitations** --- show how you tested the system
    and what it cannot reliably do.
6.  **Polished UI and optional deployment** --- only after the above
    work.

A small system that works, is evaluated and is understood is more
valuable in an interview than a large system with many unverified
features.

**Definition of success after 30 days:** You can run the project from a
clean setup, demonstrate one complete inspection workflow, explain the
CV/RAG/agent architecture, discuss evaluation results honestly, and
answer questions about the design choices and limitations.
