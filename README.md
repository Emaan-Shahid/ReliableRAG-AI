# 🛡️ ReliableRAG AI 2.0

### Agentic Trustworthy Knowledge Assistant

A multi-agent, **version-aware Retrieval-Augmented Generation (RAG)** system for software documentation. It does not just answer: it **verifies** what it retrieved, **warns** when a documentation page changed between versions, **scores** its own reliability, and **refuses** to answer when the evidence is weak.

> Built for the 48-hour Generative & Agentic AI Hackathon.
> Upgrades the original *ReliableRAG AI* (version-aware RAG) with a supervisor-controlled agent workflow and a dashboard UI.

![Verified answer with changed-page warning](screenshots/page_changed.png)

---

## Table of contents

1. [Problem](#the-problem)
2. [Solution](#what-reliablerag-ai-20-does)
3. [Architecture](#architecture)
4. [Reliability score](#reliability-score-and-decisions)
5. [Screenshots](#screenshots)
6. [Project structure](#project-structure)
7. [Installation](#installation)
8. [Running the app](#running-the-app)
9. [Demo script](#demo-script-about-3-minutes)
10. [Results](#results-on-the-test-set)
11. [Limitations](#limitations)
12. [Future work](#future-work)
13. [Team](#team)

---

## The problem

Software documentation changes constantly. A FastAPI project, for example, has many released versions:

```
FastAPI documentation
├── 0.95.0
├── 0.100.0
├── 0.100.1
├── 0.110.0
└── 0.110.3
```

Standard RAG systems retrieve the most *similar* chunk, even when it belongs to an outdated version. They also answer confidently when nothing relevant was retrieved. This causes:

- deprecated or incorrect implementation guidance
- the same page cited from five versions
- hallucinated answers to questions the documentation does not cover
- no signal to the user about how far an answer can be trusted

## What ReliableRAG AI 2.0 does

| Capability | How |
|---|---|
| Version-aware retrieval | FAISS + `BAAI/bge-small-en-v1.5`, reliability-ranked, newest version preferred |
| Cross-version de-duplication | Identical or shifted-boundary chunks across versions collapse into one source ("also in 0.110.0, 0.100.1, ...") |
| Changed-page detection | Compares each retrieved page with its older versions and warns when the content changed materially |
| Reliability score | Transparent heuristic: relevance x (document reliability + freshness - conflict penalty) |
| Decision making | Supervisor chooses **answer**, **hedge** (answer with caveats) or **refuse** |
| Grounded answers | Gemini answers only from numbered context, with inline `[n]` citations |
| Explainability | Full agent trace in the UI: every routing decision is visible |

---

## Architecture

```mermaid
flowchart TD
    U[User Query] --> S[Supervisor Agent]
    S --> R[Retrieval Agent]
    R -->|FAISS + BGE embeddings<br/>VersionAwareRetriever| R
    R --> V[Verification Agent]
    V -->|score low but on-topic<br/>retry once, wider top_k| R
    V --> D{Supervisor decision}
    D -->|score >= 0.55| A[Response Agent: answer]
    D -->|0.35 to 0.55| H[Response Agent: hedge]
    D -->|score < 0.35| X[Response Agent: refuse<br/>Gemini not called]
    A --> G[Gemini]
    H --> G
    G --> C[Citation Generator]
    X --> C
    C --> O[Answer + Citations + Reliability Report]
```

### Agents

| Agent | File | Responsibility |
|---|---|---|
| Supervisor | `backend/agents/supervisor_agent.py` | Deterministic controller: routes stages, retries, picks answer / hedge / refuse. Bounded by `MAX_STEPS`, so it can never loop forever |
| Retrieval | `backend/agents/retrieval_agent.py` | Calls the existing `VersionAwareRetriever`, collapses cross-version duplicates, detects changed pages |
| Verification | `backend/agents/verification_agent.py` | Checks conflicts, outdated sources and relevance; computes the reliability score and a version warning for the LLM |
| Response | `backend/agents/response_agent.py` | Builds the grounded prompt, calls Gemini, caches answers, degrades gracefully if the API fails |
| Citation Generator | `backend/agents/citation_generator.py` | Numbered context for the LLM, formatted source list and report |

All agents share one `AgentState` object (`backend/agents/state.py`), and every step is written to its trace.

**Why a deterministic supervisor?** It is fast, uses no extra LLM quota, cannot loop, and every decision can be explained in one sentence.

### Original ReliableRAG pipeline (reused unchanged)

```
Query -> BGE embedding -> FAISS search -> similarity
      -> version ranking -> reliability scoring -> conflict detection
```

Located in `backend/rag/`. The agents wrap this code and do not modify it.

---

## Reliability score and decisions

```
relevance = clamp((best_similarity - 0.62) / (0.75 - 0.62), 0, 1)
quality   = 0.6 * mean(document reliability) + 0.4 * freshness - 0.10 (if version conflict)
score     = relevance * quality
```

Relevance is a **multiplier**, so an off-topic chunk from the latest version cannot score well just because it is recent.

| Score | Mode | Behaviour |
|---|---|---|
| >= 0.55 | `answer` | Normal grounded answer |
| 0.35 to 0.55 | `hedge` | Answer limited to what the documentation supports, with an uncertainty notice |
| < 0.35 | `refuse` | No Gemini call; the system explains it will not guess |

The Supervisor retries retrieval **once** with a wider `top_k`, and only when the topic matches (relevance > 0.4) but the evidence is weak. Off-topic queries are refused immediately.

All thresholds live in `backend/agents/config.py`.

---

## Screenshots

| Verified answer | Changed-page warning | Refusal (off-topic) |
|---|---|---|
| ![Verified answer](screenshots/normal_question.png) | ![Changed page](screenshots/page_changed.png) | ![Refusal](screenshots/off_topic.png) |

| Refusal (near-domain) | Agent trace |
|---|---|
| ![Near-domain refusal](screenshots/near_domain.png) | ![Agent trace](screenshots/agent_trace.png) |

---

## Project structure

```
ReliableRAG-AI/
├── backend/
│   ├── agents/
│   │   ├── __init__.py              # build_supervisor() factory
│   │   ├── config.py                # decision thresholds
│   │   ├── state.py                 # shared AgentState + trace
│   │   ├── base_agent.py            # timing + error capture for every agent
│   │   ├── supervisor_agent.py
│   │   ├── retrieval_agent.py
│   │   ├── verification_agent.py
│   │   ├── response_agent.py
│   │   └── citation_generator.py
│   ├── rag/                         # original ReliableRAG (unchanged)
│   │   ├── retrieval/               # version_aware_retriever, ranker, filter, conflict_detector
│   │   ├── generation/              # answer_generator (Gemini)
│   │   └── vectorstore/             # embeddings
│   ├── app.py                       # Streamlit dashboard
│   ├── run_agentic_demo.py          # command-line demo
│   ├── test_agents.py               # end-to-end smoke test (uses Gemini quota)
│   ├── calibrate.py                 # similarity calibration (no Gemini calls)
│   ├── check_queries.py             # changed-page check (no Gemini calls)
│   └── find_real_changes.py         # finds pages that differ across versions
├── screenshots/
├── README.md
└── LICENSE
```

`backend/vector_db/` (FAISS index and metadata) and `datasets/software_docs/` are excluded from git because of their size. See [Installation](#installation).

---

## Installation

**Requirements:** Python 3.10 or newer, and a [Gemini API key](https://aistudio.google.com/apikey).

**1. Clone the repository**

```bash
git clone https://github.com/Emaan-Shahid/ReliableRAG-AI.git
cd ReliableRAG-AI
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install faiss-cpu numpy packaging sentence-transformers torch \
            google-generativeai python-dotenv streamlit pandas
```

**4. Add your API key**

Create `backend/.env`:

```
GEMINI_API_KEY=your_api_key_here
```

**5. Add the vector database**

The FAISS index is not stored in git. Place these two files in `backend/vector_db/`:

```
backend/vector_db/index.faiss
backend/vector_db/metadata.pkl
```

Get them from the team (shared archive), or rebuild them from the documentation datasets with the original indexing scripts.

> Free-tier Gemini keys have a small daily request limit. Answers are cached for the life of the process, and refusals never call Gemini.

---

## Running the app

Always run from inside `backend/`:

```bash
cd backend

# Dashboard UI
streamlit run app.py

# Command line
python -W ignore run_agentic_demo.py "How do I define a path operation in FastAPI?"

# End-to-end smoke test (uses Gemini quota)
python -W ignore test_agents.py
```

The first start takes 20 to 60 seconds while the embedding model loads.

---

## Demo script (about 3 minutes)

| # | Click | What it shows |
|---|---|---|
| 1 | **Normal question** | Green banner, cited answer, high reliability score, duplicates from older versions collapsed |
| 2 | **Page changed over versions** | Yellow banner: only 48% of the 0.95.0 page text still appears in 0.110.3. The answer uses the latest version and warns that older guides differ (Pydantic v1 vs v2) |
| 3 | **Off-topic** ("best pizza recipe") | Red banner: refused, relevance 0.00, Gemini never called |
| 4 | **Near-domain** ("train a neural network in PyTorch") | Refused even though the topic is technical, because the corpus does not cover it |

Open **Detailed agent execution trace** to show the Supervisor's routing decisions.

## Results on the test set

| Query | Score | Mode |
|---|---|---|
| Define a path operation in FastAPI | 0.94 | answer |
| Configure dependency injection | 0.81 | answer |
| Handle file uploads | 0.66 | answer |
| Add example data to a Pydantic model schema | 0.95 | answer, 1 changed page flagged |
| Best pizza recipe | 0.00 | refuse |
| Train a neural network in PyTorch | 0.23 | refuse |

---

## Limitations

- **It detects that a page changed, and by how much, but does not summarize what changed.** The language model is instructed not to invent differences. Diff summarization is future work.
- **The reliability score is a transparent heuristic, not a trained model.** It measures retrieval relevance, version freshness and conflicts. It does not verify that an answer fully covers the question, so a high score can accompany an answer that says part of the topic is missing from the retrieved excerpts.
- **Thresholds were calibrated on about 10 queries against one corpus** (FastAPI documentation plus a small google-genai set). A new corpus needs re-calibration with `calibrate.py`.
- **The document upload panel in the UI is a preview only.** Uploaded files are not ingested into the knowledge base yet.
- Free-tier Gemini quota limits the number of live generations per day.

## Future work

- Summarize the actual differences between versions for changed pages
- Document ingestion from the upload panel into the vector database
- Answer-level faithfulness checking (does every claim map to a cited chunk?)
- Version selection from the question ("in FastAPI 0.95...")
- Evaluation harness: standard RAG vs ReliableRAG 2.0 on outdated-citation rate
- Multi-framework documentation support

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Retrieval | FAISS, Sentence Transformers, `BAAI/bge-small-en-v1.5` |
| Generation | Google Gemini API |
| Agents | Custom supervisor-controlled multi-agent pipeline |
| Versioning | `packaging` (semantic versions) |
| UI | Streamlit, pandas |

---

## Team

| Name | Role |
|---|---|
| **Emaan Shahid** | Team leader: AI, RAG and integration lead (agents, retrieval, Gemini, reliability scoring) |
| **Ali Ahmed** | Frontend and UI developer (dashboard, agent workflow view) |
| **Mohammad Ali** | Documentation, testing and presentation (README, diagrams, slides, demo video) |

Emaan Shahid, B.S. Computer Science, University of Central Punjab.

### Branch workflow

| Branch | Purpose |
|---|---|
| `main` | Stable version, changes only through Pull Requests |
| `ai-backend` | Agents, retrieval improvements, Gemini integration |
| `frontend` | Dashboard UI |
| `docs-presentation` | README, diagrams, slides, demo materials |

---

## License

MIT License