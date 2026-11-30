# ReliableRAG

## Reducing Outdated Knowledge Retrieval in Versioned Software Documentation using Version-Aware RAG

![ReliableRAG Banner](screenshots/banner.png)

## Overview

ReliableRAG is a **version-aware Retrieval-Augmented Generation (RAG) system** designed to solve a major limitation of traditional RAG systems: retrieving outdated or conflicting information from versioned documentation.

Modern software documentation changes frequently. When multiple versions of documentation exist, standard RAG systems may retrieve older information because they optimize mainly for semantic similarity rather than document reliability.

ReliableRAG introduces a reliability-focused retrieval pipeline that:

- understands software documentation versions
- prioritizes the latest documentation
- detects version conflicts
- identifies outdated sources
- generates grounded answers with citations
- provides a reliability report with every response


---

# Problem Statement

Traditional Retrieval-Augmented Generation systems face challenges when working with versioned technical documentation.

For example, software documentation may contain:
FastAPI

├── 0.95.0
├── 0.100.0
├── 0.100.1
├── 0.110.0
└── 0.110.3

A normal RAG system may retrieve a highly similar but outdated document.

This can lead to:

- outdated coding recommendations
- deprecated API usage
- incorrect technical guidance
- reduced trust in AI-generated answers


---

# Our Solution

ReliableRAG enhances traditional RAG by adding a **version-awareness layer**.

Instead of only asking:

> "Which document is most similar?"

ReliableRAG asks:

> "Which document is most relevant, reliable, and up-to-date?"


The system combines:

- semantic retrieval
- version ranking
- conflict detection
- reliability scoring
- citation generation


---

# Key Features

## 🔎 Version-Aware Retrieval

Retrieves relevant documentation while considering software versions.

Supported:

- FastAPI documentation
- Multiple version collections
- Metadata-based filtering


---

## 🧠 Semantic Search

Uses:

- Sentence Transformers
- BAAI/bge-small-en-v1.5 embeddings
- FAISS vector database


Pipeline:


User Query

↓

Embedding Generation

↓

FAISS Similarity Search

↓

Relevant Documentation


---

## 📌 Version Ranking

Automatically understands semantic versions.

Example:


0.110.3
0.110.0
0.100.1
0.100.0
0.95.0

Latest versions receive higher priority.


---

## ⚠️ Conflict Detection

Detects when multiple documentation versions are retrieved.

Example:

```json
{
 "conflict": true,
 "versions": [
   "0.110.3",
   "0.110.0",
   "0.100.1"
 ],
 "latest": "0.110.3"
}

📊 Reliability Scoring
Assigns reliability scores based on documentation freshness.

Example:
Version	Reliability
0.110.3	1.00
0.110.0	0.75
0.100.1	0.50
0.100.0	0.25
0.95.0	0.00


🤖 Grounded Answer Generation
Uses Gemini to generate answers from retrieved documentation context.

The model receives:
- relevant documentation
- selected version
- source information
- reliability information
📚 Citation & Reliability Report
Every answer includes:
- technology name
- documentation version
- source file
- older versions detected
- reliability status
Example:
================================
RELIABILITY REPORT
================================

Technology:
FastAPI

Version:
0.110.3

Source:
tutorial/dependencies/index.md

Older Versions Detected:
0.110.0
0.100.1
0.100.0
0.95.0

Status:
✓ Latest documentation selected

System Architecture

Pipeline
                 User Query
                      |
                      ↓

              Embedding Model
                      |
                      ↓

             FAISS Vector Search
                      |
                      ↓

          Version-Aware Retrieval
                      |
                      ↓

              Version Ranking
                      |
                      ↓

             Conflict Detection
                      |
                      ↓

             Reliability Scoring
                      |
                      ↓

              Context Builder
                      |
                      ↓

            Gemini Answer Generation
                      |
                      ↓

          Citation + Reliability Report


Technology Stack
Artificial Intelligence
- Retrieval-Augmented Generation (RAG)
- Large Language Models
- Semantic Search
- Document Intelligence
Machine Learning
- Sentence Transformers
- BAAI/bge-small-en-v1.5
- FAISS
Backend
- Python
- Gemini API
Data Processing
- Document chunking
- Metadata extraction
- Vector indexing
Project Structure
ReliableRAG/

│
├── backend/
│
│   ├── rag/
│   │
│   │   ├── retrieval/
│   │   │   ├── version_aware_retriever.py
│   │   │   ├── version_ranker.py
│   │   │   ├── version_filter.py
│   │   │   └── conflict_detector.py
│   │   │
│   │   ├── generation/
│   │   │   └── answer_generator.py
│   │   │
│   │   ├── vectorstore/
│   │   │   └── embeddings.py
│   │   │
│   │   └── evaluation/
│   │
│   ├── vector_db/
│   │   ├── index.faiss
│   │   └── metadata.pkl
│   │
│   ├── datasets/
│   │
│   ├── test_*.py
│   │
│   └── requirements.txt
│
├── screenshots/
│
├── demo/
│
├── README.md
│
└── LICENSE


Installation
Clone Repository
git clone https://github.com/YOUR_USERNAME/ReliableRAG.git

cd ReliableRAG

Create Virtual Environment
python -m venv venv

Activate:

Windows:
venv\Scripts\activate

Linux/Mac:
source venv/bin/activate

Install Dependencies
pip install -r requirements.txt

Environment Setup
Create:
.env

Add:
GEMINI_API_KEY=your_api_key

Running the Demo
Navigate:
cd backend

Run:
python test_reliable_rag.py

Example workflow:
Question:

How does FastAPI dependency injection work?


↓

Retrieve documentation


↓

Select latest version


↓

Generate answer


↓

Display citation and reliability report

Demo
Video Demonstration
Demo:
demo/demo.mp4

The demo shows:
1. User question
2. Semantic retrieval
3. Version selection
4. Conflict detection
5. Reliability scoring
6. Grounded answer generation
7. Citation output
Screenshots
Retrieval

Answer Generation

Reliability Report

Conflict Detection

Current Limitations
- Evaluation benchmark is currently under development
- Reliability score currently focuses mainly on version freshness
- Frontend interface is planned
- Multi-language documentation support is future work
Future Work
Research Evaluation
- Benchmark dataset creation
- Precision@K
- Recall@K
- MRR
- nDCG
- Version accuracy evaluation
System Improvements
- FastAPI backend
- React frontend
- Advanced reliability scoring
- Multi-framework documentation support
- Automated documentation update tracking
Why ReliableRAG?
Traditional RAG:
Most Similar Document
        ↓
Generated Answer

ReliableRAG:
Relevant Document

+

Latest Version

+

Conflict Awareness

+

Reliability Score

+

Citation

        ↓

Trustworthy Answer

ReliableRAG moves RAG systems toward more trustworthy and reliable AI assistants for technical knowledge retrieval.
Contributors
Emaan Shahid

B.S. Computer Science
University of Central Punjab
License
MIT License

---

For the hackathon, I would also add:
1. `screenshots/banner.png` at the top (professional project cover)
2. `architecture.png` (very important)
3. a 2-minute `demo.mp4`

Those three things will make the repository look much closer to a competition-winning submission.