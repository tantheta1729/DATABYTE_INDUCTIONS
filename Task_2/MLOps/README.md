# ⚕️ Healthcare RAG Assistant: Zero-Hallucination Clinical Retrieval System

An air-gapped, privacy-first Retrieval-Augmented Generation (RAG) system built for querying sensitive medical documents. Designed with strict multi-tenant data isolation, local LLM inference, and cosine similarity distance thresholding to eliminate medical hallucinations.

---

## 📋 Table of Contents
1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [Repository Structure](#-repository-structure)
4. [Tech Stack & Tech Specs](#-tech-stack--tech-specs)
5. [System Architecture & MLOps Pipeline](#-system-architecture--mlops-pipeline)
6. [API Endpoints Reference](#-api-endpoints-reference)
7. [Installation & Local Setup](#-installation--local-setup)
8. [Testing & Clinical Validation](#-testing--clinical-validation)
9. [MLOps Safeguards & Enterprise Features](#-mlops-safeguards--enterprise-features)
10. [Production Roadmap](#-production-roadmap)

---

## 🎯 Overview

Deploying Large Language Models (LLMs) in clinical settings requires strict compliance with privacy regulations (e.g., HIPAA) and absolute prevention of factual hallucinations. 

The **Healthcare RAG Assistant** provides a local, offline solution that processes uploaded medical documents (PDF, DOCX, TXT), embeds them into a vector space, and generates responses strictly grounded in retrieved source context using a locally hosted LLM via Ollama.

---

## ✨ Key Features

* **100% Offline & Air-Gapped:** Zero external API dependencies or cloud calls—embeddings and generation run entirely on host hardware.
* **Multi-Tenant Data Isolation:** Documents and vector embeddings are strictly scoped to the uploading user using metadata-level database filtering (`where={"user": username}`).
* **Zero Medical Hallucinations:** Enforces a rigid system prompt and cosine distance cut-off (`dist <= 0.80`) to reject low-confidence context.
* **Conversational Fallback Routing:** Intelligently handles non-clinical conversational queries (e.g., "Hello") without polluting the medical RAG context.
* **JWT Authentication:** Secure password hashing with `bcrypt` and token-based route authorization.
* **Grounded Source Citations:** Every generated clinical answer displays the exact source document, chunk index, context snippet, and distance score.

---

## 📁 Repository Structure

    DATABYTE-TASK-2/
    ├── chroma_db/               # Local persistent Vector DB storage
    ├── models/
    │   └── schemas.py           # Pydantic data models & request/response schemas
    ├── rag/
    │   ├── generator.py         # Ollama LLM integration & prompt construction
    │   ├── ingestion.py         # Parsing (PDF/DOCX/TXT), chunking & vector storage
    │   └── retriever.py         # Cosine search, user scoping & distance thresholding
    ├── app.js                   # Frontend JavaScript (State management & API calls)
    ├── auth.py                  # JWT creation, verification & bcrypt password hashing
    ├── config.py                # Centralized system configurations & hyperparameters
    ├── index.html               # Responsive UI (Login, upload drag-and-drop & chat)
    ├── main.py                  # FastAPI REST API routes & middleware
    ├── requirements.txt         # Project dependencies
    └── users.json               # Local user authentication storage

---

## 🛠️ Tech Stack & Tech Specs

| Component | Technology / Model | Details |
| :--- | :--- | :--- |
| **Backend Framework** | FastAPI (Python 3.9+) | Asynchronous RESTful API |
| **Vector Database** | ChromaDB | Local persistent storage using HNSW Cosine Index |
| **Embedding Model** | `all-MiniLM-L6-v2` | 384-dimensional dense vectors (SentenceTransformers) |
| **LLM Engine** | Ollama (`mistral` / `llama3`) | Local inference running on CPU/GPU |
| **Authentication** | PyJWT + Passlib (`bcrypt`) | OAuth2 Password Bearer Token scheme |
| **Frontend** | HTML5 / Vanilla JS / CSS3 | Dynamic state management & persistent sessions |

---

## 🔄 System Architecture & MLOps Pipeline

### 1. Ingestion Pipeline
1. **Document Parsing:** Accepts `.pdf` (PyMuPDF / pdfplumber), `.docx` (python-docx), and `.txt` files.
2. **Boundary-Aware Chunking:** Text is split into **500-character chunks** with a **50-character overlap**, ensuring sentence boundaries (`. `) are respected to maintain medical context integrity.
3. **Tenant Tagging:** Chunks are embedded locally via `all-MiniLM-L6-v2` and injected into ChromaDB with explicit metadata: `{"source": filename, "chunk_index": i, "user": username}`.

### 2. Retrieval & Guardrail Pipeline
1. **Scoped Querying:** User queries are embedded into the 384-dimensional space. ChromaDB executes a query filtered strictly by `where={"user": username}`.
2. **Distance Filtering:** Retrived chunks undergo threshold evaluation. Any vector with a Cosine Distance **> 0.80** is discarded as irrelevant.
3. **Prompt Construction:** Valid chunks are formatted into a structured context block with clear numerical citations (`[1]`, `[2]`).

### 3. Generation & Fallback
* **Grounded Path:** If relevant context passes the distance filter, it is passed to Ollama along with the conversation history and a strict grounding prompt.
* **Conversational Fallback:** If zero chunks meet the distance threshold, the request routes to a conversational fallback handler to respond politely to greetings or explain that no relevant document source was found.

---

## 🔌 API Endpoints Reference

### Authentication Routes
* `POST /register` — Register a new account (`username`, `password`).
* `POST /login` — Authenticate and receive a OAuth2 Bearer JWT token.
* `GET /profile` — Retrieve logged-in user profile details (Requires Auth).

### System & Document Routes
* `GET /` — API health check and Ollama connection status.
* `GET /status` — Fetch total ingested chunks, active model name, and user document list (Requires Auth).
* `POST /upload` — Ingest a medical document (`multipart/form-data`) into the database (Requires Auth).
* `POST /ask` — Submit a question and retrieve grounded LLM response with cited chunks (Requires Auth).
* `DELETE /reset` — Clear ChromaDB collection (Developer use).

---

## ⚙️ Installation & Local Setup

### 1. Prerequisites
Ensure you have Python 3.9+ and Ollama installed on your machine.

### 2. Start Ollama
Open your terminal and serve the Ollama engine, then pull the target model:

    ollama serve
    ollama pull mistral

### 3. Environment Setup
Clone the repository and install the necessary dependencies:

    git clone [https://github.com/jaiswalatharva2804-rgb/databyte-task-2.git](https://github.com/jaiswalatharva2804-rgb/databyte-task-2.git)
    cd databyte-task-2
    pip install -r requirements.txt

*(Or manually install required libraries)*:

    pip install fastapi uvicorn chromadb sentence-transformers PyMuPDF pdfplumber python-docx passlib bcrypt pyjwt httpx python-multipart

### 4. Launch Application
Start the FastAPI server:

    uvicorn main:app --reload

Open `index.html` directly in your browser or serve it via any static HTTP server.

---

## 🧪 Testing & Clinical Validation

To verify the system's performance end-to-end, upload the provided sample medical documents and run the following evaluation queries:

1. **Diabetes Guidelines Test:**
   * *Query:* `"What is the first-line treatment for Type 2 diabetes?"`
   * *Expected Result:* Identifies Metformin as initial pharmacological therapy with low distance score (`~0.3 - 0.5`).
2. **Paracetamol Drug Sheet Test:**
   * *Query:* `"What is the maximum daily dose of paracetamol for an adult?"`
   * *Expected Result:* Returns 4000 mg (4 g) in 24 hours with exact chunk citations.
3. **Metformin Label Test:**
   * *Query:* `"What are the contraindications to metformin?"`
   * *Expected Result:* Lists renal impairment/dysfunction and severe hypersensitivity.

---

## 🛡️ MLOps Safeguards & Enterprise Features

* **Multi-Tenant Security:** Metadata filter key matching guarantees complete privacy across user accounts.
* **Memory Management:** Keeps context payload lightweight (~5,000 characters for `top_k=5`) to allow low-latency execution on 8 GB RAM CPU environments.
* **Auditability:** Outputs exact distance scores in response payloads for evaluation and telemetry tracking.

---

## 📈 Production Roadmap

* **Inference Streaming:** Implementing Server-Sent Events (SSE) to stream tokens to the UI in real-time.
* **Reranking Stage:** Integrating a cross-encoder reranker (e.g., `bge-reranker-base`) after initial vector retrieval to improve top-k precision.
* **Database Scaling:** Migrating from file-backed persistent storage (`users.json`) to PostgreSQL for user credential management.
