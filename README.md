# Production-Grade Enterprise RAG System

A robust, enterprise-grade Retrieval-Augmented Generation (RAG) system containerized with Docker, built using **FastAPI** and **LangChain**, and designed specifically for querying large, high-stakes knowledge bases such as legal briefs, compliance documentation, and corporate policies.

---

## 🏗️ Architectural Core

The architecture is explicitly engineered for **high-fidelity keyword matching and deep semantic comprehension** while enforcing a **zero-hallucination policy** suitable for legal domains.

```
                  ┌──────────────────────────────┐
                  │   Incoming Raw Documents     │
                  │ (PDF, DOCX, Markdown, TXT)   │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │    Pre-processing Engine     │
                  │ (Whitespace & Cleaner)       │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │    Token-safe Splitter       │
                  │  (Recursive: 750 tokens)     │
                  └──────┬───────────────┬───────┘
                         │               │
        ┌────────────────┘               └────────────────┐
        ▼                                                 ▼
┌──────────────┐                                  ┌──────────────┐
│  Dense Vector│                                  │ Sparse BM25  │
│  Chroma DB   │                                  │ Keyword Index│
└──────┬───────┘                                  └──────┬───────┘
       │                                                 │
       └────────────────┐               ┌────────────────┘
                        ▼               ▼
                  ┌──────────────────────────────┐
                  │      Ensemble Retriever      │
                  │ (De-duplicated Unified List) │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │       Semantic Reranker      │
                  │  (Cohere or Cross-Encoder)   │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │    Zero-Hallucination Prompt │
                  │  (LLM Temp = 0.0 + Sources)  │
                  └──────────────────────────────┘
```

---

## 🛠️ Features & Technical Specifications

1. **Intelligent Ingestion Pipeline**:
   - Out-of-the-box loaders for **PDFs (`PyPDFLoader`)**, **Word Docs (`Docx2txtLoader`)**, and **Markdown (`TextLoader`)**.
   - Custom regex cleaners to scrub double spacing, redundant page/section numbering artifacts, and non-printable control characters, improving indexing quality.
2. **Recursive Token-Safe Chunking**:
   - Uses `RecursiveCharacterTextSplitter` configured for `750` tokens (~3000 characters) with a `150` token overlap (20%).
   - *Why 750/150 size works:* Legal provisions, definitions, and compliance rules are lengthy and highly context-dependent. Too small of a chunk (e.g., 100-200 tokens) risks splitting clauses or splitting a condition from its outcome. Too large of a chunk dilutes the dense vector embedding. The 20% overlap ensures sentences extending across boundaries retain context in both chunks.
3. **Advanced Hybrid Retrieval**:
   - Combines **Dense Retrieval** (captures semantic intentions and conceptual synonyms) with **Sparse Retrieval** (BM25 - captures exact statutory citations, section labels, proper nouns, and precise figures).
4. **Context Rerank Optimization**:
   - Leverages a semantic reranking phase (via **Cohere Rerank API** or a fully local **sentence-transformers Cross-Encoder**) to score the relevance of retrieved documents against the user's query, filtering out noise and keeping context minimal.
5. **Zero-Hallucination & Low-Temperature Guardrails**:
   - Configures the LLM temperature to `0.0` to eliminate creative writing and force deterministic, logical output.
   - Instructs the system to strictly rely on the context. If the answer cannot be confidently derived, it falls back to a standardized rejection message.
   - Includes metadata provenance tracing (`source_file`, `page_number`, `date`).

---

## 📂 Project Directory Structure

```
enterprise-rag-system/
├── app/
│   ├── __init__.py
│   ├── config.py          # Environment settings loader using Pydantic Settings
│   ├── ingest.py          # Data ingestion, loading, and clean-up functions
│   ├── retriever.py       # Vector DB, BM25, Ensemble, and Reranking logic
│   ├── models.py          # FastAPI Pydantic request/response models
│   └── main.py            # FastAPI main application endpoints
├── documents/             # Storage folder for raw source documents
├── chroma_db/             # Folder for persistent ChromaDB storage
├── Dockerfile             # Production-optimized multi-stage Docker build
├── requirements.txt       # Lock-versioned dependencies
├── .env.example           # Example environmental variables configuration
├── test_rag_pipeline.py   # Complete offline verification testing script
└── README.md              # This document
```

---

## ⚡ Setup & Installation

### Option A: Local Installation

#### 1. Setup Python Virtual Environment
Ensure you have Python 3.11+ installed. Run:
```bash
python -m venv venv
venv\Scripts\activate      # On Windows
source venv/bin/activate    # On Linux/macOS
```

#### 2. Install Project Dependencies
```bash
pip install -r requirements.txt
```

#### 3. Environment Settings (`.env`)
Copy `.env.example` to `.env`:
```bash
copy .env.example .env     # On Windows
cp .env.example .env       # On Linux/macOS
```
Open `.env` and fill in your API credentials. You can set `EMBEDDING_PROVIDER=huggingface` and `RERANK_PROVIDER=local` (or `none`) to run the system **entirely offline** without external APIs!

---

## 🧪 Verifying the Pipeline (Local Script)

We have provided a verification script `test_rag_pipeline.py` that processes files, indices them, and queries the RAG system directly without having to run a web server.

1. Place some PDF, DOCX, or MD files inside the `/documents` folder (a sample `documents/compliance_policy.md` is provided for you).
2. Run the pipeline test:
```bash
python test_rag_pipeline.py
```

It will execute multiple queries to evaluate answer precision and verify that the system refuses to answer out-of-domain queries (preventing hallucinations).

---

## 🚀 Running the Web Application

### Local Dev Server
Start the FastAPI server locally:
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

1. **Interactive AI Chat Dashboard (Stunning Dark-Mode UI)**: Open your browser and navigate to **[http://localhost:8000/](http://localhost:8000/)**. From this clean interface you can:
   - Drag & drop or upload new legal files dynamically.
   - Re-index and trigger database ingestion updates instantly.
   - Chat with Llama 3 (via Groq Cloud) in real-time, showing interactive expand-on-click source citation cards!
2. **Interactive API Specs (Swagger UI)**: Navigate to **[http://localhost:8000/docs](http://localhost:8000/docs)** to test the raw JSON endpoint pathways.
3. **API Documentation (Redoc)**: Navigate to **[http://localhost:8000/redoc](http://localhost:8000/redoc)**.

---

### Containerization (Docker)

This application is fully containerized for cloud or production deployments. The Dockerfile pre-downloads the HuggingFace embeddings model during build time, eliminating cold starts or timeouts on the first request.

#### 1. Build the Docker Image
```bash
docker build -t enterprise-rag-service .
```

#### 2. Run the Container
You can pass your API keys inside the Docker run parameters or mount your `.env` configuration file:
```bash
docker run -d \
  -p 8000:8000 \
  --env-file .env \
  -v ${PWD}/documents:/app/documents \
  -v ${PWD}/chroma_db:/app/chroma_db \
  --name enterprise-rag-container \
  enterprise-rag-service
```

---

## 🛡️ Anti-Hallucination & Legal Safeguards

Legal work requires strict accuracy. We have implemented several mitigations to handle hallucination risks:

| Hallucination Risk | Mitigation Strategy | Implementation Location |
| :--- | :--- | :--- |
| **Out-of-Domain Fabrications** | Instructs the LLM strictly to only rely on provided context, falling back to a standardized rejection message rather than making up answers. | `app/retriever.py` (system prompt) |
| **Diluted Semantic Focus** | Hybrid BM25 & dense search combined with Reranking keeps context length brief and noise-free. | `app/retriever.py` (Ensemble & Rerank) |
| **LLM "Creativity"** | LLM temperature is hardcoded to `0.0`. | `app/config.py` (low temp setting) |
| **Lack of Traceability** | Every answer returns metadata fields (`source_file`, `page_number`) so attorneys can audit the source. | `app/models.py` & `app/main.py` |
| **Boilerplate Interference** | Pre-processing strips structural boilerplate or footer metadata that could corrupt vector matches. | `app/ingest.py` (`clean_text`) |

---

## 📬 API Integration Example

### 1. Ingest Documents
Trigger index updates:
```bash
curl -X POST http://localhost:8000/ingest
```

### 2. Query Documents
Ask a policy question:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How long must client case files be stored for intellectual property matters?"}'
```

**Response Payload**:
```json
{
  "answer": "For matters concerning intellectual property (IP), patent claims, or trademark litigation, official client case files must be preserved for a minimum of ten (10) years.",
  "sources": [
    {
      "source_file": "compliance_policy.md",
      "page_number": 1,
      "snippet": "For matters concerning intellectual property (IP), patent claims, or trademark litigation, the retention period is extended and files must be preserved for a minimum of ten (10) years."
    }
  ]
}
```
