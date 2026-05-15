# VectorDB — From Scratch in Pure Python

> A fully working Vector Database built from scratch in Python — no Pinecone, no Chroma, no FAISS.  
> Implements HNSW, KD-Tree, and Brute Force search with a RAG pipeline powered by a local LLM via Ollama.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Ollama](https://img.shields.io/badge/Ollama-0.22-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Why This Exists

Most developers use vector databases as black boxes — plug in Pinecone, call an API, done.

This project is the opposite: every core component is implemented from scratch in pure Python.  
No C++ bindings. No external vector DB libraries. Just algorithms, math, and code.

**What you can actually learn from this repo:**
- How HNSW builds and traverses a multilayer proximity graph
- Why KD-Trees work well in low dimensions but degrade at high dimensions
- How cosine similarity differs from Euclidean distance in embedding space
- How a RAG pipeline connects embeddings → retrieval → LLM answer generation

---

## Features

| Feature | Details |
|---|---|
| Search Algorithms | HNSW, KD-Tree, Brute Force |
| Distance Metrics | Cosine, Euclidean, Manhattan |
| Embeddings | Ollama `nomic-embed-text` (768D) |
| LLM | Ollama `llama3.2` (runs locally) |
| RAG Pipeline | Document ingestion → semantic search → LLM answer |
| Visualization | 2D PCA scatter plot of embedding space |
| API | Full REST API via FastAPI |
| Dependencies | Zero C++ libs — pure Python |

---

## Architecture

```
Your Document
      │
      ▼
Text Chunking
      │
      ▼
Ollama nomic-embed-text  →  768-dimensional vector
      │
      ▼
Vector Index (HNSW / KD-Tree / Brute Force)
      │
      ▼
Query → Embed → Nearest Neighbor Search
      │
      ▼
Top-K Chunks → Ollama llama3.2 → Answer
```

---

## Algorithms Explained

### HNSW (Hierarchical Navigable Small World)
- Builds a multilayer graph where each node connects to its nearest neighbors
- Search complexity: **O(log N)** — scales well to millions of vectors
- Best for: production-like semantic search over large document sets

### KD-Tree (K-Dimensional Tree)
- Binary space partitioning tree that splits the vector space at each node
- Search complexity: **O(log N)** in low dimensions, degrades toward **O(N)** above ~20 dims
- Best for: understanding the limits of tree-based indexing at high dimensionality

### Brute Force
- Computes distance from the query to every stored vector
- Search complexity: **O(N)** — exact results, no approximation
- Best for: correctness baseline and benchmarking other algorithms against

---

## Tech Stack

- **Backend:** FastAPI + pure Python
- **Embeddings:** Ollama `nomic-embed-text` (768D vectors)
- **LLM:** Ollama `llama3.2` (local inference)
- **Visualization:** PCA (scikit-learn) + scatter plot
- **Frontend:** Vanilla HTML/CSS/JS

---

## Setup

### Prerequisites
- Python 3.12+
- [Ollama](https://ollama.com) installed locally

### 1. Clone the repo
```bash
git clone https://github.com/harsh-0905/vectordb-from-scratch.git
cd vectordb-from-scratch
```

### 2. Install Python dependencies
```bash
pip install fastapi uvicorn numpy scipy scikit-learn requests ollama
```

### 3. Pull models and start Ollama
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
ollama serve
```

### 4. Start the server
```bash
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

### 5. Open in browser
```
http://localhost:8080
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/insert` | Add a document and store its embedding |
| `POST` | `/search` | Search using selected algorithm + metric |
| `POST` | `/rag/query` | Ask a question — retrieves context + LLM answers |
| `GET` | `/visualize` | Returns PCA scatter plot data |
| `GET` | `/algorithms` | List available search algorithms |

---

## Project Structure

```
vectordb-from-scratch/
├── main.py                  # FastAPI app + API routes
├── algorithms/
│   ├── hnsw.py              # HNSW index implementation
│   ├── kdtree.py            # KD-Tree implementation
│   └── brute_force.py       # Brute force search
├── rag/
│   └── pipeline.py          # RAG pipeline (embed → retrieve → generate)
├── index.html               # Frontend UI
├── requirements.txt
└── README.md
```

---

## Author

**Harsh Yadav**  
MCA Final Year @ JSSATE Noida  
[GitHub](https://github.com/harsh-0905) · [Portfolio](https://portfolio-7ivq.vercel.app) · [LinkedIn](https://www.linkedin.com/in/harshyadav95-dev)
