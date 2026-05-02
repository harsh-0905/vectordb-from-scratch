# VectorDB — From Scratch in Pure Python

> A fully working Vector Database built from scratch in Python.
> Implements HNSW, KD-Tree, and Brute Force search algorithms 
> with a RAG pipeline powered by a local LLM via Ollama.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Ollama](https://img.shields.io/badge/Ollama-0.22-orange)

## Features
- 3 Search Algorithms: HNSW, KD-Tree, Brute Force
- 3 Distance Metrics: Cosine, Euclidean, Manhattan
- 2D PCA Scatter Plot visualization
- Real document embedding via Ollama nomic-embed-text
- RAG Pipeline: ask questions about your documents
- Full REST API with FastAPI
- Zero C++ dependencies — pure Python

## Tech Stack
- Backend: FastAPI + pure Python algorithms
- Embeddings: Ollama nomic-embed-text (768D)
- LLM: Ollama llama3.2
- Frontend: Vanilla HTML/CSS/JS

## Setup
1. Install dependencies
pip install fastapi uvicorn numpy scipy scikit-learn requests ollama

2. Install and start Ollama
ollama pull nomic-embed-text
ollama pull llama3.2
ollama serve

3. Run the server
uvicorn main:app --host 0.0.0.0 --port 8080 --reload

4. Open browser
http://localhost:8080

## How It Works
Text → Vector Embedding → HNSW Index → Semantic Search → LLM Answer

## Algorithms Implemented
- HNSW: O(log N) multilayer graph search
- KD-Tree: O(log N) binary space partitioning  
- Brute Force: O(N) exact search baseline

## Author
Harsh Yadav
