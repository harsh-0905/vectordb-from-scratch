import time
import math
import json
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

from algorithms.hnsw        import HNSWIndex
from algorithms.kdtree      import KDTreeIndex
from algorithms.brute_force import BruteForce
from rag.embedder           import embed, ollama_status
from rag.generator          import generate

app = FastAPI(title="HarshDB - Vector Search Engine")

# ── Demo vector DB (16D) ──────────────────────────────────────────────────────
DIM = 16
hnsw_demo = HNSWIndex(dim=DIM)
kd_demo   = KDTreeIndex()
bf_demo   = BruteForce()

DEMO_VECTORS = [
    # CS / Algorithms
    ([0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1], "binary_tree",         "cs"),
    ([0.85,0.75,0.65,0.55,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1], "hash_table",       "cs"),
    ([0.8,0.7,0.9,0.5,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],  "linked_list",         "cs"),
    ([0.75,0.85,0.6,0.7,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],"graph_algorithm",     "cs"),
    ([0.7,0.8,0.75,0.65,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],"dynamic_programming", "cs"),
    # Mathematics
    ([0.1,0.1,0.1,0.1,0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],  "calculus",            "math"),
    ([0.1,0.1,0.1,0.1,0.85,0.75,0.65,0.55,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],"linear_algebra",    "math"),
    ([0.1,0.1,0.1,0.1,0.8,0.9,0.6,0.7,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],  "probability",         "math"),
    ([0.1,0.1,0.1,0.1,0.7,0.8,0.9,0.5,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],  "statistics",          "math"),
    ([0.1,0.1,0.1,0.1,0.75,0.65,0.85,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1],"number_theory",      "math"),
    # Food & Cooking
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1],  "sushi",               "food"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.85,0.75,0.65,0.55,0.1,0.1,0.1,0.1],"pizza",             "food"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.8,0.7,0.9,0.5,0.1,0.1,0.1,0.1],  "pasta",               "food"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.7,0.9,0.6,0.8,0.1,0.1,0.1,0.1],  "burger",              "food"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.75,0.85,0.55,0.7,0.1,0.1,0.1,0.1],"tacos",              "food"),
    # Sports & Games
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.9,0.8,0.7,0.6],  "basketball",          "sports"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.85,0.75,0.65,0.55],"football",          "sports"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.8,0.9,0.5,0.7],  "tennis",              "sports"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.7,0.6,0.9,0.8],  "swimming",            "sports"),
    ([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.75,0.85,0.8,0.5],"cricket",             "sports"),
]

# Load demo vectors into all 3 indexes
for vec, label, cat in DEMO_VECTORS:
    hnsw_demo.insert(vec, label)
    kd_demo.insert(vec, label)
    bf_demo.insert(vec, label)

# ── Document DB (768D via Ollama) ─────────────────────────────────────────────
hnsw_docs      = HNSWIndex(dim=768)
bf_docs        = BruteForce()
doc_store      = {}   # label -> {"title": ..., "text": ..., "chunk": ...}
doc_id_counter = [0]

# ── In-memory demo item store with IDs ───────────────────────────────────────
# Build a lookup: label -> (category, vector, id)
demo_item_store = {}
for idx, (vec, label, cat) in enumerate(DEMO_VECTORS):
    demo_item_store[label] = {
        "id":        idx,
        "metadata":  label.replace("_", " "),
        "category":  cat,
        "embedding": vec
    }

# dynamic items added by user (start after demo IDs)
dynamic_items  = {}
dynamic_id_ctr = [len(DEMO_VECTORS)]

# ── Request Models ────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    vector:  list
    k:       int    = 5
    metric:  str    = "cosine"
    algo:    str    = "hnsw"

class InsertRequest(BaseModel):
    metadata:  str
    category:  str
    embedding: list

class DocInsertRequest(BaseModel):
    title: str
    text:  str

class AskRequest(BaseModel):
    question: str
    k:        int = 3

# ── Helpers ───────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 250, overlap: int = 50) -> list:
    words  = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        i += size - overlap
    return chunks

def all_demo_items():
    """Return combined demo + dynamic items as a flat list."""
    items = list(demo_item_store.values())
    items += list(dynamic_items.values())
    return items

# ── Demo Vector Endpoints ─────────────────────────────────────────────────────
# ── Demo Vector Endpoints ─────────────────────────────────────────────────────

@app.get("/items")
def items():
    result = []
    for label, vec in bf_demo.store:
        # find category from DEMO_VECTORS
        cat = "cs"
        for v, lbl, c in DEMO_VECTORS:
            if lbl == label:
                cat = c
                break
        # check dynamic items
        clean = label.replace("_", " ")
        if clean in dynamic_items:
            cat = dynamic_items[clean]["category"]
        result.append({
            "id":        id(label),   # use python id as unique int
            "metadata":  label.replace("_", " "),
            "category":  cat,
            "embedding": vec
        })
    return result


@app.get("/search")
def search_get(v: str, k: int = 5, metric: str = "cosine", algo: str = "hnsw"):
    try:
        vector = [float(x) for x in v.split(",")]
        start  = time.perf_counter()

        if algo == "hnsw":
            raw = hnsw_demo.search(vector, k)
        elif algo == "kdtree":
            raw = kd_demo.search(vector, k)
        else:
            raw = bf_demo.search(vector, k, metric)

        elapsed_us = int((time.perf_counter() - start) * 1_000_000)

        # build label->category map
        label_cat = {}
        for _, lbl, c in DEMO_VECTORS:
            label_cat[lbl] = c
        for key, item in dynamic_items.items():
            label_cat[key.replace(" ", "_")] = item["category"]

        # build label->vec map for id generation
        label_vec = {}
        for vec2, lbl, _ in DEMO_VECTORS:
            label_vec[lbl] = vec2
        for _, lbl2, vec2 in bf_demo.store:
            label_vec[lbl2] = vec2

        results = []
        for label, dist in raw:
            results.append({
                "id":       abs(hash(label)) % 100000,
                "metadata": label.replace("_", " "),
                "category": label_cat.get(label, "cs"),
                "distance": dist
            })

        return {
            "results":   results,
            "latencyUs": elapsed_us,
            "algo":      algo,
            "metric":    metric
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/benchmark")
def benchmark(v: str = None, k: int = 5, metric: str = "cosine"):
    try:
        if not v:
            vector = [0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,
                      0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]
        else:
            vector = [float(x) for x in v.split(",")]

        runs = 10

        t0 = time.perf_counter()
        for _ in range(runs):
            hnsw_demo.search(vector, k)
        hnsw_us = max(1, int((time.perf_counter() - t0) * 1_000_000 / runs))

        t0 = time.perf_counter()
        for _ in range(runs):
            kd_demo.search(vector, k)
        kd_us = max(1, int((time.perf_counter() - t0) * 1_000_000 / runs))

        t0 = time.perf_counter()
        for _ in range(runs):
            bf_demo.search(vector, k, metric)
        bf_us = max(1, int((time.perf_counter() - t0) * 1_000_000 / runs))

        return {
            "hnswUs":       hnsw_us,
            "kdtreeUs":     kd_us,
            "bruteforceUs": bf_us
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/insert")
def insert(req: InsertRequest):
    # store in dynamic items
    key = req.metadata
    dynamic_items[key] = {
        "id":        abs(hash(key)) % 100000,
        "metadata":  req.metadata,
        "category":  req.category,
        "embedding": req.embedding
    }
    label = req.metadata.replace(" ", "_")
    hnsw_demo.insert(req.embedding, label)
    kd_demo.insert(req.embedding,   label)
    bf_demo.insert(req.embedding,   label)

    return {
        "status": "inserted",
        "id":     dynamic_items[key]["id"],
        "label":  req.metadata
    }


@app.delete("/delete/{item_id}")
def delete(item_id: int):
    # find in dynamic items
    for key, item in list(dynamic_items.items()):
        if item["id"] == item_id:
            del dynamic_items[key]
            bf_demo.delete(key.replace(" ", "_"))
            return {"status": "deleted", "id": item_id}

    # find in demo vectors
    for _, lbl, _ in DEMO_VECTORS:
        if abs(hash(lbl)) % 100000 == item_id:
            bf_demo.delete(lbl)
            return {"status": "deleted", "id": item_id}

    return {"status": "not_found", "id": item_id}

@app.get("/hnsw-info")
def hnsw_info():
    info = hnsw_demo.info()
    # reformat for frontend
    nodes_per_layer = [l["nodes"] for l in info["layers"]]
    edges_per_layer = [0] * len(nodes_per_layer)  # approximate
    for layer_idx, layer in enumerate(hnsw_demo.layers):
        total_edges = sum(len(neighbors) for neighbors in layer.values())
        if layer_idx < len(edges_per_layer):
            edges_per_layer[layer_idx] = total_edges
    return {
        "nodesPerLayer": nodes_per_layer,
        "edgesPerLayer": edges_per_layer,
        "totalNodes":    info["total_nodes"],
        "maxLayer":      info["max_layer"],
        "M":             info["M"],
        "efConstruction":info["ef_construction"]
    }

@app.get("/stats")
def stats():
    return {
        "demo_vectors": len(demo_item_store) + len(dynamic_items),
        "doc_chunks":   len(doc_store),
        "dim_demo":     DIM,
        "dim_docs":     768
    }

# ── Document / RAG Endpoints ──────────────────────────────────────────────────
@app.post("/doc/insert")
def doc_insert(req: DocInsertRequest):
    chunks   = chunk_text(req.text)
    inserted = []
    dims     = 0
    for i, chunk in enumerate(chunks):
        try:
            vec   = embed(chunk)
            dims  = len(vec)
            label = f"doc_{doc_id_counter[0]}"
            doc_id_counter[0] += 1
            hnsw_docs.insert(vec, label)
            bf_docs.insert(vec, label)
            doc_store[label] = {
                "id":      doc_id_counter[0] - 1,
                "title":   req.title,
                "text":    chunk,
                "chunk":   i,
                "preview": chunk[:120] + "..." if len(chunk) > 120 else chunk,
                "words":   len(chunk.split())
            }
            inserted.append(label)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    return {
        "status":   "inserted",
        "chunks":   len(inserted),
        "labels":   inserted,
        "dims":     dims
    }

@app.get("/doc/list")
def doc_list():
    return list(doc_store.values())

@app.delete("/doc/delete/{doc_id}")
def doc_delete(doc_id: int):
    to_remove = None
    for label, doc in doc_store.items():
        if doc["id"] == doc_id:
            to_remove = label
            break
    if to_remove:
        del doc_store[to_remove]
        bf_docs.delete(to_remove)
        return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="Document not found")

@app.post("/doc/search")
def doc_search(req: AskRequest):
    try:
        q_vec   = embed(req.question)
        results = hnsw_docs.search(q_vec, req.k)
        contexts = []
        for label, score in results:
            if label in doc_store:
                doc = doc_store[label]
                contexts.append({
                    "title":    doc["title"],
                    "text":     doc["text"],
                    "distance": score
                })
        return {"contexts": contexts}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/doc/ask")
def doc_ask(req: AskRequest):
    try:
        q_vec   = embed(req.question)
        results = hnsw_docs.search(q_vec, req.k)
        contexts = []
        chunks   = []
        for label, score in results:
            if label in doc_store:
                doc = doc_store[label]
                chunks.append(doc["text"])
                contexts.append({
                    "title":    doc["title"],
                    "text":     doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
                    "distance": score
                })
        if not chunks:
            return {
                "answer":   "No documents found. Please insert documents first.",
                "contexts": [],
                "model":    "llama3.2"
            }
        answer = generate(req.question, chunks)
        return {
            "answer":   answer,
            "contexts": contexts,
            "model":    "llama3.2"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
def status():
    s = ollama_status()
    return {
        "ollamaAvailable": s["online"],
        "models":          s["models"],
        "embedModel":      "nomic-embed-text",
        "genModel":        "llama3.2:1b",
        "docCount":        len(doc_store),
        "docDims":         768
    }

# ── Serve Frontend ────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return FileResponse("index.html")