import requests
import json

OLLAMA_URL = "http://localhost:11434"

def generate(question: str, context_chunks: list) -> str:
    context = "\n\n".join(
        f"[Chunk {i+1}]: {chunk}" 
        for i, chunk in enumerate(context_chunks)
    )

    prompt = f"""You are a helpful assistant. Answer the question using ONLY 
the context provided below. If the answer is not in the context, say 
"I don't have enough information in the provided documents."

Context:
{context}

Question: {question}

Answer:"""

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model":  "llama3.2:1b",
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )
        resp.raise_for_status()
        return resp.json()["response"]

    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Make sure Ollama is running."

    except requests.exceptions.Timeout:
        return "Error: Ollama took too long to respond. Try a shorter question."

    except KeyError:
        return f"Error: Unexpected response from Ollama: {resp.text[:200]}"

    except Exception as e:
        return f"Error generating answer: {str(e)}"