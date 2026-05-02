import requests

OLLAMA_URL = "http://localhost:11434"

def embed(text: str) -> list:
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={
                "model":  "nomic-embed-text",
                "prompt": text
            },
            timeout=60
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    except requests.exceptions.ConnectionError:
        raise Exception("Cannot connect to Ollama. Make sure it is running.")

    except requests.exceptions.Timeout:
        raise Exception("Ollama embedding timed out.")

    except KeyError:
        raise Exception(f"Unexpected Ollama response: {resp.text[:200]}")

def ollama_status() -> dict:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        return {"online": True, "models": models}
    except Exception:
        return {"online": False, "models": []}