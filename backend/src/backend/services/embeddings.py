import os
from pathlib import Path
from threading import Lock

from fastembed import TextEmbedding

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B-Q"
VECTOR_SIZE = 1024
QUERY_INSTRUCTION = "Given a technical query, retrieve relevant engineering passages"

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[4] / "data" / "fastembed-cache"

_embedding_model: TextEmbedding | None = None
_embedding_model_lock = Lock()


def get_embedding_model() -> TextEmbedding:
    global _embedding_model

    if _embedding_model is None:
        with _embedding_model_lock:
            if _embedding_model is None:
                cache_dir = os.getenv("FASTEMBED_CACHE_PATH", str(DEFAULT_CACHE_DIR))
                _embedding_model = TextEmbedding(
                    model_name=MODEL_NAME,
                    cache_dir=cache_dir,
                )

    return _embedding_model


def format_query(query: str) -> str:
    return f"Instruct: {QUERY_INSTRUCTION}\nQuery: {query.strip()}"


def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    model = get_embedding_model()
    return [vector.tolist() for vector in model.embed(texts)]


def embed_query(query: str) -> list[float]:
    if not query.strip():
        raise ValueError("Zapytanie nie może być puste.")

    model = get_embedding_model()
    vector = next(model.query_embed([format_query(query)]))
    return vector.tolist()
