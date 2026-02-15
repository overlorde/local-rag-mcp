"""
RAG pipeline helpers: ChromaDB client management, embedding, index metadata.
"""

import gc
import hashlib
import json
import os
import time

import chromadb
import ollama

from config import EMBED_BATCH_SIZE, RAG_COLLECTION_NAME
from helpers import ensure_model_loaded, resolve_model

# Cache ChromaDB clients so we can close them before deletion (Windows locking)
_chroma_clients: dict[str, chromadb.ClientAPI] = {}


def get_chroma_client(project_dir: str) -> chromadb.ClientAPI:
    """Return a PersistentClient stored at {project}/.rag/chroma/."""
    chroma_path = os.path.join(project_dir, ".rag", "chroma")
    os.makedirs(chroma_path, exist_ok=True)
    norm_key = os.path.normpath(project_dir)
    if norm_key in _chroma_clients:
        return _chroma_clients[norm_key]
    client = chromadb.PersistentClient(path=chroma_path)
    _chroma_clients[norm_key] = client
    return client


def close_chroma_client(project_dir: str) -> None:
    """Close and remove the cached ChromaDB client to release file handles."""
    norm_key = os.path.normpath(project_dir)
    client = _chroma_clients.pop(norm_key, None)
    if client is not None:
        try:
            client.clear_system_cache()
        except Exception:
            pass
        try:
            if hasattr(client, "_system") and hasattr(client._system, "stop"):
                client._system.stop()
        except Exception:
            pass
        del client
    gc.collect()
    time.sleep(0.3)


def get_or_create_collection(client: chromadb.ClientAPI) -> chromadb.Collection:
    """Get or create the RAG chunks collection with cosine distance."""
    return client.get_or_create_collection(
        name=RAG_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def embed_batch(texts: list[str], model: str = "") -> list[list[float]]:
    """Embed a list of texts in batches of EMBED_BATCH_SIZE."""
    target = resolve_model("embed", model)
    ensure_model_loaded(target)

    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = ollama.embed(model=target, input=batch)
        all_embeddings.extend(response.embeddings)
    return all_embeddings


def chunk_id(file_path: str, start_line: int, end_line: int) -> str:
    """Deterministic SHA-256 ID for a chunk based on file + line range."""
    key = f"{file_path}:{start_line}-{end_line}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def meta_path(project_dir: str) -> str:
    return os.path.join(project_dir, ".rag", "index_meta.json")


def save_index_meta(project_dir: str, meta: dict) -> None:
    """Save index metadata to .rag/index_meta.json."""
    path = meta_path(project_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_index_meta(project_dir: str) -> dict | None:
    """Load index metadata, or None if not indexed."""
    path = meta_path(project_dir)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
