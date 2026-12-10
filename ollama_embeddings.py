"""Explicit Ollama embeddings for the VKU document collection."""

import os
import math
from typing import List, Sequence

import httpx


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL_NAME", "bge-m3")


class EmbeddingServiceError(RuntimeError):
    """Raised when the configured embedding model cannot produce vectors."""


def embed_texts(texts: Sequence[str], *, timeout: float = 120.0) -> List[List[float]]:
    """Embed a batch with the same local Ollama model used for indexing and search."""
    normalized = [text.strip() for text in texts]
    if not normalized or any(not text for text in normalized):
        raise ValueError("Embedding input must contain non-empty text values.")

    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": OLLAMA_EMBEDDING_MODEL, "input": normalized, "truncate": False},
            timeout=timeout,
        )
        if response.status_code == 404:
            raise EmbeddingServiceError(
                f"Ollama embedding model '{OLLAMA_EMBEDDING_MODEL}' is unavailable. "
                f"Install it with `ollama pull {OLLAMA_EMBEDDING_MODEL}`."
            )
        response.raise_for_status()
        payload = response.json()
    except EmbeddingServiceError:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        raise EmbeddingServiceError(
            f"Could not get embeddings from Ollama at {OLLAMA_BASE_URL}: {exc}"
        ) from exc

    vectors = payload.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(normalized):
        raise EmbeddingServiceError("Ollama returned an unexpected embedding response.")

    if any(not isinstance(vector, list) or not vector for vector in vectors):
        raise EmbeddingServiceError("Ollama returned inconsistent or invalid embedding dimensions.")
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1 or any(
        not isinstance(value, (int, float)) or not math.isfinite(value)
        for vector in vectors for value in vector
    ):
        raise EmbeddingServiceError("Ollama returned inconsistent or invalid embedding dimensions.")
    return [[float(value) for value in vector] for vector in vectors]
