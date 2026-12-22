"""Ollama HTTP wrappers and deterministic offline dry-run stubs."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import httpx
import numpy as np

from app import config as C

_FAKE_EMBED_DIM = 256
_WORD_RE = re.compile(r"[a-z]+")


class LLMServiceError(RuntimeError):
    """Raised when Ollama is unreachable, times out, or returns an invalid response."""


def _fake_embed(text: str) -> np.ndarray:
    """Build a deterministic 256-dim float32 bag-of-words vector for FAKE_MODELS=1."""
    vec = np.zeros(_FAKE_EMBED_DIM, dtype=np.float32)
    for word in _WORD_RE.findall(text.lower()):
        if len(word) >= 3:
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(digest, "little") % _FAKE_EMBED_DIM
            vec[bucket] += 1.0
    return vec


def _post_ollama(endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Send a POST request to Ollama and map transport/HTTP failures to LLMServiceError."""
    url = f"{C.OLLAMA_URL}{endpoint}"
    try:
        response = httpx.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except httpx.ConnectError as exc:
        raise LLMServiceError(
            f"Cannot reach Ollama at {C.OLLAMA_URL}. Ensure Ollama is running (`ollama serve`)."
        ) from exc
    except httpx.TimeoutException as exc:
        raise LLMServiceError(
            f"Ollama request to {endpoint} timed out after {timeout:.0f}s."
        ) from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        detail = exc.response.text.strip()[:200]
        raise LLMServiceError(
            f"Ollama returned HTTP {status} for {endpoint} "
            f"(verify the model is pulled): {detail}"
        ) from exc
    except httpx.RequestError as exc:
        raise LLMServiceError(f"Ollama request failed for {endpoint}: {exc}") from exc
    except ValueError as exc:
        raise LLMServiceError(f"Ollama returned invalid JSON for {endpoint}.") from exc

    if not isinstance(data, dict):
        raise LLMServiceError(f"Ollama returned unexpected payload type for {endpoint}.")
    return data


def embed(texts: list[str]) -> np.ndarray:
    """Embed a non-empty list of strings into L2-normalized float32 vectors.

    Note: `nomic-embed-text` expects asymmetric task prefixes:
    - `"search_document: "` for document chunks and curated image descriptions
    - `"search_query: "` for user queries and generated answers
    Callers are responsible for prepending the appropriate prefix before calling `embed()`.
    """
    if not texts:
        raise ValueError("texts must not be empty")

    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts]).astype(np.float32)
    else:
        data = _post_ollama(
            "/api/embed",
            {"model": C.EMBED_MODEL, "input": texts},
            timeout=120.0,
        )
        raw_embeddings = data.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
            raise LLMServiceError("Ollama /api/embed response missing expected 'embeddings' list.")
        try:
            m = np.asarray(raw_embeddings, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise LLMServiceError("Ollama /api/embed returned non-numeric embeddings.") from exc
        if m.ndim != 2 or m.shape[0] != len(texts) or m.shape[1] == 0:
            raise LLMServiceError("Ollama /api/embed returned invalid embedding matrix shape.")

    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


def chat(system: str, user: str) -> str:
    """Generate a single grounded chat response using Ollama or the offline fake stub."""
    if C.FAKE_MODELS:
        return f"[fake-llm] {user[-200:]}"

    data = _post_ollama(
        "/api/chat",
        {
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=180.0,
    )
    message = data.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise LLMServiceError("Ollama /api/chat response missing 'message.content'.")
    return message["content"].strip()
