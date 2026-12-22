"""Per-topic chunk and L2-normalized embedding persistence with path-traversal guards."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def clear_cache(topic_id: str | None = None) -> None:
    """Clear cached topic data for one topic or the entire in-memory cache."""
    if topic_id is None:
        _cache.clear()
    else:
        _cache.pop(topic_id, None)


def tdir(topic_id: str) -> str:
    """Validate `topic_id` as strictly alphanumeric and return its topic directory path."""
    if not isinstance(topic_id, str) or not topic_id.isascii() or not topic_id.isalnum():
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def compute_file_hash(data: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest of raw uploaded PDF bytes."""
    return hashlib.sha256(data).hexdigest()


def save(
    topic_id: str,
    chunks: list[dict],
    vectors: np.ndarray,
    source_hash: str | None = None,
) -> str:
    """Persist topic chunks, float32 vectors, and optional upload hash metadata to disk."""
    d = tdir(topic_id)

    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(
            f"vectors must be a 2D numpy.ndarray with {len(chunks)} rows"
        )

    arr = np.asarray(vectors, dtype=np.float32)
    os.makedirs(d, exist_ok=True)

    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    np.save(os.path.join(d, "vectors.npy"), arr)

    if source_hash:
        meta = {"source_hash": source_hash, "chunks": len(chunks)}
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    _cache[topic_id] = (chunks, arr)
    return d


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    """Load topic chunks and float32 vectors from cache or disk, or return None if missing."""
    d = tdir(topic_id)

    if topic_id in _cache:
        return _cache[topic_id]

    chunks_path = os.path.join(d, "chunks.json")
    vectors_path = os.path.join(d, "vectors.npy")
    if not (os.path.exists(chunks_path) and os.path.exists(vectors_path)):
        return None

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    vectors = np.load(vectors_path).astype(np.float32, copy=False)
    _cache[topic_id] = (chunks, vectors)
    return (chunks, vectors)


def find_topic_by_hash(source_hash: str) -> str | None:
    """Return an existing valid topic_id whose meta.json matches `source_hash`, if any."""
    if not source_hash or not os.path.isdir(C.DATA_DIR):
        return None

    for entry in sorted(os.listdir(C.DATA_DIR)):
        if not entry.isascii() or not entry.isalnum():
            continue
        topic_path = os.path.join(C.DATA_DIR, entry)
        if not os.path.isdir(topic_path):
            continue
        meta_path = os.path.join(topic_path, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and meta.get("source_hash") == source_hash:
            return entry

    return None
