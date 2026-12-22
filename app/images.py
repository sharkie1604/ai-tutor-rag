"""Curated diagram metadata loading, embedding index construction, and weighted retrieval."""

from __future__ import annotations

import json
import os

import numpy as np

from . import config as C, llm

_REQUIRED_KEYS = ("id", "filename", "title", "keywords", "description")


def load_images(path: str = "data/images.json") -> list[dict[str, object]]:
    """Load curated diagram metadata and verify every referenced image file exists."""
    with open(path, encoding="utf-8") as f:
        items = json.load(f)

    if not isinstance(items, list):
        raise ValueError("images metadata must be a JSON list")

    for it in items:
        if not isinstance(it, dict) or any(k not in it for k in _REQUIRED_KEYS):
            raise ValueError(f"Image metadata entry missing required keys {_REQUIRED_KEYS}: {it}")
        filename = str(it["filename"])
        img_path = os.path.join("static/images", filename)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Missing image file: {filename}")

    return items


def image_text(it: dict[str, object]) -> str:
    """Format an image metadata entry with the mandatory `search_document:` prefix."""
    keywords = ", ".join(str(k) for k in it["keywords"])  # type: ignore[union-attr]
    return f"search_document: {it['title']}. {keywords}. {it['description']}"


def build_image_index(items: list[dict[str, object]]) -> np.ndarray:
    """Embed all curated diagram descriptions into an L2-normalized float32 matrix."""
    if not items:
        return np.empty((0, 0), dtype=np.float32)
    return llm.embed([image_text(i) for i in items])


def score_images(
    query: str,
    answer_text: str,
    items: list[dict[str, object]],
    img_vecs: np.ndarray,
) -> np.ndarray:
    """Compute raw blended cosine + keyword tie-breaker scores for all curated diagrams."""
    if not items or len(img_vecs) == 0:
        return np.empty(0, dtype=np.float32)

    qv = llm.embed([
        "search_query: " + query,
        "search_query: " + answer_text[:500],
    ])

    # Elementwise multiply + sum avoids Apple Silicon Accelerate matmul RuntimeWarnings.
    sim_q = np.sum(img_vecs * qv[0], axis=1)
    sim_a = np.sum(img_vecs * qv[1], axis=1)
    s = 0.6 * sim_q + 0.4 * sim_a

    ql = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        s[j] += 0.03 * sum(str(k).lower() in ql for k in it["keywords"])  # type: ignore[union-attr]
    return s.astype(np.float32)


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict[str, object]],
    img_vecs: np.ndarray,
    grounded: bool = True,
) -> dict[str, object] | None:
    """Select at most one diagram using blended query+answer similarity and keyword bonus."""
    if not grounded or not items or len(img_vecs) == 0:
        return None

    s = score_images(query, answer_text, items, img_vecs)
    j = int(np.argmax(s))
    if float(s[j]) < C.IMG_MIN_SIM:
        return None

    return {
        **items[j],
        "url": f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3),
    }
