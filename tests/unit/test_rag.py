"""Unit tests for app.rag (retrieval, pre-LLM refusal gate, grounded prompting)."""

from __future__ import annotations

import numpy as np
import pytest

from app import config as C
from app import llm, rag


def _sample_corpus() -> tuple[list[dict], np.ndarray]:
    chunks = [
        {
            "id": "c000",
            "text": "Sound is produced by vibrating objects and needs a medium to propagate.",
            "pages": [1],
            "section": "11.1 Production of Sound",
        },
        {
            "id": "c001",
            "text": "Echo is the repetition of sound caused by reflection from a distant obstacle.",
            "pages": [8, 9],
            "section": "11.3.1 ECHO",
        },
        {
            "id": "c002",
            "text": "Frequency is the number of oscillations per unit time measured in hertz.",
            "pages": [4, 5, 6],
            "section": "11.2.2 CHARACTERISTICS OF A SOUND",
        },
        {
            "id": "c003",
            "text": "Ultrasound is used to detect cracks and flaws inside metal blocks.",
            "pages": [10],
            "section": "11.5 Applications of Ultrasound",
        },
    ]
    # L2-normalized basis vectors so query vector directly controls cosine similarities.
    vectors = np.eye(4, dtype=np.float32)
    return chunks, vectors


def test_format_pages_helper() -> None:
    assert rag._format_pages([]) == "?"
    assert rag._format_pages([5]) == "5"
    assert rag._format_pages([5, 6]) == "5-6"
    assert rag._format_pages([7, 5, 6]) == "5-7"


def test_retrieve_prefix_ordering_and_dynamic_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks, vectors = _sample_corpus()
    captured_inputs: list[list[str]] = []

    def fake_embed(texts: list[str]) -> np.ndarray:
        captured_inputs.append(texts)
        return np.array([[0.2, 0.9, 0.5, 0.1]], dtype=np.float32)

    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(C, "TOP_K", 2)

    hits = rag.retrieve("What is an echo?", chunks, vectors)

    assert captured_inputs == [["search_query: What is an echo?"]]
    assert [idx for idx, _ in hits] == [1, 2]
    assert np.isclose(hits[0][1], 0.9)
    assert np.isclose(hits[1][1], 0.5)

    # Dynamic runtime change to C.TOP_K and k > len(chunks)
    monkeypatch.setattr(C, "TOP_K", 10)
    all_hits = rag.retrieve("What is an echo?", chunks, vectors)
    assert len(all_hits) == 4
    assert [idx for idx, _ in all_hits] == [1, 2, 0, 3]

    # Empty / non-positive k cases
    assert rag.retrieve("q", [], np.zeros((0, 4), dtype=np.float32)) == []
    assert rag.retrieve("q", chunks, vectors, k=0) == []


def test_pre_llm_refusal_gate_skips_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks, vectors = _sample_corpus()
    monkeypatch.setattr(C, "MIN_SIM", 0.45)
    monkeypatch.setattr(C, "TOP_K", 4)
    monkeypatch.setattr(
        llm,
        "embed",
        lambda texts: np.array([[0.20, 0.40, 0.10, 0.05]], dtype=np.float32),
    )

    chat_calls = 0

    def fake_chat(system: str, user: str) -> str:
        nonlocal chat_calls
        chat_calls += 1
        return "Should never run"

    monkeypatch.setattr(llm, "chat", fake_chat)

    res = rag.answer("What is photosynthesis?", chunks, vectors)

    assert chat_calls == 0
    assert res["answer"] == rag.REFUSAL_TEXT
    assert res["grounded"] is False
    assert res["sources"] == []
    assert np.isclose(res["top_score"], 0.40)
    assert len(res["hits"]) == 4


def test_secondary_filter_and_prompt_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks, vectors = _sample_corpus()
    monkeypatch.setattr(C, "MIN_SIM", 0.50)  # secondary cutoff = 0.40
    monkeypatch.setattr(C, "TOP_K", 4)
    # Chunk 1: 0.75 (>=0.50), Chunk 2: 0.42 (>=0.40), Chunk 0: 0.35 (<0.40), Chunk 3: 0.10 (<0.40)
    monkeypatch.setattr(
        llm,
        "embed",
        lambda texts: np.array([[0.35, 0.75, 0.42, 0.10]], dtype=np.float32),
    )

    captured: dict[str, str] = {}

    def fake_chat(system: str, user: str) -> str:
        captured["system"] = system
        captured["user"] = user
        return "An echo is reflected sound heard after reflection (p. 8-9)."

    monkeypatch.setattr(llm, "chat", fake_chat)

    res = rag.answer("Explain echo and frequency.", chunks, vectors)

    assert captured["system"] == rag.SYSTEM
    assert "CONTEXT:\n" in captured["user"]
    assert "[p.8-9 | 11.3.1 ECHO]" in captured["user"]
    assert "[p.4-6 | 11.2.2 CHARACTERISTICS OF A SOUND]" in captured["user"]
    assert "QUESTION: Explain echo and frequency.\n\nANSWER:" in captured["user"]

    # Tail chunks below MIN_SIM * 0.8 (0.40) must be excluded from CONTEXT and sources.
    assert "vibrating objects" not in captured["user"]
    assert "Ultrasound" not in captured["user"]

    assert res["grounded"] is True
    assert res["answer"] == "An echo is reflected sound heard after reflection (p. 8-9)."
    assert np.isclose(res["top_score"], 0.75)
    assert [s["chunk"] for s in res["sources"]] == ["c001", "c002"]
    assert res["sources"][0] == {
        "chunk": "c001",
        "pages": [8, 9],
        "section": "11.3.1 ECHO",
        "score": 0.75,
    }


def test_model_side_refusal_clears_grounded_and_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks, vectors = _sample_corpus()
    monkeypatch.setattr(C, "MIN_SIM", 0.45)
    monkeypatch.setattr(C, "TOP_K", 2)
    monkeypatch.setattr(
        llm,
        "embed",
        lambda texts: np.array([[0.80, 0.50, 0.10, 0.0]], dtype=np.float32),
    )
    monkeypatch.setattr(llm, "chat", lambda system, user: rag.REFUSAL_TEXT)

    res = rag.answer("What is the speed of sound in diamond?", chunks, vectors)

    assert res["answer"] == rag.REFUSAL_TEXT
    assert res["grounded"] is False
    assert res["sources"] == []
    assert np.isclose(res["top_score"], 0.80)
