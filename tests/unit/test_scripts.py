"""Unit tests for scripts.calibrate and scripts.chunk_experiment (offline FAKE_MODELS=1)."""

from __future__ import annotations

import numpy as np
import pytest

from app import chunker, config as C, images, llm
from scripts import calibrate, chunk_experiment


def test_suggest_threshold_margin_and_overlap() -> None:
    clean = calibrate.suggest_threshold([0.62, 0.71, 0.80], [0.21, 0.34, 0.40])
    assert clean["min_pos"] == 0.62
    assert clean["max_neg"] == 0.40
    assert np.isclose(clean["margin"], 0.22)
    assert clean["threshold"] == 0.51
    assert clean["overlap"] is False

    overlapping = calibrate.suggest_threshold([0.42, 0.65], [0.46, 0.30])
    assert overlapping["overlap"] is True
    assert overlapping["margin"] < 0
    assert overlapping["threshold"] == 0.44


def test_calibrate_helpers_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)

    chunks_vecs = llm.embed(
        [
            "search_document: Sound is produced by vibrating objects and tuning forks.",
            "search_document: Echo happens by reflection of sound from distant surfaces.",
        ]
    )
    text_scores = calibrate.score_text_queries(
        ["How do vibrating objects produce sound?", "How do I bake a cake?"],
        chunks_vecs,
    )
    assert len(text_scores) == 2
    assert all(isinstance(q, str) and isinstance(s, float) for q, s in text_scores)
    assert text_scores[0][1] > text_scores[1][1]

    items = images.load_images("data/images.json")
    img_vecs = images.build_image_index(items)
    img_res = calibrate.score_image_queries(
        calibrate.DIAGRAM_QUERIES,
        calibrate.NO_DIAGRAM_QUERIES,
        items,
        img_vecs,
    )
    assert len(img_res["diagram"]) == 6
    assert len(img_res["no_diagram"]) == 5
    assert all("expected_id" in r and "top_id" in r and isinstance(r["score"], float) for r in img_res["diagram"])
    assert all("top_id" in r and isinstance(r["score"], float) for r in img_res["no_diagram"])


def test_chunk_experiment_for_size_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)

    pages = [
        {
            "page": 1,
            "text": (
                "11.1 Production of Sound\n"
                "Sound is produced by vibrating objects and vocal cords in humans. "
                "The speed of sound in air is 331 m/s at 0 C and 344 m/s at 22 C.\n"
                "11.2 Propagation of Sound\n"
                "Compression is the region of high pressure and rarefaction is the region of low pressure. "
                "Frequency is measured in hertz and loudness depends on amplitude."
            ),
        },
        {
            "page": 2,
            "text": (
                "11.3 Reflection of Sound\n"
                "To hear an echo the minimum time is 0.1 s and distance is 17.2 m. "
                "Repeated reflection causes reverberation while conical horns guide sound. "
                "Ultrasound detects flaws in metal and a hearing aid uses a microphone."
            ),
        },
    ]
    probes = [
        {"name": "speed", "q": "What is the speed of sound in air 331 344?", "expect_all": ["331", "344"]},
        {"name": "echo", "q": "What is minimum time 0.1 and distance 17.2 for echo?", "expect_all": ["0.1", "17.2"]},
    ]

    metrics = chunk_experiment.run_experiment_for_size(pages, target_words=30, overlap_words=8, probes=probes)

    for key in (
        "target_words",
        "overlap_words",
        "num_chunks",
        "avg_words",
        "min_words",
        "max_words",
        "top1_hits",
        "top4_hits",
        "total_probes",
        "avg_top1_sim",
        "avg_context_words",
        "index_seconds",
        "missed_top1",
        "missed_top4",
    ):
        assert key in metrics

    assert metrics["target_words"] == 30
    assert metrics["overlap_words"] == 8
    assert metrics["num_chunks"] >= 2
    assert metrics["total_probes"] == 2
    assert metrics["top4_hits"] == 2
    assert metrics["avg_context_words"] > 0
