"""Unit tests for data/images.json and app.images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app import config as C
from app import images, llm


def test_load_real_images_metadata_and_compression_fix() -> None:
    items = images.load_images("data/images.json")

    assert len(items) == 6
    assert [it["id"] for it in items] == [
        "img_001",
        "img_002",
        "img_003",
        "img_004",
        "img_005",
        "img_006",
    ]
    for it in items:
        assert (Path("static/images") / str(it["filename"])).is_file()

    by_id = {it["id"]: it for it in items}
    comp = by_id["img_005"]
    assert comp["filename"] == "CompressionAndRefraction.png"
    assert comp["title"] == "Compression and Rarefaction"
    assert "refraction" not in str(comp["title"]).lower()
    assert all("refraction" not in str(k).lower() for k in comp["keywords"])


def test_load_images_raises_on_missing_file(tmp_path: Path) -> None:
    bad_json = tmp_path / "images.json"
    bad_json.write_text(
        json.dumps(
            [
                {
                    "id": "img_999",
                    "filename": "nonexistent_diagram_999.png",
                    "title": "Missing",
                    "keywords": ["missing diagram"],
                    "description": "Does not exist on disk.",
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="nonexistent_diagram_999.png"):
        images.load_images(str(bad_json))


def test_image_text_prefix_and_fields() -> None:
    it = {
        "id": "img_001",
        "filename": "SchoolBellVibration.png",
        "title": "School Bell Vibration",
        "keywords": ["school bell", "hammer striking bell"],
        "description": "Bell vibrates when struck.",
    }
    txt = images.image_text(it)
    assert txt.startswith("search_document: ")
    assert "School Bell Vibration" in txt
    assert "school bell, hammer striking bell" in txt
    assert "Bell vibrates when struck." in txt


def test_build_image_index_empty_and_nonempty(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = images.build_image_index([])
    assert empty.shape == (0, 0)
    assert empty.dtype == np.float32

    monkeypatch.setattr(C, "FAKE_MODELS", True)
    items = images.load_images("data/images.json")
    vecs = images.build_image_index(items)
    assert vecs.shape == (6, 256)
    assert vecs.dtype == np.float32


def test_pick_image_skips_embed_when_ungrounded(monkeypatch: pytest.MonkeyPatch) -> None:
    items = images.load_images("data/images.json")
    img_vecs = np.eye(6, dtype=np.float32)

    embed_calls = 0

    def fail_if_called(texts: list[str]) -> np.ndarray:
        nonlocal embed_calls
        embed_calls += 1
        return np.zeros((len(texts), 6), dtype=np.float32)

    monkeypatch.setattr(llm, "embed", fail_if_called)

    assert images.pick_image("Anything", "Answer", items, img_vecs, grounded=False) is None
    assert embed_calls == 0


def test_pick_image_scoring_truncation_tiebreak_and_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [
        {
            "id": "img_a",
            "filename": "SchoolBellVibration.png",
            "title": "Bell",
            "keywords": ["school bell", "hammer striking"],
            "description": "Bell diagram.",
        },
        {
            "id": "img_b",
            "filename": "VocalCordsDiagram.png",
            "title": "Vocal Cords",
            "keywords": ["vocal cords", "vibrating air"],
            "description": "Vocal cords diagram.",
        },
    ]
    img_vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    captured_inputs: list[list[str]] = []

    def fake_embed(texts: list[str]) -> np.ndarray:
        captured_inputs.append(texts)
        # Equal base similarity (0.50 each) before keyword tie-breaker:
        # 0.6 * 0.50 + 0.4 * 0.50 = 0.50 for both.
        return np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)

    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(C, "IMG_MIN_SIM", 0.50)

    long_answer = "vocal cords create vibrating air " + ("x" * 600)
    picked = images.pick_image("How do humans speak?", long_answer, items, img_vecs, grounded=True)

    # Verify search_query prefix and 500-char answer truncation.
    assert len(captured_inputs) == 1
    assert captured_inputs[0][0] == "search_query: How do humans speak?"
    assert captured_inputs[0][1] == "search_query: " + long_answer[:500]
    assert len(captured_inputs[0][1]) == len("search_query: ") + 500

    # img_b wins via +0.03 * 2 = +0.06 keyword bonus -> score = 0.56
    assert picked is not None
    assert picked["id"] == "img_b"
    assert picked["url"] == "/static/images/VocalCordsDiagram.png"
    assert picked["score"] == 0.56

    # Verify threshold suppression when IMG_MIN_SIM is higher than 0.56.
    monkeypatch.setattr(C, "IMG_MIN_SIM", 0.60)
    assert images.pick_image("How do humans speak?", long_answer, items, img_vecs, grounded=True) is None
