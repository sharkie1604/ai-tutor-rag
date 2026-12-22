"""Unit tests for app.store."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from app import config as C
from app import store


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "DATA_DIR", str(tmp_path))
    store.clear_cache()
    yield
    store.clear_cache()


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    chunks = [
        {"id": "c000", "text": "Sound travels in waves.", "pages": [1], "section": "Introduction"},
        {"id": "c001", "text": "Echo is reflected sound.", "pages": [8], "section": "11.3.1 ECHO"},
    ]
    vectors = np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    digest = store.compute_file_hash(b"%PDF-1.4 fake bytes")

    topic_dir = store.save("topic123", chunks, vectors, source_hash=digest)

    assert topic_dir == os.path.join(str(tmp_path), "topic123")
    assert os.path.isfile(os.path.join(topic_dir, "chunks.json"))
    assert os.path.isfile(os.path.join(topic_dir, "vectors.npy"))
    meta = json.loads(Path(topic_dir, "meta.json").read_text(encoding="utf-8"))
    assert meta == {"source_hash": digest, "chunks": 2}

    loaded = store.load("topic123")
    assert loaded is not None
    loaded_chunks, loaded_vecs = loaded
    assert loaded_chunks == chunks
    assert loaded_vecs.dtype == np.float32
    assert loaded_vecs.shape == (2, 2)
    assert np.allclose(loaded_vecs, vectors)


def test_cache_hit_clear_cache_and_reload_from_disk(tmp_path: Path) -> None:
    chunks = [{"id": "c000", "text": "Vibrations create sound.", "pages": [1], "section": "11.1"}]
    vectors = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    store.save("sound01", chunks, vectors)

    # Modify disk copy while cached to prove cache hit serves in-memory copy first.
    chunks_path = tmp_path / "sound01" / "chunks.json"
    updated_chunks = [{"id": "c000", "text": "Reloaded from disk.", "pages": [2], "section": "11.2"}]
    chunks_path.write_text(json.dumps(updated_chunks), encoding="utf-8")

    cached = store.load("sound01")
    assert cached is not None
    assert cached[0] == chunks

    # Clear cache (simulating server restart) and verify disk reload.
    store.clear_cache("sound01")
    reloaded = store.load("sound01")
    assert reloaded is not None
    reloaded_chunks, reloaded_vecs = reloaded
    assert reloaded_chunks == updated_chunks
    assert reloaded_vecs.dtype == np.float32
    assert np.allclose(reloaded_vecs, vectors)


def test_load_missing_valid_topic_returns_none() -> None:
    assert store.load("unknown123") is None


@pytest.mark.parametrize(
    "bad_id",
    ["../../etc", "../data", "abc/def", "", "abc-123", "abc 123", "abc.123", "..", "a\\b"],
)
def test_path_traversal_and_malformed_ids_rejected(bad_id: str) -> None:
    with pytest.raises(ValueError, match="bad topicId"):
        store.tdir(bad_id)

    with pytest.raises(ValueError, match="bad topicId"):
        store.load(bad_id)


def test_save_rejects_mismatched_vector_shapes() -> None:
    chunks = [{"id": "c000", "text": "One chunk", "pages": [1], "section": "Intro"}]

    # 1D array rejected
    with pytest.raises(ValueError, match="2D numpy.ndarray"):
        store.save("valid1", chunks, np.array([1.0, 0.0], dtype=np.float32))

    # Row-count mismatch rejected
    with pytest.raises(ValueError, match="1 rows"):
        store.save("valid1", chunks, np.zeros((2, 4), dtype=np.float32))

    # Non-ndarray rejected
    with pytest.raises(ValueError, match="2D numpy.ndarray"):
        store.save("valid1", chunks, [[1.0, 0.0]])  # type: ignore[arg-type]


def test_compute_file_hash_and_find_topic_by_hash(tmp_path: Path) -> None:
    payload_a = b"%PDF-1.4 chapter 11 sound"
    payload_b = b"%PDF-1.4 other chapter"
    hash_a = store.compute_file_hash(payload_a)
    hash_b = store.compute_file_hash(payload_b)

    assert hash_a == store.compute_file_hash(payload_a)
    assert len(hash_a) == 64
    assert hash_a != hash_b

    # Non-topic files/dirs in DATA_DIR should be safely ignored.
    (tmp_path / "images.json").write_text("[]", encoding="utf-8")
    (tmp_path / "bad-dir").mkdir()
    (tmp_path / "bad-dir" / "meta.json").write_text(
        json.dumps({"source_hash": hash_a}), encoding="utf-8"
    )
    (tmp_path / "nometa1").mkdir()

    assert store.find_topic_by_hash(hash_a) is None

    chunks = [{"id": "c000", "text": "Sound wave", "pages": [1], "section": "Intro"}]
    vecs = np.array([[1.0, 0.0]], dtype=np.float32)
    store.save("chap11", chunks, vecs, source_hash=hash_a)

    assert store.find_topic_by_hash(hash_a) == "chap11"
    assert store.find_topic_by_hash(hash_b) is None
