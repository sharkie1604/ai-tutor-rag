"""Integration tests for FastAPI endpoints in app.main."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import config as C
from app import llm, main, store


@pytest.fixture(autouse=True)
def _isolated_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "MIN_SIM", 0.45)
    monkeypatch.setattr(C, "IMG_MIN_SIM", 0.50)
    monkeypatch.setattr(main, "IMG_VECS", None)
    store.clear_cache()
    yield
    store.clear_cache()
    main.IMG_VECS = None


def _build_sound_pdf_bytes(extra_section: str = "") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    body = (
        "11.1 Production of Sound\n"
        "Sound is produced by vibrating objects such as a vibrating tuning fork and a school bell. "
        "Vibrating objects set surrounding air particles into vibration to produce sound.\n\n"
        "11.2 Propagation of Sound\n"
        "Sound travels through a material medium as alternating compressions and rarefactions. "
        "Sound waves require a material medium and cannot travel through a vacuum.\n\n"
        f"{extra_section}"
    )
    page.insert_textbox(pymupdf.Rect(40, 50, 560, 700), body)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _build_blank_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page(width=600, height=800)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _upload_sample(client: TestClient, pdf_bytes: bytes, filename: str = "chapter.pdf"):
    return client.post(
        "/upload",
        files={"file": (filename, pdf_bytes, "application/pdf")},
    )


def test_upload_happy_path_and_persistence(tmp_path: Path) -> None:
    client = TestClient(main.app)
    res = _upload_sample(client, _build_sound_pdf_bytes(), "Sound.pdf")

    assert res.status_code == 200
    body = res.json()
    topic_id = body["topicId"]
    assert isinstance(topic_id, str) and topic_id.isalnum()
    assert body["pages"] == 1
    assert body["chunks"] >= 1

    topic_dir = tmp_path / topic_id
    assert (topic_dir / "chunks.json").is_file()
    assert (topic_dir / "vectors.npy").is_file()
    assert (topic_dir / "meta.json").is_file()


def test_upload_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(main.app)

    # Non-.pdf extension -> 400
    r_ext = client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert r_ext.status_code == 400

    # .txt disguised as .pdf (missing %PDF magic bytes) -> 400
    r_magic = client.post(
        "/upload",
        files={"file": ("fake.pdf", b"This is plain text not a PDF", "application/pdf")},
    )
    assert r_magic.status_code == 400
    assert "not a real PDF" in r_magic.json()["detail"]

    # Oversized upload -> 413
    monkeypatch.setattr(C, "MAX_PDF_MB", 0)
    r_big = _upload_sample(client, _build_sound_pdf_bytes())
    assert r_big.status_code == 413

    # Scanned / empty PDF -> 422 and nothing stored on disk
    monkeypatch.setattr(C, "MAX_PDF_MB", 20)
    r_blank = _upload_sample(client, _build_blank_pdf_bytes())
    assert r_blank.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_upload_ollama_failure_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(main.app)

    def fail_embed(texts):
        raise llm.LLMServiceError("Ollama connection refused")

    monkeypatch.setattr(llm, "embed", fail_embed)
    res = _upload_sample(client, _build_sound_pdf_bytes())
    assert res.status_code == 503
    assert "unavailable" in res.json()["detail"].lower()


def test_chat_happy_path_lazy_img_vecs_and_restart_persistence() -> None:
    client = TestClient(main.app)
    up = _upload_sample(client, _build_sound_pdf_bytes())
    assert up.status_code == 200
    topic_id = up.json()["topicId"]

    assert main.IMG_VECS is None

    # Out-of-scope refusal must not trigger lazy image embedding either.
    refusal = client.post(
        "/chat",
        json={"topicId": topic_id, "question": "What is photosynthesis in plants?"},
    )
    assert refusal.status_code == 200
    assert refusal.json()["image"] is None
    assert refusal.json()["sources"] == []
    assert main.IMG_VECS is None

    res = client.post(
        "/chat",
        json={
            "topicId": topic_id,
            "question": "  How is sound produced by vibrating objects like a tuning fork and school bell?  ",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data["answer"], str) and len(data["answer"]) > 0
    assert data["image"] is None or isinstance(data["image"], dict)
    assert isinstance(data["sources"], list) and len(data["sources"]) >= 1
    assert isinstance(data["debug"]["top_score"], float)
    assert main.IMG_VECS is not None
    assert main.IMG_VECS.shape[0] == 6

    # Simulate server restart by clearing in-memory cache and querying again.
    store.clear_cache()
    res_reloaded = client.post(
        "/chat",
        json={"topicId": topic_id, "question": "What are compressions and rarefactions?"},
    )
    assert res_reloaded.status_code == 200
    assert isinstance(res_reloaded.json()["answer"], str)


def test_chat_error_and_validation_statuses(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(main.app)
    topic_id = _upload_sample(client, _build_sound_pdf_bytes()).json()["topicId"]

    # Path traversal / invalid topicId -> 400
    r_bad_id = client.post("/chat", json={"topicId": "../../etc", "question": "What is sound?"})
    assert r_bad_id.status_code == 400

    # Unknown valid topicId -> 404
    r_unknown = client.post("/chat", json={"topicId": "abc123def456", "question": "What is sound?"})
    assert r_unknown.status_code == 404

    # Empty, whitespace-only, single-char, and 5000-char questions -> 422
    for bad_q in ("", "   ", "a", "x" * 5000):
        r_q = client.post("/chat", json={"topicId": topic_id, "question": bad_q})
        assert r_q.status_code == 422

    # Ollama failure during chat -> 503
    def fail_embed(texts):
        raise llm.LLMServiceError("Ollama timed out")

    monkeypatch.setattr(llm, "embed", fail_embed)
    r_503 = client.post("/chat", json={"topicId": topic_id, "question": "What is sound?"})
    assert r_503.status_code == 503


def test_images_endpoint_static_assets_and_isolation() -> None:
    client = TestClient(main.app)

    # Root serves static/index.html with upload/chat endpoints and XSS esc() helper
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "text/html" in r_root.headers.get("content-type", "")
    assert "/upload" in r_root.text
    assert "/chat" in r_root.text
    assert "function esc(" in r_root.text

    # Two distinct uploads produce distinct topicIds without cross-contamination
    t1 = _upload_sample(
        client,
        _build_sound_pdf_bytes(
            "11.3 Reflection of Sound\n"
            "Echo occurs due to reflection of sound waves from hard walls and distant solid surfaces in halls."
        ),
        "chap1.pdf",
    ).json()["topicId"]
    t2 = _upload_sample(
        client,
        _build_sound_pdf_bytes(
            "11.5 Applications of Ultrasound\n"
            "Ultrasound waves are used in medical echocardiography and underwater sonar depth detection by ships at sea."
        ),
        "chap2.pdf",
    ).json()["topicId"]
    assert t1 != t2

    q_ultra = "How are ultrasound waves used in medical echocardiography and underwater sonar depth detection?"
    r_echo = client.post("/chat", json={"topicId": t1, "question": q_ultra})
    r_ultra = client.post("/chat", json={"topicId": t2, "question": q_ultra})
    assert r_echo.status_code == 200
    assert r_ultra.status_code == 200
    assert "ultrasound" in r_ultra.json()["answer"].lower()
    assert "ultrasound" not in r_echo.json()["answer"].lower()

    # GET /images/{topic_id} happy path + error statuses
    r_imgs = client.get(f"/images/{t1}")
    assert r_imgs.status_code == 200
    items = r_imgs.json()
    assert len(items) == 6
    assert all(item["url"].startswith("/static/images/") for item in items)

    assert client.get("/images/bad-id").status_code == 400
    assert client.get("/images/abc123def456").status_code == 404

    # Static asset serving check
    r_static = client.get("/static/images/SchoolBellVibration.png")
    assert r_static.status_code == 200
