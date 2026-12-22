"""Unit tests for app.llm and app.config."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from app import config as C
from app import llm


class _FakeResponse:
    def __init__(self, payload: object, status_code: int = 200, url: str = "http://localhost:11434"):
        self._payload = payload
        self.status_code = status_code
        self._request = httpx.Request("POST", url)
        self.text = str(payload)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self._request,
                response=httpx.Response(self.status_code, request=self._request, text=self.text),
            )

    def json(self) -> object:
        return self._payload


def test_fake_embed_shape_dtype_norm_and_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)

    texts = ["hello world", "sound vibration"]
    vecs1 = llm.embed(texts)
    vecs2 = llm.embed(texts)

    assert vecs1.shape == (2, 256)
    assert vecs1.dtype == np.float32
    norms = np.linalg.norm(vecs1, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert np.array_equal(vecs1, vecs2)


def test_fake_embed_punctuation_only_no_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)

    vecs = llm.embed(["!!!"])
    assert vecs.shape == (1, 256)
    assert vecs.dtype == np.float32
    assert not np.isnan(vecs).any()
    assert np.allclose(vecs, 0.0)


def test_embed_empty_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    with pytest.raises(ValueError, match="must not be empty"):
        llm.embed([])


def test_fake_chat_returns_stub_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    reply = llm.chat("sys", "question text")
    assert reply.startswith("[fake-llm]")
    assert "question text" in reply


def test_ollama_embed_http_and_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", False)
    monkeypatch.setattr(C, "OLLAMA_URL", "http://ollama.local:11434")
    monkeypatch.setattr(C, "EMBED_MODEL", "nomic-embed-text")

    captured: dict[str, object] = {}

    def fake_post(url: str, json: dict, timeout: float) -> _FakeResponse:
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse({"embeddings": [[3.0, 4.0], [0.0, 5.0]]})

    monkeypatch.setattr(httpx, "post", fake_post)

    result = llm.embed(["search_document: a", "search_document: b"])

    assert captured["url"] == "http://ollama.local:11434/api/embed"
    assert captured["json"] == {
        "model": "nomic-embed-text",
        "input": ["search_document: a", "search_document: b"],
    }
    assert result.dtype == np.float32
    assert result.shape == (2, 2)
    assert np.allclose(result[0], [0.6, 0.8], atol=1e-6)
    assert np.allclose(result[1], [0.0, 1.0], atol=1e-6)
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=1e-6)


def test_ollama_chat_http_payload_and_stripped_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", False)
    monkeypatch.setattr(C, "OLLAMA_URL", "http://ollama.local:11434")
    monkeypatch.setattr(C, "CHAT_MODEL", "llama3.1:8b")

    captured: dict[str, object] = {}

    def fake_post(url: str, json: dict, timeout: float) -> _FakeResponse:
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse({"message": {"content": "  Sound travels as a wave. \n"}})

    monkeypatch.setattr(httpx, "post", fake_post)

    reply = llm.chat("Be grounded.", "What is sound?")

    assert captured["url"] == "http://ollama.local:11434/api/chat"
    assert captured["json"] == {
        "model": "llama3.1:8b",
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": "Be grounded."},
            {"role": "user", "content": "What is sound?"},
        ],
    }
    assert reply == "Sound travels as a wave."


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: httpx.ConnectError("connection refused"),
        lambda: httpx.ReadTimeout("timed out"),
    ],
)
def test_ollama_transport_errors_raise_service_error(
    monkeypatch: pytest.MonkeyPatch, exc_factory
) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", False)

    def raise_err(url: str, json: dict, timeout: float):
        raise exc_factory()

    monkeypatch.setattr(httpx, "post", raise_err)

    with pytest.raises(llm.LLMServiceError):
        llm.embed(["search_query: test"])

    with pytest.raises(llm.LLMServiceError):
        llm.chat("sys", "usr")


@pytest.mark.parametrize("status_code", [404, 500])
def test_ollama_http_status_errors_raise_service_error(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", False)

    def return_error_status(url: str, json: dict, timeout: float) -> _FakeResponse:
        return _FakeResponse({"error": "model not found"}, status_code=status_code, url=url)

    monkeypatch.setattr(httpx, "post", return_error_status)

    with pytest.raises(llm.LLMServiceError):
        llm.embed(["search_query: test"])

    with pytest.raises(llm.LLMServiceError):
        llm.chat("sys", "usr")


def test_ollama_malformed_payloads_raise_service_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", False)

    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: _FakeResponse({"wrong": []}))
    with pytest.raises(llm.LLMServiceError):
        llm.embed(["search_query: test"])

    with pytest.raises(llm.LLMServiceError):
        llm.chat("sys", "usr")
