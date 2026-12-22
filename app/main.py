"""FastAPI backend endpoints, validation guards, and lazy image-index initialization."""

import os
import tempfile
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from . import chunker, config as C, extract, images, llm, rag, store

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")

IMAGES: List[Dict[str, Any]] = images.load_images()
IMG_VECS: Optional[np.ndarray] = None

_EMBED_BATCH_SIZE = 16


class ChatIn(BaseModel):
    """Request payload for grounded chapter Q&A."""

    topicId: str
    question: str

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Strip outer whitespace and enforce a 2-500 character question length."""
        stripped = value.strip()
        if len(stripped) < 2 or len(stripped) > 500:
            raise ValueError("question must be between 2 and 500 characters")
        return stripped


def _load_topic_or_4xx(topic_id: str, missing_detail: str) -> Tuple[List[dict], np.ndarray]:
    """Load topic data or translate traversal/missing errors into HTTP 400/404."""
    try:
        loaded = store.load(topic_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid topicId") from exc
    if loaded is None:
        raise HTTPException(status_code=404, detail=missing_detail)
    return loaded


@app.get("/")
def index() -> FileResponse:
    """Serve the frontend HTML shell once built."""
    index_path = "static/index.html"
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend not built yet")
    return FileResponse(index_path)


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Validate, extract, chunk, embed, and persist an uploaded chapter PDF."""
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted")

    data = await file.read()
    max_bytes = C.MAX_PDF_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"PDF larger than {C.MAX_PDF_MB} MB")

    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="File is not a real PDF")

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        pages = extract.extract_pages(tmp_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(status_code=422, detail="No usable text found")

    vecs: List[np.ndarray] = []
    try:
        for i in range(0, len(chunks), _EMBED_BATCH_SIZE):
            batch = [f"search_document: {c['text']}" for c in chunks[i : i + _EMBED_BATCH_SIZE]]
            vecs.append(llm.embed(batch))
    except llm.LLMServiceError as exc:
        raise HTTPException(status_code=503, detail=f"AI model service unavailable: {exc}") from exc

    topic_id = uuid.uuid4().hex[:12]
    source_hash = store.compute_file_hash(data)
    store.save(topic_id, chunks, np.vstack(vecs), source_hash=source_hash)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


@app.post("/chat")
def chat_endpoint(body: ChatIn) -> Dict[str, Any]:
    """Answer a student question strictly from the uploaded topic and attach at most one diagram."""
    global IMG_VECS
    chunks, vecs = _load_topic_or_4xx(body.topicId, "Unknown topicId - upload a PDF first")

    try:
        res = rag.answer(body.question, chunks, vecs)
        grounded = bool(res["grounded"])
        if grounded and IMG_VECS is None:
            IMG_VECS = images.build_image_index(IMAGES)

        img_vecs = IMG_VECS if IMG_VECS is not None else np.empty((0, 0), dtype=np.float32)
        img = images.pick_image(
            body.question,
            str(res["answer"]),
            IMAGES,
            img_vecs,
            grounded=grounded,
        )
    except llm.LLMServiceError as exc:
        raise HTTPException(status_code=503, detail=f"AI model service unavailable: {exc}") from exc

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(float(res["top_score"]), 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str) -> List[Dict[str, Any]]:
    """Return curated diagram metadata with static URLs for a valid existing topic."""
    _load_topic_or_4xx(topic_id, "Unknown topicId")
    return [{**item, "url": f"/static/images/{item['filename']}"} for item in IMAGES]
