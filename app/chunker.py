"""Sentence-aware overlapping word-window chunker for cleaned PDF pages."""

from __future__ import annotations

import re

from app import config as C

SENT = re.compile(r"(?<=[.!?])\s+")
HEAD = re.compile(r"^\d+\.\d+(?:\.\d+)*\s+[A-Z].+$")
_MIN_CHUNK_WORDS = 15


def words(s: str) -> int:
    """Return the whitespace-delimited word count of string `s`."""
    return len(s.split())


def _iter_page_items(text: str) -> list[tuple[str, str]]:
    """Split page text into ('H', heading) and ('P', paragraph) markers."""
    items: list[tuple[str, str]] = []
    para_lines: list[str] = []

    def _emit_para() -> None:
        if para_lines:
            items.append(("P", " ".join(para_lines)))
            para_lines.clear()

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            _emit_para()
            continue
        if HEAD.match(ln):
            _emit_para()
            items.append(("H", ln))
        else:
            para_lines.append(ln)
    _emit_para()
    return items


def _split_parts(paragraph: str, target_words: int) -> list[str]:
    """Split a paragraph into sentences, hard-splitting any run exceeding `target_words`."""
    parts: list[str] = []
    for sent in SENT.split(paragraph.strip()):
        sent = sent.strip()
        if not sent:
            continue
        toks = sent.split()
        if len(toks) <= target_words:
            parts.append(sent)
        else:
            for start in range(0, len(toks), target_words):
                parts.append(" ".join(toks[start : start + target_words]))
    return parts


def chunk_pages(
    pages: list[dict[str, object]],
    target_words: int = C.CHUNK_TARGET_WORDS,
    overlap_words: int = C.CHUNK_OVERLAP_WORDS,
) -> list[dict[str, object]]:
    """Chunk extracted pages into sentence-aware overlapping word windows.

    Args:
        pages: List of `{"page": int, "text": str}` dicts from `extract_pages()`.
        target_words: Target word count threshold to flush a chunk.
        overlap_words: Approximate word count carried from the end of a flushed
            chunk into the next chunk within the same section.

    Returns:
        List of chunk dicts: `{"id": str, "text": str, "pages": list[int], "section": str}`.
    """
    chunks: list[dict[str, object]] = []
    section = "Introduction"
    buf: list[str] = []
    buf_pages: set[int] = set()

    def flush(keep_overlap: bool = True) -> None:
        nonlocal buf, buf_pages
        text = " ".join(buf).strip()
        if buf_pages and words(text) >= _MIN_CHUNK_WORDS:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted(buf_pages),
                    "section": section,
                }
            )

        if not keep_overlap or overlap_words <= 0:
            buf = []
            buf_pages = set()
            return

        tail: list[str] = []
        tail_words = 0
        for item in reversed(buf):
            item_words = words(item)
            if not tail and item_words > overlap_words:
                # Trim oversized single items (e.g., hard-split slices) to overlap_words.
                tail.append(" ".join(item.split()[-overlap_words:]))
                break
            tail.append(item)
            tail_words += item_words
            if tail_words >= overlap_words:
                break
        tail.reverse()
        buf = tail
        buf_pages = set()

    for page in pages:
        page_num = int(page["page"])
        for kind, content in _iter_page_items(str(page["text"])):
            if kind == "H":
                if content != section:
                    flush(keep_overlap=False)
                    section = content
                continue

            for part in _split_parts(content, target_words):
                buf.append(part)
                buf_pages.add(page_num)
                if words(" ".join(buf)) >= target_words:
                    flush(keep_overlap=True)

    flush(keep_overlap=False)
    return chunks
