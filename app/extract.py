"""Two-column PDF text extraction and noise cleaning using PyMuPDF."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

# Standalone running headers/footers and NCERT/PageMaker export artifacts.
NOISE = re.compile(
    r"^(?:"
    r"Reprint\s+\d{4}-\d{2}"
    r"|SCIENCE"
    r"|(?:S?OUND)+"
    r"|\d{1,3}"
    r"|0964CH\d{2}"
    r"|©\s*NCERT.*"
    r"|not\s+to\s+be\s+republished.*"
    r"|.*\.pmd"
    r"|.*(?:\\|/)Textbooks(?:\\|/).*"
    r"|.*Source\s+Files(?:\\|/)Chapter.*"
    r")$",
    re.IGNORECASE,
)

# Inline overprinted chapter header artifact such as SOUNDOUNDOUNDOUNDOUND.
_INLINE_SOUND_ARTIFACT = re.compile(r"\b(?:S?OUND){2,}\b", re.IGNORECASE)


def _dedupe_lines(text: str) -> str:
    """Clean extracted page text by stripping noise and collapsing overprinted lines."""
    out: list[str] = []
    for raw in text.splitlines():
        ln = _INLINE_SOUND_ARTIFACT.sub("", raw).strip()
        if not ln or NOISE.match(ln):
            continue
        # Collapse consecutive duplicate lines caused by 5x overprinted bold text.
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_pages(pdf_path: str | Path) -> list[dict[str, object]]:
    """Extract cleaned text per page in two-column reading order.

    Args:
        pdf_path: Path to the uploaded PDF file.

    Returns:
        List of `{"page": int, "text": str}` dicts for non-empty pages (1-indexed).

    Raises:
        ValueError: If the file cannot be opened as a PDF, has 0 pages, or yields
            fewer than 200 extracted characters (e.g., scanned/image-only PDF).
    """
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise ValueError(f"Not a valid PDF: {exc}") from exc

    try:
        if not doc.is_pdf:
            raise ValueError("Not a valid PDF: file is not a PDF document")
        if doc.page_count == 0:
            raise ValueError("PDF has no pages")

        pages: list[dict[str, object]] = []
        for i, page in enumerate(doc, start=1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]

            def _col_key(b: tuple) -> tuple[int, int, float]:
                col = 0 if b[0] < mid - 20 else 1
                return (col, round(b[1]), b[0])

            blocks.sort(key=_col_key)
            cleaned = _dedupe_lines("\n".join(b[4] for b in blocks))
            if cleaned:
                pages.append({"page": i, "text": cleaned})

        total_chars = sum(len(str(p["text"])) for p in pages)
        if total_chars < 200:
            raise ValueError(
                "No extractable text (scanned PDF?). OCR is not supported."
            )
        return pages
    finally:
        doc.close()
