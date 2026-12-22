"""Unit tests for app.extract (two-column PDF extraction & cleaning)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from app.extract import _dedupe_lines, extract_pages


def _make_pdf(path: Path, build_fn) -> Path:
    doc = pymupdf.open()
    build_fn(doc)
    doc.save(path)
    doc.close()
    return path


def test_two_column_reading_order(tmp_path: Path) -> None:
    def build(doc: pymupdf.Document) -> None:
        page = doc.new_page(width=600, height=800)
        # Insert interleaved right and left blocks out of reading order.
        page.insert_textbox(
            pymupdf.Rect(320, 100, 560, 220),
            "RIGHT_TOP: Compression occurs when particles move closer together in the medium.",
        )
        page.insert_textbox(
            pymupdf.Rect(40, 250, 270, 380),
            "LEFT_BOTTOM: Sound cannot travel through a vacuum because it needs a material medium.",
        )
        page.insert_textbox(
            pymupdf.Rect(40, 100, 270, 220),
            "LEFT_TOP: Sound is produced by vibrating objects such as a tuning fork or stretched string.",
        )
        page.insert_textbox(
            pymupdf.Rect(320, 250, 560, 380),
            "RIGHT_BOTTOM: Rarefaction is the region of low pressure created when the prong moves back.",
        )

    pdf_path = _make_pdf(tmp_path / "two_col.pdf", build)
    pages = extract_pages(str(pdf_path))

    assert len(pages) == 1
    assert pages[0]["page"] == 1
    text = str(pages[0]["text"])

    pos_left_top = text.index("LEFT_TOP")
    pos_left_bottom = text.index("LEFT_BOTTOM")
    pos_right_top = text.index("RIGHT_TOP")
    pos_right_bottom = text.index("RIGHT_BOTTOM")

    assert pos_left_top < pos_left_bottom < pos_right_top < pos_right_bottom


def test_overprinted_bold_deduplication(tmp_path: Path) -> None:
    def build(doc: pymupdf.Document) -> None:
        page = doc.new_page(width=600, height=800)
        # Simulate 5x overprinted bold caption at slightly jittered coordinates or single block.
        for offset in range(5):
            page.insert_text((50 + offset * 0.1, 80), "Fig. 11.7: Wave shape")
        page.insert_textbox(
            pymupdf.Rect(50, 120, 280, 320),
            "First paragraph explaining amplitude, frequency, and time period of a sound wave in detail.",
        )
        page.insert_textbox(
            pymupdf.Rect(50, 340, 280, 440),
            "Fig. 11.7: Wave shape",
        )
        page.insert_textbox(
            pymupdf.Rect(50, 460, 280, 620),
            "Second paragraph confirming that non-consecutive identical lines later on the page remain intact.",
        )

    pdf_path = _make_pdf(tmp_path / "overprint.pdf", build)
    pages = extract_pages(str(pdf_path))
    text = str(pages[0]["text"])

    # Appears once at top (5x collapsed) and once later (non-consecutive preserved) = 2 total.
    assert text.count("Fig. 11.7: Wave shape") == 2


def test_noise_filtering_preserves_body_text(tmp_path: Path) -> None:
    def build(doc: pymupdf.Document) -> None:
        page = doc.new_page(width=600, height=800)
        noisy_text = "\n".join(
            [
                "Reprint 2025-26",
                "SCIENCE",
                "SOUND",
                "OUND",
                "SOUNDOUNDOUNDOUNDOUND",
                "131",
                "0964CH11",
                "© NCERT",
                "not to be republished",
                r"\\Textbooks\Rationalised Books\0964-Science\1 Source Files\Chapter-11\CHAP 11.pmd",
                "Sound is a mechanical wave that propagates through air, liquids, and solids via compressions.",
                "Science explains how sound waves carry energy from a vibrating source to the human ear.",
                "SOUNDOUNDOUNDOUND Vibrations produce audible sound in the frequency range 20 Hz to 20 kHz.",
            ]
        )
        page.insert_textbox(pymupdf.Rect(40, 50, 560, 700), noisy_text)

    pdf_path = _make_pdf(tmp_path / "noise.pdf", build)
    pages = extract_pages(str(pdf_path))
    text = str(pages[0]["text"])

    for forbidden in (
        "Reprint 2025-26",
        "131",
        "0964CH11",
        "© NCERT",
        "not to be republished",
        "CHAP 11.pmd",
        "SOUNDOUND",
    ):
        assert forbidden not in text

    lines = text.splitlines()
    assert "SCIENCE" not in lines
    assert "SOUND" not in lines
    assert "OUND" not in lines
    assert "Sound is a mechanical wave that propagates through air, liquids, and solids via compressions." in lines
    assert "Science explains how sound waves carry energy from a vibrating source to the human ear." in lines
    assert "Vibrations produce audible sound in the frequency range 20 Hz to 20 kHz." in lines


def test_dedupe_lines_inline_and_consecutive() -> None:
    raw = "A\nA\nA\nB\nA\nReprint 2024-25\n"
    assert _dedupe_lines(raw) == "A\nB\nA"


def test_scanned_or_short_pdf_rejected(tmp_path: Path) -> None:
    empty_pdf = _make_pdf(tmp_path / "empty.pdf", lambda doc: doc.new_page())
    with pytest.raises(ValueError, match="scanned|extractable"):
        extract_pages(str(empty_pdf))

    short_pdf = _make_pdf(
        tmp_path / "short.pdf",
        lambda doc: doc.new_page().insert_text((50, 50), "Too short to be a chapter."),
    )
    with pytest.raises(ValueError, match="scanned|extractable"):
        extract_pages(str(short_pdf))


def test_corrupt_and_missing_pdf_rejected(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("This is plain text, not a PDF header.", encoding="utf-8")

    with pytest.raises(ValueError, match="Not a valid PDF"):
        extract_pages(str(fake_pdf))

    with pytest.raises(ValueError, match="Not a valid PDF"):
        extract_pages(str(tmp_path / "does_not_exist.pdf"))
