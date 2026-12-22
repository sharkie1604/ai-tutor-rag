"""Unit tests for app.chunker."""

from __future__ import annotations

from app.chunker import chunk_pages, words


def test_section_detection_and_metadata_propagation() -> None:
    pages = [
        {
            "page": 1,
            "text": (
                "Sound is a form of energy that produces a sensation of hearing in our ears "
                "when it travels through a medium.\n"
                "11.1 Production of Sound\n"
                "A vibrating object produces sound waves in the surrounding air medium. "
                "When a tuning fork is struck against a rubber pad, its prongs begin to vibrate "
                "and set nearby air particles into motion."
            ),
        },
        {
            "page": 2,
            "text": (
                "11.2.1 SOUND WAVES ARE LONGITUDINAL\n"
                "In longitudinal waves, individual particles of the medium move in a direction "
                "parallel to the direction of propagation of the disturbance."
            ),
        },
    ]

    chunks = chunk_pages(pages, target_words=45, overlap_words=10)

    assert len(chunks) >= 3
    assert chunks[0]["section"] == "Introduction"
    assert chunks[1]["section"] == "11.1 Production of Sound"
    assert chunks[-1]["section"] == "11.2.1 SOUND WAVES ARE LONGITUDINAL"
    # Ensure sections do not bleed across heading boundaries.
    assert "vibrating object" not in str(chunks[-1]["text"])


def test_pages_tracking_across_two_pages() -> None:
    pages = [
        {
            "page": 3,
            "text": (
                "11.2 Propagation of Sound\n"
                "Sound requires a material medium such as solid, liquid, or gas to travel from "
                "one place to another."
            ),
        },
        {
            "page": 4,
            "text": (
                "A vibrating source pushes and compresses the air right in front of it, "
                "creating a region of high pressure called compression that moves outward."
            ),
        },
    ]

    chunks = chunk_pages(pages, target_words=35, overlap_words=8)

    assert len(chunks) == 1
    assert chunks[0]["pages"] == [3, 4]
    assert chunks[0]["section"] == "11.2 Propagation of Sound"


def test_overlap_carryover_across_chunk_boundaries() -> None:
    sentences = [
        f"Sentence number {i} explains how vibrating particles transfer acoustic energy smoothly."
        for i in range(1, 9)
    ]
    pages = [{"page": 1, "text": " ".join(sentences)}]

    chunks = chunk_pages(pages, target_words=30, overlap_words=12)

    assert len(chunks) >= 2
    first_words = str(chunks[0]["text"]).split()
    second_text = str(chunks[1]["text"])
    # Tail sentence/words from chunk 0 must appear at the start of chunk 1.
    tail_phrase = " ".join(first_words[-10:])
    assert second_text.startswith(tail_phrase) or tail_phrase in second_text


def test_hard_split_oversized_sentence() -> None:
    long_sentence = " ".join(f"tok{i}" for i in range(65))
    pages = [{"page": 5, "text": long_sentence}]

    chunks = chunk_pages(pages, target_words=25, overlap_words=5)

    assert len(chunks) >= 3
    for c in chunks:
        # Each chunk stays bounded near target_words (25 + up to 5 overlap = <= 30).
        assert words(str(c["text"])) <= 30
        assert c["pages"] == [5]


def test_tiny_trailing_fragments_dropped() -> None:
    pages = [
        {
            "page": 1,
            "text": (
                "11.3 Reflection of Sound\n"
                "Sound gets reflected at the surface of a solid or liquid and follows the same "
                "laws of reflection as light does in every experiment.\n"
                "11.4 Range of Hearing\n"
                "Too short fragment."
            ),
        }
    ]

    chunks = chunk_pages(pages, target_words=40, overlap_words=10)

    assert len(chunks) == 1
    assert chunks[0]["section"] == "11.3 Reflection of Sound"
    assert "Too short fragment" not in str(chunks[0]["text"])


def test_deterministic_chunk_ids() -> None:
    sentences = " ".join(
        f"Acoustic wave concept {i} describes frequency, wavelength, and speed in air."
        for i in range(12)
    )
    pages = [{"page": 1, "text": sentences}]

    chunks_a = chunk_pages(pages, target_words=30, overlap_words=8)
    chunks_b = chunk_pages(pages, target_words=30, overlap_words=8)

    expected_ids = [f"c{i:03d}" for i in range(len(chunks_a))]
    assert [c["id"] for c in chunks_a] == expected_ids
    assert chunks_a == chunks_b
