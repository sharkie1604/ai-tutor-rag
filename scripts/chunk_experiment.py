"""Empirical chunk-size experiment comparing target/overlap windows on retrieval probes."""

import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app import chunker, extract, llm, rag

CHUNK_CONFIGS: List[Tuple[int, int]] = [
    (80, 20),
    (140, 30),
    (250, 50),
]

PROBES: List[Dict[str, Any]] = [
    {
        "name": "speed_in_air",
        "q": "What is the speed of sound in air at 0 degrees Celsius and 22 degrees Celsius?",
        "expect_all": ["331", "344"],
    },
    {
        "name": "audible_range",
        "q": "What is the audible range of sound frequencies for human beings?",
        "expect_all": ["20", "20000"],
    },
    {
        "name": "echo_time_distance",
        "q": "What minimum time interval and distance are needed to hear a distinct echo?",
        "expect_all": ["0.1", "17.2"],
    },
    {
        "name": "compression_rarefaction",
        "q": "What are compression and rarefaction in terms of pressure?",
        "expect_all": ["high pressure", "low pressure"],
    },
    {
        "name": "frequency_unit",
        "q": "What is the SI unit of frequency and who was it named after?",
        "expect_all": ["hertz"],
    },
    {
        "name": "vocal_cords",
        "q": "How is sound produced by humans when speaking?",
        "expect_all": ["vocal"],
    },
    {
        "name": "ultrasound_flaws",
        "q": "How can ultrasound be used to detect cracks and flaws in structures?",
        "expect_all": ["metal"],
    },
    {
        "name": "megaphone_horn",
        "q": "How do megaphones, horns, and trumpets direct sound toward listeners?",
        "expect_all": ["conical"],
    },
    {
        "name": "loudness_amplitude",
        "q": "Which property of a sound wave determines its loudness or softness?",
        "expect_all": ["amplitude"],
    },
    {
        "name": "tone_vs_note",
        "q": "What is the difference between a tone and a note in sound?",
        "expect_all": ["tone", "note"],
    },
    {
        "name": "reverberation",
        "q": "What causes reverberation in a big hall or auditorium?",
        "expect_all": ["repeated"],
    },
    {
        "name": "hearing_aid",
        "q": "How does a hearing aid amplify sound for people with hearing loss?",
        "expect_all": ["hearing aid", "microphone"],
    },
]


def _matches_probe(text: str, probe: Dict[str, Any]) -> bool:
    tl = text.lower()
    if "expect_all" in probe:
        return all(str(term).lower() in tl for term in probe["expect_all"])
    if "expect_any" in probe:
        return any(str(term).lower() in tl for term in probe["expect_any"])
    return False


def run_experiment_for_size(
    pages: List[Dict[str, object]],
    target_words: int,
    overlap_words: int,
    probes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Chunk `pages`, embed in batches of 16, and measure top-1 / top-4 probe hit rates."""
    probe_list = PROBES if probes is None else probes

    t0 = time.perf_counter()
    chunks = chunker.chunk_pages(
        pages,
        target_words=target_words,
        overlap_words=overlap_words,
    )
    if not chunks:
        raise ValueError("Chunker produced zero chunks")

    vec_batches: List[np.ndarray] = []
    for i in range(0, len(chunks), 16):
        batch = [f"search_document: {c['text']}" for c in chunks[i : i + 16]]
        vec_batches.append(llm.embed(batch))
    vecs = np.vstack(vec_batches)
    elapsed = time.perf_counter() - t0

    wc = [chunker.words(str(c["text"])) for c in chunks]
    top1_hits = 0
    top4_hits = 0
    top1_sims: List[float] = []
    ctx_words: List[int] = []
    missed_top1: List[str] = []
    missed_top4: List[str] = []

    for probe in probe_list:
        hits = rag.retrieve(str(probe["q"]), chunks, vecs, k=4)
        top1_text = str(chunks[hits[0][0]]["text"]) if hits else ""
        top4_text = "\n".join(str(chunks[idx]["text"]) for idx, _ in hits)

        if hits:
            top1_sims.append(hits[0][1])
        ctx_words.append(sum(chunker.words(str(chunks[idx]["text"])) for idx, _ in hits))

        if _matches_probe(top1_text, probe):
            top1_hits += 1
        else:
            missed_top1.append(str(probe["name"]))

        if _matches_probe(top4_text, probe):
            top4_hits += 1
        else:
            missed_top4.append(str(probe["name"]))

    return {
        "target_words": target_words,
        "overlap_words": overlap_words,
        "num_chunks": len(chunks),
        "avg_words": round(sum(wc) / len(wc), 1),
        "min_words": min(wc),
        "max_words": max(wc),
        "top1_hits": top1_hits,
        "top4_hits": top4_hits,
        "total_probes": len(probe_list),
        "avg_top1_sim": round(sum(top1_sims) / len(top1_sims), 3) if top1_sims else 0.0,
        "avg_context_words": round(sum(ctx_words) / len(ctx_words), 1) if ctx_words else 0.0,
        "index_seconds": round(elapsed, 2),
        "missed_top1": missed_top1,
        "missed_top4": missed_top4,
    }


def main(pdf_path: str = "samples/Sound.pdf") -> None:
    """Run the 80/20, 140/30, and 250/50 chunking comparison on `pdf_path`."""
    pages = extract.extract_pages(pdf_path)
    results = [
        run_experiment_for_size(pages, target_w, overlap_w)
        for target_w, overlap_w in CHUNK_CONFIGS
    ]

    print(f"\nChunk-Size Experiment on {pdf_path} ({len(pages)} pages, {len(PROBES)} probes)\n")
    print(
        "| Target / Overlap | Chunks | Avg Words (Min-Max) | Top-1 Hit | Top-4 Hit | "
        "Avg Top-1 Sim | Avg Top-4 Ctx Words | Index Time (s) |"
    )
    print(
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |"
    )
    for r in results:
        n = r["total_probes"]
        print(
            f"| {r['target_words']} / {r['overlap_words']} | {r['num_chunks']} | "
            f"{r['avg_words']} ({r['min_words']}-{r['max_words']}) | "
            f"{r['top1_hits']}/{n} | {r['top4_hits']}/{n} | "
            f"{r['avg_top1_sim']:.3f} | {r['avg_context_words']} | {r['index_seconds']:.2f} |"
        )

    print("\nMissed Probes Detail:")
    for r in results:
        print(
            f"- {r['target_words']}/{r['overlap_words']}: "
            f"missed_top1={r['missed_top1'] or 'none'}, "
            f"missed_top4={r['missed_top4'] or 'none'}"
        )


if __name__ == "__main__":
    arg_pdf = sys.argv[1] if len(sys.argv) > 1 else "samples/Sound.pdf"
    main(arg_pdf)
