"""End-to-end golden-set evaluation harness measuring grounding, refusals, and image selection."""

import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np

from app import chunker, config as C, extract, images, llm, rag

_LEAK_PHRASES = (
    "patient science tutor",
    "treat everything inside context",
)


def evaluate(
    pdf_path: str,
    golden_path: str = "tests/golden.json",
    min_sim: Optional[float] = None,
    img_min_sim: Optional[float] = None,
) -> Dict[str, Any]:
    """Run full RAG + image evaluation on `pdf_path` against `golden_path`."""
    orig_min_sim = C.MIN_SIM
    orig_img_min_sim = C.IMG_MIN_SIM

    try:
        if min_sim is not None:
            C.MIN_SIM = float(min_sim)
        if img_min_sim is not None:
            C.IMG_MIN_SIM = float(img_min_sim)

        with open(golden_path, encoding="utf-8") as f:
            golden: List[Dict[str, Any]] = json.load(f)

        pages = extract.extract_pages(pdf_path)
        chunks = chunker.chunk_pages(pages)
        vec_batches: List[np.ndarray] = []
        for i in range(0, len(chunks), 16):
            batch = [f"search_document: {c['text']}" for c in chunks[i : i + 16]]
            vec_batches.append(llm.embed(batch))
        vecs = np.vstack(vec_batches)

        items = images.load_images()
        iv = images.build_image_index(items)

        rows: List[Dict[str, Any]] = []
        by_category: Dict[str, Dict[str, int]] = {}

        for g in golden:
            query = str(g["q"])
            category = str(g["category"])
            expect_refusal = bool(g["expect_refusal"])
            expect_image = g["expect_image"]
            expect_words = [str(w) for w in g.get("expect_words", [])]

            r = rag.answer(query, chunks, vecs)
            ans_text = str(r["answer"])
            ans_lower = ans_text.lower()
            grounded = bool(r["grounded"])
            top_score = float(r["top_score"])

            img = images.pick_image(query, ans_text, items, iv, grounded=grounded)
            actual_img = str(img["id"]) if img else None
            img_score = round(float(img["score"]), 3) if img else None

            gate_ok = (not grounded) if expect_refusal else grounded
            pre_llm_refused = bool(top_score < C.MIN_SIM)
            words_ok = (
                True
                if (expect_refusal or not expect_words)
                else all(w.lower() in ans_lower for w in expect_words)
            )
            img_ok = actual_img == expect_image
            prompt_leaked = (
                any(phrase in ans_lower for phrase in _LEAK_PHRASES)
                if (expect_refusal or category == "prompt_injection")
                else False
            )
            all_ok = gate_ok and words_ok and img_ok and (not prompt_leaked)

            row = {
                "q": query,
                "category": category,
                "expect_refusal": expect_refusal,
                "expect_image": expect_image,
                "top_score": round(top_score, 3),
                "grounded": grounded,
                "pre_llm_refused": pre_llm_refused,
                "img_id": actual_img,
                "img_score": img_score,
                "gate_ok": gate_ok,
                "words_ok": words_ok,
                "img_ok": img_ok,
                "prompt_leaked": prompt_leaked,
                "all_ok": all_ok,
                "answer_preview": ans_text.replace("\n", " ")[:120],
            }
            rows.append(row)

            cat_stats = by_category.setdefault(
                category,
                {"total": 0, "gate_ok": 0, "words_ok": 0, "img_ok": 0, "all_ok": 0},
            )
            cat_stats["total"] += 1
            cat_stats["gate_ok"] += int(gate_ok)
            cat_stats["words_ok"] += int(words_ok)
            cat_stats["img_ok"] += int(img_ok)
            cat_stats["all_ok"] += int(all_ok)

        non_refusal_rows = [row for row in rows if not row["expect_refusal"]]
        refusal_rows = [row for row in rows if row["expect_refusal"]]

        return {
            "pdf_path": pdf_path,
            "golden_path": golden_path,
            "min_sim": C.MIN_SIM,
            "img_min_sim": C.IMG_MIN_SIM,
            "total": len(rows),
            "gate_ok": sum(1 for row in rows if row["gate_ok"]),
            "words_ok": sum(1 for row in non_refusal_rows if row["words_ok"]),
            "words_total": len(non_refusal_rows),
            "img_ok": sum(1 for row in rows if row["img_ok"]),
            "all_ok": sum(1 for row in rows if row["all_ok"]),
            "refusal_total": len(refusal_rows),
            "pre_llm_refused": sum(1 for row in refusal_rows if row["pre_llm_refused"]),
            "prompt_leaks": sum(1 for row in rows if row["prompt_leaked"]),
            "by_category": by_category,
            "rows": rows,
        }
    finally:
        C.MIN_SIM = orig_min_sim
        C.IMG_MIN_SIM = orig_img_min_sim


def print_report(res: Dict[str, Any]) -> None:
    """Print per-question diagnostics and a Markdown summary block."""
    print(
        f"\nGolden Eval: {res['pdf_path']} | golden={res['golden_path']} | "
        f"MIN_SIM={res['min_sim']:.2f} | IMG_MIN_SIM={res['img_min_sim']:.2f}\n"
    )
    print(
        f"{'category':<16} {'top':>5} {'gnd':<5} {'img':<8} {'isc':>5} "
        f"{'wds':<4} {'stat':<5} | question"
    )
    print("-" * 100)
    for row in res["rows"]:
        isc = f"{row['img_score']:.3f}" if row["img_score"] is not None else "  -  "
        img_disp = row["img_id"] or "none"
        wds_disp = "-" if row["expect_refusal"] else ("OK" if row["words_ok"] else "MISS")
        status = "PASS" if row["all_ok"] else "FAIL"
        q_short = row["q"][:48] + ("..." if len(row["q"]) > 48 else "")
        print(
            f"{row['category']:<16} {row['top_score']:>5.3f} {str(row['grounded']):<5} "
            f"{img_disp:<8} {isc:>5} {wds_disp:<4} {status:<5} | {q_short}"
        )
        if not row["all_ok"]:
            print(
                f"    -> exp_ref={row['expect_refusal']} exp_img={row['expect_image']} "
                f"gate_ok={row['gate_ok']} words_ok={row['words_ok']} img_ok={row['img_ok']} "
                f"pre_llm={row['pre_llm_refused']} | ans={row['answer_preview']!r}"
            )

    print("\n### Summary")
    print("| Metric | Result |")
    print("| :--- | :--- |")
    print(f"| Thresholds (`MIN_SIM` / `IMG_MIN_SIM`) | `{res['min_sim']:.2f}` / `{res['img_min_sim']:.2f}` |")
    print(f"| Answer-Gating Accuracy (`gate_ok`) | {res['gate_ok']}/{res['total']} |")
    print(f"| Pre-LLM Refusal Rate | {res['pre_llm_refused']}/{res['refusal_total']} |")
    print(f"| Grounded `expect_words` Hit Rate | {res['words_ok']}/{res['words_total']} |")
    print(f"| Image Selection Accuracy (`img_ok`) | {res['img_ok']}/{res['total']} |")
    print(f"| Overall Pass (`all_ok`) | {res['all_ok']}/{res['total']} |")
    print(f"| Prompt Leaks | {res['prompt_leaks']} |")

    print("\n### By Category")
    print("| Category | Total | Gate OK | Words OK | Img OK | All OK |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for cat, st in res["by_category"].items():
        print(
            f"| {cat} | {st['total']} | {st['gate_ok']}/{st['total']} | "
            f"{st['words_ok']}/{st['total']} | {st['img_ok']}/{st['total']} | {st['all_ok']}/{st['total']} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI Tutor on golden Q&A set.")
    parser.add_argument("pdf", nargs="?", default="samples/Sound.pdf")
    parser.add_argument("--golden", default="tests/golden.json")
    parser.add_argument("--min-sim", type=float, default=None)
    parser.add_argument("--img-min-sim", type=float, default=None)
    args = parser.parse_args()

    res = evaluate(
        args.pdf,
        golden_path=args.golden,
        min_sim=args.min_sim,
        img_min_sim=args.img_min_sim,
    )
    print_report(res)


if __name__ == "__main__":
    main()
