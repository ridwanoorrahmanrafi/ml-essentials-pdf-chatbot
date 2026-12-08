"""Evaluate retrieval accuracy and/or live end-to-end RAG answers on tests/eval_questions.json.

Usage:
    python -m scripts.run_eval --mode retrieval
    python -m scripts.run_eval --mode live
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from app.config import settings
from app.rag_engine import RAGEngine
from app.vector_store import HybridVectorStore


def eval_retrieval(store: HybridVectorStore, questions: list[dict]) -> dict:
    passed = 0
    results = []
    for item in questions:
        hits = store.search(item["question"], top_k=settings.top_k)
        hit_pages = [h.chunk.page for h in hits]
        hit_labels = [h.chunk.label for h in hits if h.chunk.label]

        if not item["expect_sources"]:
            # Out-of-book: retrieval shouldn't match an exact false label; pass trivially at retrieval stage
            ok = True
        else:
            page_ok = any(p in hit_pages for p in item.get("expected_pages", []))
            lbls = item.get("expected_labels", [])
            lbl_ok = True if not lbls else any(lbl in hit_labels for lbl in lbls)
            ok = page_ok and lbl_ok

        if ok:
            passed += 1
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "ok": ok,
                "top_hit_pages": hit_pages,
                "top_hit_labels": hit_labels,
                "top_score": round(hits[0].dense_score, 4) if hits else 0.0,
            }
        )
    return {"mode": "retrieval", "passed": passed, "total": len(questions), "details": results}


def eval_live(store: HybridVectorStore, questions: list[dict]) -> dict:
    engine = RAGEngine(
        store=store,
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_model,
        top_k=settings.top_k,
    )
    results = []
    passed = 0
    for item in questions:
        res = engine.answer(item["question"])
        ans_lower = res.answer.lower()
        pages_cited = [s.page for s in res.sources]
        labels_cited = [s.label for s in res.sources if s.label]

        if not item["expect_sources"]:
            ok = len(res.sources) == 0 and (
                "don't know" in ans_lower
                or "do not know" in ans_lower
                or "not covered" in ans_lower
                or "not in" in ans_lower
            )
        else:
            page_ok = any(p in pages_cited for p in item.get("expected_pages", []))
            lbls = item.get("expected_labels", [])
            lbl_ok = True if not lbls else any(lbl in labels_cited for lbl in lbls)
            num_ok = True
            if "expected_numeric" in item:
                target_num = float(item["expected_numeric"])
                found_nums = [
                    float(m)
                    for m in re.findall(r"-?\d+(?:\.\d+)?", res.answer.replace(",", ""))
                ]
                num_ok = any(
                    abs(v - target_num) <= max(0.05, abs(target_num) * 0.015)
                    for v in found_nums
                )
            ok = len(res.sources) > 0 and page_ok and lbl_ok and num_ok

        if ok:
            passed += 1
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "ok": ok,
                "answer": res.answer,
                "sources": [s.model_dump() for s in res.sources],
                "math_calls": res.math_calls,
                "latency_ms": res.latency_ms,
            }
        )
        # Small pause to stay gentle on free-tier RPM
        time.sleep(0.5)

    return {"mode": "live", "passed": passed, "total": len(questions), "details": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["retrieval", "live"], default="retrieval")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    questions = json.loads(Path("tests/eval_questions.json").read_text(encoding="utf-8"))
    store = HybridVectorStore.load_or_build(
        pdf_path=settings.pdf_path,
        figure_descriptions_path=settings.figure_descriptions_path,
        chunks_path=settings.chunks_path,
        faiss_index_path=settings.faiss_index_path,
        assets_dir=settings.assets_dir,
        embedding_model_name=settings.embedding_model,
        max_prose_chars=settings.max_prose_chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )

    report = eval_retrieval(store, questions) if args.mode == "retrieval" else eval_live(store, questions)
    print(f"{report['mode'].upper()} EVALUATION: {report['passed']}/{report['total']} passed")
    for row in report["details"]:
        status = "PASS" if row["ok"] else "FAIL"
        print(f"  [{status}] {row['id']} ({row['category']})")

    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
