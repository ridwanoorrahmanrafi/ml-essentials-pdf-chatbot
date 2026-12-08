from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.chunker import DocumentChunk, chunk_extracted_items, load_chunks, save_chunks
from app.pdf_extractor import extract_pdf_items


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
_LABEL_MENTION_RE = re.compile(r"\b(?:table|figure)\s+[a-z0-9]+\.\d+\.\d+\b", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievalHit:
    chunk: DocumentChunk
    score: float
    dense_score: float
    bm25_score: float


class HybridVectorStore:
    """FAISS dense vector store paired with BM25 lexical search and RRF fusion."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        index: faiss.Index,
        embedder: SentenceTransformer,
    ) -> None:
        self.chunks = chunks
        self.index = index
        self.embedder = embedder

        corpus_tokens = [_tokenize(c.to_search_text()) for c in chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

    @classmethod
    def build_and_save(
        cls,
        pdf_path: Path,
        figure_descriptions_path: Path,
        chunks_path: Path,
        faiss_index_path: Path,
        assets_dir: Path,
        embedding_model_name: str,
        max_prose_chars: int = 1200,
        overlap_chars: int = 150,
    ) -> "HybridVectorStore":
        items = extract_pdf_items(
            pdf_path=pdf_path,
            figure_descriptions_path=figure_descriptions_path,
            assets_dir=assets_dir,
            render_assets=True,
        )
        chunks = chunk_extracted_items(
            items,
            max_prose_chars=max_prose_chars,
            overlap_chars=overlap_chars,
        )
        save_chunks(chunks, chunks_path)

        embedder = SentenceTransformer(embedding_model_name)
        texts = [c.to_search_text() for c in chunks]
        embeddings = embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_np = np.asarray(embeddings, dtype=np.float32)

        dim = emb_np.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb_np)

        faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(faiss_index_path))

        return cls(chunks=chunks, index=index, embedder=embedder)

    @classmethod
    def load_or_build(
        cls,
        pdf_path: Path,
        figure_descriptions_path: Path,
        chunks_path: Path,
        faiss_index_path: Path,
        assets_dir: Path,
        embedding_model_name: str,
        max_prose_chars: int = 1200,
        overlap_chars: int = 150,
    ) -> "HybridVectorStore":
        if chunks_path.exists() and faiss_index_path.exists():
            chunks = load_chunks(chunks_path)
            index = faiss.read_index(str(faiss_index_path))
            embedder = SentenceTransformer(embedding_model_name)
            return cls(chunks=chunks, index=index, embedder=embedder)

        return cls.build_and_save(
            pdf_path=pdf_path,
            figure_descriptions_path=figure_descriptions_path,
            chunks_path=chunks_path,
            faiss_index_path=faiss_index_path,
            assets_dir=assets_dir,
            embedding_model_name=embedding_model_name,
            max_prose_chars=max_prose_chars,
            overlap_chars=overlap_chars,
        )

    def search(self, query: str, top_k: int = 6) -> list[RetrievalHit]:
        if not self.chunks:
            return []

        # BGE models perform best with the standard query instruction prefix
        query_for_embed = f"Represent this sentence for searching relevant passages: {query}"
        q_emb = self.embedder.encode(
            [query_for_embed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_np = np.asarray(q_emb, dtype=np.float32)

        n_candidates = min(len(self.chunks), max(top_k * 4, 24))
        dense_scores_arr, dense_ids_arr = self.index.search(q_np, n_candidates)
        dense_rank: dict[int, int] = {}
        dense_score_map: dict[int, float] = {}
        for rank, (idx, sc) in enumerate(zip(dense_ids_arr[0], dense_scores_arr[0]), start=1):
            if idx >= 0:
                dense_rank[int(idx)] = rank
                dense_score_map[int(idx)] = float(sc)

        q_tokens = _tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks))
        bm25_order = np.argsort(-bm25_scores)[:n_candidates]
        bm25_rank: dict[int, int] = {}
        for rank, idx in enumerate(bm25_order, start=1):
            if bm25_scores[idx] > 0:
                bm25_rank[int(idx)] = rank

        mentioned_labels = {m.lower() for m in _LABEL_MENTION_RE.findall(query)}

        # Combine rankings using Reciprocal Rank Fusion (RRF)
        rrf_k = 40.0
        candidate_ids = set(dense_rank.keys()) | set(bm25_rank.keys())
        fused: list[RetrievalHit] = []
        for idx in candidate_ids:
            r_dense = dense_rank.get(idx, n_candidates + 10)
            r_bm25 = bm25_rank.get(idx, n_candidates + 10)
            score = (1.2 / (rrf_k + r_dense)) + (1.0 / (rrf_k + r_bm25))

            chunk = self.chunks[idx]
            if mentioned_labels and chunk.label.lower() in mentioned_labels:
                score += 0.15

            fused.append(
                RetrievalHit(
                    chunk=chunk,
                    score=score,
                    dense_score=dense_score_map.get(idx, 0.0),
                    bm25_score=float(bm25_scores[idx]),
                )
            )

        fused.sort(key=lambda h: h.score, reverse=True)
        return fused[:top_k]
