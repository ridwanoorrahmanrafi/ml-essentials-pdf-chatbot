"""Build or rebuild the extracted chunks, figure/table assets, and FAISS index."""

from app.config import settings
from app.vector_store import HybridVectorStore


def main() -> None:
    print(f"Building index from: {settings.pdf_path}")
    store = HybridVectorStore.build_and_save(
        pdf_path=settings.pdf_path,
        figure_descriptions_path=settings.figure_descriptions_path,
        chunks_path=settings.chunks_path,
        faiss_index_path=settings.faiss_index_path,
        assets_dir=settings.assets_dir,
        embedding_model_name=settings.embedding_model,
        max_prose_chars=settings.max_prose_chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )
    print(f"Indexed {len(store.chunks)} chunks into {settings.faiss_index_path}")


if __name__ == "__main__":
    main()
