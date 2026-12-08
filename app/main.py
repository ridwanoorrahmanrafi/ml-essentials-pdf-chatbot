from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.models import AskRequest, AskResponse, RichAskResponse
from app.pdf_extractor import PDFExtractionError
from app.rag_engine import LLMConfigurationError, LLMServiceError, RAGEngine
from app.vector_store import HybridVectorStore


logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _initialize_engine() -> RAGEngine:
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
    return RAGEngine(
        store=store,
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_model,
        top_k=settings.top_k,
        fallback_models=settings.gemini_fallback_models,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.startup_error = None
    app.state.engine = None
    try:
        app.state.engine = _initialize_engine()
    except PDFExtractionError as exc:
        logger.error("PDF initialization failed: %s", exc)
        app.state.startup_error = str(exc)
    except Exception as exc:
        logger.error("Unexpected startup error: %s", exc)
        app.state.startup_error = f"Initialization error: {exc}"
    yield


app = FastAPI(
    title="Machine Learning Essentials PDF Chatbot",
    description="Grounded RAG API with hybrid FAISS + BM25 search, figure descriptions, and Python math evaluation.",
    version="1.0.0",
    lifespan=lifespan,
)

if settings.assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=str(settings.assets_dir)), name="assets")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred while processing the request."},
    )


def _get_engine(request: Request) -> RAGEngine:
    if getattr(request.app.state, "startup_error", None):
        raise HTTPException(status_code=503, detail=request.app.state.startup_error)
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Chatbot engine is not initialized.")
    return engine


@app.get("/health")
def health(request: Request) -> dict:
    engine = getattr(request.app.state, "engine", None)
    startup_error = getattr(request.app.state, "startup_error", None)
    return {
        "status": "ok" if engine is not None and not startup_error else "degraded",
        "pdf_loaded": engine is not None,
        "chunks_indexed": len(engine.store.chunks) if engine is not None else 0,
        "llm_configured": bool(settings.gemini_api_key.strip()),
        "model": settings.gemini_model,
        "error": startup_error,
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    engine = _get_engine(request)
    try:
        result = engine.answer(payload.question)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(answer=result.answer, sources=result.sources)


@app.post("/api/ask", response_model=RichAskResponse)
def ask_rich(payload: AskRequest, request: Request) -> RichAskResponse:
    """Extended endpoint used by the bonus Web UI to display latency, math calls, and figure/table images."""
    engine = _get_engine(request)
    try:
        result = engine.answer(payload.question)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return RichAskResponse(
        answer=result.answer,
        sources=result.rich_sources,
        latency_ms=result.latency_ms,
        math_calls=result.math_calls,
    )


@app.get("/")
def web_ui() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(index_file)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
