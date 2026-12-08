from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: tuple[str, ...] = ("gemini-3.6-flash", "gemini-3.8-flash")

    pdf_path: Path = BASE_DIR / "Machine_Learning_Essentials.pdf"
    data_dir: Path = BASE_DIR / "data"
    assets_dir: Path = BASE_DIR / "data" / "assets"
    chunks_path: Path = BASE_DIR / "data" / "extracted_chunks.json"
    figure_descriptions_path: Path = BASE_DIR / "data" / "figure_descriptions.json"
    faiss_index_path: Path = BASE_DIR / "data" / "faiss.index"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 6
    max_prose_chunk_chars: int = 1200
    chunk_overlap_chars: int = 150


settings = Settings()
