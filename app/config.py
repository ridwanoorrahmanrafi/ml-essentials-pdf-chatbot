from pathlib import Path
from pydantic import model_validator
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

    pdf_path: Path = BASE_DIR / "source" / "Machine_Learning_Essentials.pdf"
    data_dir: Path = BASE_DIR / "data"
    assets_dir: Path = BASE_DIR / "data" / "assets"
    chunks_path: Path = BASE_DIR / "data" / "extracted_chunks.json"
    figure_descriptions_path: Path = BASE_DIR / "data" / "figure_descriptions.json"
    faiss_index_path: Path = BASE_DIR / "data" / "faiss.index"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 6
    max_prose_chunk_chars: int = 1200
    chunk_overlap_chars: int = 150

    @model_validator(mode="after")
    def resolve_pdf_location(self) -> "Settings":
        """Resolve relative PDF paths against BASE_DIR and fallback between root and source/."""
        if self.pdf_path.exists():
            return self
        candidates = [
            BASE_DIR / self.pdf_path,
            BASE_DIR / "source" / self.pdf_path.name,
            BASE_DIR / self.pdf_path.name,
        ]
        for candidate in candidates:
            if candidate.exists():
                self.pdf_path = candidate
                break
        return self


settings = Settings()
