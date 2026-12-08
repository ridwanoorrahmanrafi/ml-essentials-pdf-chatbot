from typing import Literal
from pydantic import BaseModel, Field, field_validator


SourceType = Literal["text", "table", "figure", "formula"]


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    question: str = Field(..., description="Question to answer using the textbook PDF.")

    @field_validator("question")
    @classmethod
    def validate_question_not_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        if len(cleaned) > 2000:
            raise ValueError("Question must be 2000 characters or fewer.")
        return cleaned


class SourceItem(BaseModel):
    """Normalized citation pointing to a section, PDF page, content type, and optional label."""

    section: str
    page: int = Field(..., ge=1, le=48)
    type: SourceType
    label: str = ""


class AskResponse(BaseModel):
    """Exact response payload required by POST /ask."""

    answer: str
    sources: list[SourceItem]


class RichSourcePreview(SourceItem):
    """Extended source item with preview snippet and optional image URL for the Web UI."""

    snippet: str = ""
    image_url: str | None = None


class RichAskResponse(BaseModel):
    """Extended response payload for the interactive Web UI (/api/ask)."""

    answer: str
    sources: list[RichSourcePreview]
    latency_ms: float
    math_calls: list[dict] = Field(default_factory=list)
