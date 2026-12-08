from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.math_solver import evaluate_math_expression
from app.models import RichSourcePreview, SourceItem
from app.vector_store import HybridVectorStore, RetrievalHit


class LLMConfigurationError(Exception):
    """Raised when the LLM API key or configuration is missing."""


class LLMServiceError(Exception):
    """Raised when the upstream LLM provider fails."""


class LLMGroundedOutput(BaseModel):
    """Structured output returned by the LLM before mapping chunk IDs to verified sources."""

    answered: bool = Field(
        ...,
        description="True only if the provided textbook excerpts answer the question (or refute a false premise using the book). False if the book does not contain the answer.",
    )
    answer: str = Field(
        ...,
        description="Clear, concise answer grounded strictly in the excerpts, including step-by-step Python calculation working when arithmetic is needed, or a clear 'I don't know' statement when not in the book.",
    )
    used_chunk_ids: list[str] = Field(
        default_factory=list,
        description="List of exact chunk IDs (e.g. ['C1', 'C3']) directly used to answer. Must be empty [] if answered is false.",
    )


@dataclass
class EngineResult:
    answer: str
    sources: list[SourceItem]
    rich_sources: list[RichSourcePreview]
    latency_ms: float
    math_calls: list[dict[str, Any]]


_SYSTEM_INSTRUCTION = """You are a strict, accurate question-answering assistant for a single textbook: "Machine Learning Essentials" (48 pages, Niduslab Learning Series).

CRITICAL RULES:
1. SOURCE RESTRICTION: Answer ONLY using the provided textbook excerpts [C1], [C2], ... Do NOT use outside knowledge, general ML trivia, or assumptions not explicitly stated in the excerpts.
2. "I DON'T KNOW" RULE: If the excerpts do not contain the information needed to answer the question, set answered=false, used_chunk_ids=[], and state clearly: "I don't know. That information is not covered in Machine Learning Essentials."
3. FALSE PREMISES: If a question contains a false premise about a concept covered in the book (e.g., "Does ridge regression set weights to exactly zero?"), set answered=true, clearly state that it is false ("No..."), explain what the book actually says, and cite the chunk ID(s) used.
4. CALCULATIONS: Whenever the question involves ANY arithmetic, numerical substitution, percentages, probabilities, regression predictions, or metric calculations, you MUST call the `calculate_math` Python tool to compute the numbers instead of doing arithmetic in your head. Show the book's formula/model and the step-by-step working in your answer.
5. CITATIONS: Populate `used_chunk_ids` ONLY with the chunk IDs (like "C1") you actually relied on, and mention the relevant section, PDF page, and any Table/Figure number clearly in your answer text. If answered=false, `used_chunk_ids` MUST be [].
6. OUTPUT FORMAT: Return valid JSON matching the requested schema with keys `answered`, `answer`, and `used_chunk_ids`."""


def _safe_response_text(resp: Any) -> str:
    """Extract concatenated text parts without triggering non-text part warnings."""
    candidates = getattr(resp, "candidates", None) or []
    if candidates and getattr(candidates[0], "content", None):
        parts = getattr(candidates[0].content, "parts", None) or []
        texts = [getattr(p, "text", None) for p in parts if getattr(p, "text", None)]
        if texts:
            return "".join(texts)
    return getattr(resp, "text", "") or ""


def _extract_json_payload(raw_text: str) -> LLMGroundedOutput:
    """Parse JSON from model response text, handling optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    data = json.loads(cleaned)
    return LLMGroundedOutput.model_validate(data)


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return "503" in msg or "UNAVAILABLE" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg


class RAGEngine:
    """Grounded retrieval-augmented generation engine with Python math tool calling."""

    def __init__(
        self,
        store: HybridVectorStore,
        api_key: str,
        model_name: str,
        top_k: int = 6,
        fallback_models: tuple[str, ...] = ("gemini-3.6-flash", "gemini-3.8-flash"),
    ) -> None:
        self.store = store
        self.api_key = api_key.strip()
        self.model_name = model_name
        self.fallback_models = fallback_models
        self.top_k = top_k
        self._client = genai.Client(api_key=self.api_key) if self.api_key else None

    def _build_context_block(self, hits: list[RetrievalHit]) -> tuple[str, dict[str, RetrievalHit]]:
        chunk_map: dict[str, RetrievalHit] = {}
        parts: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            cid = f"C{idx}"
            chunk_map[cid] = hit
            c = hit.chunk
            lbl_info = f' | label="{c.label}"' if c.label else ' | label=""'
            header = f'[{cid}] section="{c.section}" | page={c.page} | type="{c.type}"{lbl_info}'
            parts.append(f"{header}\n{c.text}")
        return "\n\n---\n\n".join(parts), chunk_map

    def answer(self, question: str) -> EngineResult:
        t0 = time.perf_counter()

        if not self._client:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Set it in your .env file or environment."
            )

        hits = self.store.search(question, top_k=self.top_k)
        if not hits:
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return EngineResult(
                answer="I don't know. No relevant content was found in Machine Learning Essentials.",
                sources=[],
                rich_sources=[],
                latency_ms=elapsed,
                math_calls=[],
            )

        context_text, chunk_map = self._build_context_block(hits)
        math_calls: list[dict[str, Any]] = []

        def calculate_math(expression: str) -> str:
            """Evaluate a mathematical expression accurately in Python.

            Supports +, -, *, /, **, exp, log, ln, log2, sqrt, abs, round,
            and textbook helpers: sigmoid(z), softmax(s1, s2, ...), odds(p),
            bayes_posterior(prior, likelihood_given_true, likelihood_given_false),
            precision(tp, fp), recall(tp, fn), f1_score(p, r), accuracy(tp, tn, fp, fn),
            specificity(tn, fp), binary_entropy(p), gini_index(p), mse(...), rmse(...), mae(...).

            Args:
                expression: Python-style arithmetic or function expression using numbers only.
            """
            res = evaluate_math_expression(expression)
            math_calls.append(res)
            return json.dumps(res)

        user_prompt = (
            f"TEXTBOOK EXCERPTS:\n{context_text}\n\n"
            f"USER QUESTION:\n{question}"
        )

        try:
            parsed = self._call_with_fallback(user_prompt, calculate_math)
        except LLMConfigurationError:
            raise
        except Exception as exc:
            raise LLMServiceError(f"LLM request failed: {exc}") from exc

        sources: list[SourceItem] = []
        rich_sources: list[RichSourcePreview] = []

        if parsed.answered and parsed.used_chunk_ids:
            seen_keys: set[tuple[str, int, str, str]] = set()
            for cid in parsed.used_chunk_ids:
                hit = chunk_map.get(cid)
                if hit is None:
                    continue
                c = hit.chunk
                key = (c.section, c.page, c.type, c.label)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                sources.append(
                    SourceItem(
                        section=c.section,
                        page=c.page,
                        type=c.type,
                        label=c.label,
                    )
                )
                rich_sources.append(
                    RichSourcePreview(
                        section=c.section,
                        page=c.page,
                        type=c.type,
                        label=c.label,
                        snippet=c.text[:320] + ("..." if len(c.text) > 320 else ""),
                        image_url=c.image_url,
                    )
                )

        if not sources:
            if not parsed.answered:
                final_answer = parsed.answer
            else:
                final_answer = "I don't know. That information could not be verified in Machine Learning Essentials."
        else:
            final_answer = parsed.answer

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        return EngineResult(
            answer=final_answer,
            sources=sources,
            rich_sources=rich_sources,
            latency_ms=elapsed,
            math_calls=math_calls,
        )

    def _call_with_fallback(self, user_prompt: str, calculate_math: Any) -> LLMGroundedOutput:
        models_to_try = [self.model_name] + [
            m for m in self.fallback_models if m != self.model_name
        ]
        last_exc: Exception | None = None
        for idx, model in enumerate(models_to_try):
            try:
                return self._call_gemini_chat(model, user_prompt, calculate_math)
            except Exception as exc:
                last_exc = exc
                if _is_transient_error(exc) and idx < len(models_to_try) - 1:
                    time.sleep(0.8)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _call_gemini_chat(
        self, model: str, user_prompt: str, calculate_math: Any
    ) -> LLMGroundedOutput:
        assert self._client is not None
        try:
            chat = self._client.chats.create(
                model=model,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_INSTRUCTION,
                    tools=[calculate_math],
                    response_mime_type="application/json",
                    response_json_schema=LLMGroundedOutput.model_json_schema(),
                ),
            )
            resp = chat.send_message(user_prompt)
            resp_text = _safe_response_text(resp)
            if resp_text:
                return _extract_json_payload(resp_text)
        except Exception as primary_exc:
            if _is_transient_error(primary_exc):
                raise
            msg = str(primary_exc).lower()
            if "schema" not in msg and "json" not in msg and "tool" not in msg and "400" not in msg:
                raise

        # Fallback: 2-step (tool-calling chat, then JSON formatting) if combined schema+tools is unsupported
        chat = self._client.chats.create(
            model=model,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                tools=[calculate_math],
            ),
        )
        step1 = chat.send_message(user_prompt)
        draft_text = _safe_response_text(step1)
        try:
            return _extract_json_payload(draft_text)
        except Exception:
            step2 = self._client.models.generate_content(
                model=model,
                contents=(
                    "Convert this grounded answer into the exact JSON schema "
                    "(answered, answer, used_chunk_ids). Do not invent new facts or chunk IDs.\n\n"
                    f"DRAFT:\n{draft_text}\n\nORIGINAL PROMPT:\n{user_prompt}"
                ),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=LLMGroundedOutput.model_json_schema(),
                ),
            )
            return _extract_json_payload(_safe_response_text(step2) or "{}")
