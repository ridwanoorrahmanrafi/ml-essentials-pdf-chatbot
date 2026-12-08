from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.pdf_extractor import ContentType, ExtractedItem


@dataclass
class DocumentChunk:
    """A retrieval-ready chunk linked to section, PDF page (1..48), type, and label."""

    chunk_id: str
    page: int
    section: str
    type: ContentType
    label: str
    text: str
    image_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_search_text(self) -> str:
        """Return text enriched with structural metadata for dense + BM25 indexing."""
        lbl_part = f" | Label: {self.label}" if self.label else ""
        return f"[Section: {self.section} | PDF Page: {self.page} | Type: {self.type}{lbl_part}]\n{self.text}"


def _is_atomic_text_block(item: ExtractedItem) -> bool:
    t = item.text.lstrip()
    return (
        t.startswith("Worked Example:")
        or t.startswith("Definition ")
        or t.startswith("Key Idea")
        or t.startswith("Chapter Summary")
        or t.startswith("Avoid data leakage")
    )


def chunk_extracted_items(
    items: list[ExtractedItem],
    max_prose_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Group extracted items into structure-aware chunks without splitting tables, formulas, figures, or worked examples."""
    # Filter out cover page (p.1) and Table of Contents (pp.3-4) to prevent noisy TOC matches
    filtered = [it for it in items if it.page not in (1, 3, 4)]

    # Merge short standalone formula items with their immediately preceding Definition/concept paragraph
    merged_items: list[ExtractedItem] = []
    for it in filtered:
        if (
            it.type == "formula"
            and len(it.text) < 220
            and merged_items
            and merged_items[-1].page == it.page
            and merged_items[-1].section == it.section
            and merged_items[-1].type == "text"
        ):
            prev = merged_items.pop()
            merged_items.append(
                ExtractedItem(
                    item_id=it.item_id,
                    page=it.page,
                    section=it.section,
                    type="formula",
                    label=it.label,
                    text=f"{prev.text}\n{it.text}",
                    bbox=it.bbox,
                    metadata=it.metadata,
                )
            )
        else:
            merged_items.append(it)

    chunks: list[DocumentChunk] = []
    chunk_counter = 0

    prose_buffer: list[ExtractedItem] = []
    prose_len = 0
    buf_page: int | None = None
    buf_section: str | None = None

    def flush_prose(carry_overlap: bool = False) -> None:
        nonlocal prose_buffer, prose_len, chunk_counter
        if not prose_buffer:
            return
        chunk_counter += 1
        combined = "\n\n".join(x.text for x in prose_buffer)
        chunks.append(
            DocumentChunk(
                chunk_id=f"chunk_{chunk_counter:04d}",
                page=prose_buffer[0].page,
                section=prose_buffer[0].section,
                type="text",
                label="",
                text=combined,
            )
        )
        if carry_overlap and len(prose_buffer) > 1 and len(prose_buffer[-1].text) <= overlap_chars * 2:
            last_item = prose_buffer[-1]
            prose_buffer = [last_item]
            prose_len = len(last_item.text)
        else:
            prose_buffer = []
            prose_len = 0

    for it in merged_items:
        # Atomic non-prose items or protected blocks are never combined/split across boundaries
        if it.type in ("table", "figure", "formula"):
            flush_prose(carry_overlap=False)
            chunk_counter += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_{chunk_counter:04d}",
                    page=it.page,
                    section=it.section,
                    type=it.type,
                    label=it.label,
                    text=it.text,
                    image_url=it.metadata.get("image_url"),
                    metadata=it.metadata,
                )
            )
            continue

        # Flush if page or section changed
        if prose_buffer and (it.page != buf_page or it.section != buf_section):
            flush_prose(carry_overlap=False)

        # If adding an atomic worked example / definition would exceed limit, flush first so it stays whole
        if prose_buffer and (
            prose_len + len(it.text) + 2 > max_prose_chars
            or (_is_atomic_text_block(it) and prose_len > max_prose_chars * 0.65)
        ):
            same_sec = it.page == buf_page and it.section == buf_section
            flush_prose(carry_overlap=same_sec and not _is_atomic_text_block(it))

        buf_page = it.page
        buf_section = it.section
        prose_buffer.append(it)
        prose_len += len(it.text) + 2

    flush_prose(carry_overlap=False)
    return chunks


def save_chunks(chunks: list[DocumentChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(c) for c in chunks], fh, ensure_ascii=False, indent=2)


def load_chunks(path: Path) -> list[DocumentChunk]:
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [DocumentChunk(**item) for item in raw]
