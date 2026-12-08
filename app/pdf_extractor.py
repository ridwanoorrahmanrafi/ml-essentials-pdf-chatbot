from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pymupdf


ContentType = Literal["text", "table", "figure", "formula"]

# Compound words whose hyphen should be preserved when wrapped across lines.
_COMPOUND_PREFIXES = {
    "long",
    "high",
    "low",
    "eigen",
    "cross",
    "one",
    "two",
    "three",
    "mini",
    "pre",
    "post",
    "non",
    "anti",
    "over",
    "under",
    "self",
    "semi",
    "multi",
    "sub",
    "well",
    "ill",
    "out",
    "off",
    "hand",
    "all",
    "built",
    "real",
    "short",
    "medium",
    "small",
    "large",
    "wide",
    "soft",
    "hard",
    "k",
    "t",
    "back",
    "feed",
    "up",
    "down",
    "top",
    "bottom",
    "left",
    "right",
    "first",
    "second",
    "decision",
    "feature",
    "nearest",
    "least",
    "bell",
    "step",
    "held",
    "yes",
    "time",
    "grid",
    "data",
    "class",
    "label",
    "general",
    "twenty",
    "seventy",
    "eighty",
    "ninety",
    "within",
    "between",
    "per",
    "add",
    "by",
    "s",
}

_NUMBERED_EQ_RE = re.compile(r"\((\d+\.\d+\.\d+)\)")
_TABLE_CAP_RE = re.compile(r"^(Table\s+[A-Z0-9]+\.\d+\.\d+)\.\s*(.+)$", re.DOTALL)
_FIG_CAP_RE = re.compile(r"^(Figure\s+[A-Z0-9]+\.\d+\.\d+)\.\s*(.+)$", re.DOTALL)


class PDFExtractionError(Exception):
    """Raised when the source PDF cannot be opened or parsed."""


@dataclass
class ExtractedItem:
    """Represents a single structured unit extracted from a PDF page."""

    item_id: str
    page: int
    section: str
    type: ContentType
    label: str
    text: str
    bbox: tuple[float, float, float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _clean_line_wraps(text: str) -> str:
    """Join soft line wraps cleanly while preserving compound hyphens."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    if not lines:
        return ""
    out_parts: list[str] = []
    for raw in lines:
        ln = raw.strip()
        if not ln:
            if out_parts and out_parts[-1] != "\n":
                out_parts.append("\n")
            continue
        if not out_parts or out_parts[-1] == "\n":
            out_parts.append(ln)
            continue
        prev = out_parts[-1]
        if prev.endswith("-") and not prev.endswith(" -"):
            last_word = re.split(r"[\s(/]+", prev[:-1])[-1].lower()
            if last_word in _COMPOUND_PREFIXES:
                out_parts[-1] = prev + ln
            else:
                out_parts[-1] = prev[:-1] + ln
        elif prev.endswith("\u2013"):  # en-dash
            out_parts[-1] = prev + ln
        else:
            out_parts[-1] = prev + " " + ln
    result = "\n".join(p for p in out_parts if p != "\n")
    return re.sub(r"[ \t]+", " ", result).strip()


def _join_cell_tokens(tokens: list[str]) -> str:
    """Join word tokens inside a table cell, handling soft line-break hyphens."""
    out = ""
    for tok in tokens:
        if not out:
            out = tok
        elif out.endswith("-") and not out.endswith(" -"):
            last_word = re.split(r"[\s(/]+", out[:-1])[-1].lower()
            if last_word in _COMPOUND_PREFIXES:
                out = out + tok
            else:
                out = out[:-1] + tok
        elif out.endswith("\u2013"):
            out = out + tok
        else:
            out += " " + tok
    return out.strip()


def _find_column_bounds(
    words: list[tuple[Any, ...]], x_min: float, x_max: float, min_gap: int = 8
) -> list[tuple[float, float]]:
    """Detect column x-intervals by projecting word horizontal spans."""
    width = max(1, int(x_max - x_min) + 2)
    bins = [0] * width
    for w in words:
        a = max(0, int(round(w[0] - x_min)))
        b = min(width, int(round(w[2] - x_min)) + 1)
        for k in range(a, b):
            bins[k] += 1

    splits: list[float] = []
    in_gap = False
    start = 0
    for idx, val in enumerate(bins):
        if val == 0 and not in_gap:
            in_gap = True
            start = idx
        elif val > 0 and in_gap:
            in_gap = False
            if idx - start >= min_gap and start > 0:
                splits.append(x_min + (start + idx) / 2.0)

    bounds = [x_min - 5.0] + splits + [x_max + 5.0]
    return list(zip(bounds[:-1], bounds[1:]))


def _extract_booktabs_table(
    page: pymupdf.Page,
    top_y: float,
    mid_y: float,
    bot_y: float,
    x0: float,
    x1: float,
) -> tuple[list[str], list[list[str]]]:
    """Extract headers and rows from a booktabs-styled table using rule coordinates."""
    words = [
        w
        for w in page.get_text("words")
        if w[0] >= x0 - 6 and w[2] <= x1 + 6 and w[1] >= top_y - 2 and w[3] <= bot_y + 2
    ]
    cols = _find_column_bounds(words, x0, x1)

    def assign_col(w: tuple[Any, ...]) -> int:
        cx = (w[0] + w[2]) / 2.0
        for idx, (a, b) in enumerate(cols):
            if a <= cx <= b:
                return idx
        return 0

    words_sorted = sorted(words, key=lambda w: (round(w[1], 1), w[0]))
    lines: list[dict[str, Any]] = []
    for w in words_sorted:
        if not lines or abs(w[1] - lines[-1]["y"]) > 3.5:
            lines.append({"y": w[1], "cells": [[] for _ in cols]})
        lines[-1]["cells"][assign_col(w)].append(w)

    header_lines = [ln for ln in lines if ln["y"] < mid_y]
    body_lines = [ln for ln in lines if ln["y"] >= mid_y]

    headers: list[str] = []
    for ci in range(len(cols)):
        toks = [
            w[4]
            for ln in header_lines
            for w in sorted(ln["cells"][ci], key=lambda x: x[0])
        ]
        headers.append(_join_cell_tokens(toks))

    rows: list[list[list[tuple[Any, ...]]]] = []
    for ln in body_lines:
        has_c0 = len(ln["cells"][0]) > 0
        has_c1 = len(cols) > 1 and len(ln["cells"][1]) > 0
        if not rows:
            rows.append([list(c) for c in ln["cells"]])
        elif has_c0 and has_c1:
            rows.append([list(c) for c in ln["cells"]])
        else:
            for ci in range(len(cols)):
                rows[-1][ci].extend(ln["cells"][ci])

    table_rows: list[list[str]] = []
    for r in rows:
        row_cells = [
            _join_cell_tokens(
                [w[4] for w in sorted(cell, key=lambda x: (round(x[1], 1), x[0]))]
            )
            for cell in r
        ]
        table_rows.append(row_cells)

    return headers, table_rows


def _format_table_text(
    label: str,
    caption: str,
    section: str,
    page_num: int,
    headers: list[str],
    rows: list[list[str]],
) -> str:
    """Format a table as Markdown + row-wise summary so rows/columns stay bound together."""
    clean_headers = [h if h else "Attribute" for h in headers]
    md_header = "| " + " | ".join(clean_headers) + " |"
    md_sep = "| " + " | ".join(["---"] * len(clean_headers)) + " |"
    md_rows = ["| " + " | ".join(r) + " |" for r in rows]

    row_summaries: list[str] = []
    for r in rows:
        pairs = [
            f"{clean_headers[i]}: {r[i]}"
            for i in range(min(len(clean_headers), len(r)))
            if r[i]
        ]
        if pairs:
            row_summaries.append("- " + "; ".join(pairs))

    parts = [
        f"{label}. {caption}",
        f"Section: {section} | PDF Page: {page_num}",
        "",
        md_header,
        md_sep,
        *md_rows,
        "",
        "Row-by-row details:",
        *row_summaries,
    ]
    return "\n".join(parts)


def _load_figure_descriptions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _build_section_map(doc: pymupdf.Document) -> dict[int, list[tuple[float, str]]]:
    """Collect ordered (y_pos, section_title) markers per page using TOC + font-size cues."""
    toc = doc.get_toc()
    chapter_starts: dict[int, str] = {}
    chapter_num = 0
    for level, title, pno in toc:
        if level == 1:
            chapter_num += 1
            prefix = "A" if chapter_num == 10 else str(chapter_num)
            chapter_starts[pno] = f"Chapter {prefix}: {title}"

    page_sections: dict[int, list[tuple[float, str]]] = {}
    current_section = "Front Matter"

    for pno in range(1, len(doc) + 1):
        page = doc[pno - 1]
        markers: list[tuple[float, str]] = []
        d = page.get_text("dict")

        if pno == 1:
            current_section = "Title Page"
        elif pno == 2:
            current_section = "Preface"
        elif pno in (3, 4):
            current_section = "Contents"
        elif pno in chapter_starts:
            current_section = chapter_starts[pno]

        markers.append((0.0, current_section))

        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            y0 = float(block["bbox"][1])
            if y0 < 45.0 or y0 > 675.0:
                continue

            spans = [
                sp
                for ln in block.get("lines", [])
                for sp in ln.get("spans", [])
                if sp.get("text", "").strip()
            ]
            if not spans:
                continue
            max_size = max(sp.get("size", 0.0) for sp in spans)
            raw_text = " ".join(sp["text"].strip() for sp in spans)
            clean_text = re.sub(r"\s+", " ", raw_text).strip()

            if max_size >= 11.5 and re.match(r"^([1-9]\.\d+|A\.\d+)\s+\S+", clean_text):
                clean_text = clean_text.replace("k -Nearest", "k-Nearest")
                current_section = clean_text
                markers.append((y0, current_section))
            elif max_size >= 11.5 and clean_text == "Exercises":
                ch_prefix = current_section.split(".")[0].replace("Chapter ", "").split(":")[0].strip()
                if ch_prefix.isdigit() or ch_prefix == "A":
                    ex_section = f"Chapter {ch_prefix} Exercises"
                else:
                    ex_section = "Exercises"
                current_section = ex_section
                markers.append((y0, current_section))

        page_sections[pno] = sorted(markers, key=lambda x: x[0])

    return page_sections


def _section_at_y(markers: list[tuple[float, str]], y: float) -> str:
    sec = markers[0][1] if markers else "General"
    for my, title in markers:
        if my <= y + 6.0:
            sec = title
        else:
            break
    return sec


def extract_pdf_items(
    pdf_path: Path,
    figure_descriptions_path: Path,
    assets_dir: Path | None = None,
    render_assets: bool = True,
) -> list[ExtractedItem]:
    """Extract all text blocks, tables, figures, and formulas from Machine_Learning_Essentials.pdf."""
    if not pdf_path.exists():
        raise PDFExtractionError(f"PDF file not found: {pdf_path}")

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise PDFExtractionError(f"Failed to open PDF '{pdf_path}': {exc}") from exc

    if len(doc) == 0:
        raise PDFExtractionError(f"PDF file is empty: {pdf_path}")

    if render_assets and assets_dir is not None:
        assets_dir.mkdir(parents=True, exist_ok=True)

    fig_descs = _load_figure_descriptions(figure_descriptions_path)
    section_map = _build_section_map(doc)
    section_by_code: dict[str, str] = {}
    for markers in section_map.values():
        for _, sec_title in markers:
            m_code = re.match(r"^([1-9]\.\d+|A\.\d+)\s+", sec_title)
            if m_code:
                section_by_code[m_code.group(1)] = sec_title

    def _resolve_labeled_section(label: str, fallback_markers: list[tuple[float, str]], y: float) -> str:
        m_lbl = re.search(r"([1-9]\.\d+|A\.\d+)\.\d+$", label)
        if m_lbl and m_lbl.group(1) in section_by_code:
            return section_by_code[m_lbl.group(1)]
        return _section_at_y(fallback_markers, y)

    items: list[ExtractedItem] = []

    for pno in range(1, len(doc) + 1):
        page = doc[pno - 1]
        markers = section_map[pno]
        blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1], 1), round(b[0], 1)))

        claimed_ranges: list[tuple[float, float]] = []

        # 1. Extract Tables on this page
        for b in blocks:
            raw = b[4].strip()
            m_tbl = _TABLE_CAP_RE.match(_clean_line_wraps(raw))
            if not m_tbl:
                continue
            tbl_label = m_tbl.group(1)
            tbl_caption = m_tbl.group(2)
            tbl_sec = _resolve_labeled_section(tbl_label, markers, b[1])

            if tbl_label == "Table 5.3.1":
                headers = ["Actual \\ Predicted", "Positive", "Negative"]
                rows = [
                    ["Positive", "True positive (TP)", "False negative (FN)"],
                    ["Negative", "False positive (FP)", "True negative (TN)"],
                ]
                crop_rect = pymupdf.Rect(120, b[1] - 4, 395, 622)
                claimed_ranges.append((b[1] - 2, 622.0))
            else:
                hlines = sorted(
                    set(
                        (
                            round(d["rect"].y0, 1),
                            round(d["rect"].x0, 1),
                            round(d["rect"].x1, 1),
                        )
                        for d in page.get_drawings()
                        if d["rect"].width > 120
                        and d["rect"].height < 3
                        and d["rect"].y0 >= b[1] - 5
                    )
                )
                if len(hlines) >= 3:
                    top_y, tx0, tx1 = hlines[0]
                    mid_y = hlines[1][0]
                    bot_y = hlines[2][0]
                    headers, rows = _extract_booktabs_table(
                        page, top_y, mid_y, bot_y, tx0, tx1
                    )
                    crop_rect = pymupdf.Rect(tx0 - 8, b[1] - 4, tx1 + 8, bot_y + 6)
                    claimed_ranges.append((b[1] - 2, bot_y + 4))
                else:
                    continue

            slug = tbl_label.lower().replace(" ", "_").replace(".", "_")
            asset_rel = f"/assets/{slug}.png"
            if render_assets and assets_dir is not None:
                pix = page.get_pixmap(clip=crop_rect, dpi=180)
                pix.save(str(assets_dir / f"{slug}.png"))

            tbl_text = _format_table_text(tbl_label, tbl_caption, tbl_sec, pno, headers, rows)
            items.append(
                ExtractedItem(
                    item_id=f"p{pno}_{slug}",
                    page=pno,
                    section=tbl_sec,
                    type="table",
                    label=tbl_label,
                    text=tbl_text,
                    bbox=(crop_rect.x0, crop_rect.y0, crop_rect.x1, crop_rect.y1),
                    metadata={
                        "caption": tbl_caption,
                        "image_url": asset_rel,
                        "headers": headers,
                        "rows": rows,
                    },
                )
            )

        # 2. Extract Figures on this page
        for b in blocks:
            raw = b[4].strip()
            m_fig = _FIG_CAP_RE.match(_clean_line_wraps(raw))
            if not m_fig:
                continue
            fig_label = m_fig.group(1)
            fig_caption = m_fig.group(2)
            fig_sec = _resolve_labeled_section(fig_label, markers, b[1])

            fig_top = 48.0
            for prev_b in blocks:
                if prev_b[3] >= b[1] - 2:
                    continue
                if prev_b[2] - prev_b[0] > 260 and prev_b[0] <= 65 and prev_b[3] < b[1] - 40:
                    fig_top = max(fig_top, prev_b[3] + 4)

            draw_tops = [
                d["rect"].y0
                for d in page.get_drawings()
                if d["rect"].y1 <= b[1] and d["rect"].y0 >= fig_top - 10 and d["rect"].y0 > 45
            ]
            if draw_tops:
                fig_top = max(45.0, min(draw_tops) - 8)

            crop_rect = pymupdf.Rect(46, fig_top, 468, b[3] + 4)
            claimed_ranges.append((fig_top, b[3] + 2))

            slug = fig_label.lower().replace(" ", "_").replace(".", "_")
            asset_rel = f"/assets/{slug}.png"
            if render_assets and assets_dir is not None:
                pix = page.get_pixmap(clip=crop_rect, dpi=180)
                pix.save(str(assets_dir / f"{slug}.png"))

            saved = fig_descs.get(fig_label, {})
            desc = saved.get("description", "")
            fig_text = (
                f"{fig_label}. {fig_caption}\n"
                f"Section: {fig_sec} | PDF Page: {pno}\n"
                f"Visual content: {desc}"
            ).strip()

            items.append(
                ExtractedItem(
                    item_id=f"p{pno}_{slug}",
                    page=pno,
                    section=fig_sec,
                    type="figure",
                    label=fig_label,
                    text=fig_text,
                    bbox=(crop_rect.x0, crop_rect.y0, crop_rect.x1, crop_rect.y1),
                    metadata={"caption": fig_caption, "image_url": asset_rel},
                )
            )

        # 3. Extract remaining text, definitions, worked examples, and formulas
        raw_text_blocks: list[tuple[int, float, float, float, float, str]] = []
        for idx, b in enumerate(blocks):
            x0, y0, x1, y1, raw_txt, *_ = b
            if y0 < 45.0 or y0 > 675.0:
                continue
            cy = (y0 + y1) / 2.0
            if any(r0 <= cy <= r1 for r0, r1 in claimed_ranges):
                continue
            cleaned = _clean_line_wraps(raw_txt)
            if not cleaned:
                continue
            # Skip standalone large chapter numbers (e.g., "1", "2", ..., "A")
            if re.fullmatch(r"([1-9]|A)", cleaned) and (y1 - y0) > 25:
                continue
            raw_text_blocks.append((idx, x0, y0, x1, y1, cleaned))

        # Merge box titles ("Worked Example: ...", "Chapter Summary") and displayed formulas
        i = 0
        while i < len(raw_text_blocks):
            idx, x0, y0, x1, y1, cleaned = raw_text_blocks[i]
            sec = _section_at_y(markers, y0)

            # Merge box title with following box body
            if (
                cleaned.startswith("Worked Example:") or cleaned == "Chapter Summary"
            ) and i + 1 < len(raw_text_blocks):
                _, nx0, ny0, nx1, ny1, ncleaned = raw_text_blocks[i + 1]
                cleaned = f"{cleaned}\n{ncleaned}"
                x0 = min(x0, nx0)
                x1 = max(x1, nx1)
                y1 = ny1
                i += 2
            # Merge Definition 2.2.1 + numerator + denominator (2.2.1) into one atomic formula item
            elif pno == 11 and cleaned.startswith("Definition 2.2.1"):
                cleaned = (
                    "Definition 2.2.1 (Bayes' theorem). Bayes' theorem is the rule for updating a belief "
                    "in light of new evidence. It states that the probability of a hypothesis after seeing "
                    "evidence (the posterior) is proportional to the probability of the evidence under that "
                    "hypothesis (the likelihood) multiplied by the probability of the hypothesis before "
                    "seeing the evidence (the prior):\n"
                    "Formula (2.2.1): P(hypothesis | evidence) = "
                    "[P(evidence | hypothesis) * P(hypothesis)] / P(evidence)."
                )
                # Skip the two split fraction blocks if present
                j = i + 1
                while j < len(raw_text_blocks) and (
                    "P(hypothesis | evidence)" in raw_text_blocks[j][5]
                    or "(2.2.1)" in raw_text_blocks[j][5]
                ):
                    j += 1
                i = j
                items.append(
                    ExtractedItem(
                        item_id=f"p{pno}_b{idx}",
                        page=pno,
                        section=sec,
                        type="formula",
                        label="",
                        text=cleaned,
                        bbox=(x0, y0, x1, y1),
                    )
                )
                continue
            else:
                i += 1

            # Normalize other displayed equations
            item_type: ContentType = "text"
            if pno == 13 and "(2.3.1)" in cleaned:
                cleaned = "Formula (2.3.1) (Gradient descent): new weights = old weights - learning rate * gradient."
                item_type = "formula"
            elif pno == 15 and "(3.1.1)" in cleaned:
                cleaned = "Formula (3.1.1) (Linear model): predicted value = intercept + weight * feature."
                item_type = "formula"
            elif pno == 20 and "(4.1.1)" in cleaned:
                cleaned = "Formula (4.1.1) (Sigmoid function): sigmoid(z) = 1 / (1 + e^(-z))."
                item_type = "formula"
            elif pno == 16 and "Worked Example: Reading a fitted model" in cleaned:
                cleaned += (
                    "\nLinear house-price model formula: "
                    "Price ($1000) = 40 + 2.1 * Area (m^2) - 1.5 * Age (years)."
                )
                item_type = "formula"
            elif _NUMBERED_EQ_RE.search(cleaned):
                item_type = "formula"

            items.append(
                ExtractedItem(
                    item_id=f"p{pno}_b{idx}",
                    page=pno,
                    section=sec,
                    type=item_type,
                    label="",
                    text=cleaned,
                    bbox=(x0, y0, x1, y1),
                )
            )

    doc.close()
    return items
