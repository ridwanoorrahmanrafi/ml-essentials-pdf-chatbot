"""Optional utility script to generate/refresh figure descriptions using Gemini Vision.

Usage:
    python -m scripts.describe_figures

Requires GEMINI_API_KEY in .env or environment variables.
The generated descriptions are committed to data/figure_descriptions.json so the
FastAPI app runs without needing a vision model call at runtime.
"""

from __future__ import annotations

import json
from pathlib import Path

from google import genai
from google.genai import types

from app.config import settings
from app.pdf_extractor import extract_pdf_items


def main() -> None:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY must be set to run Gemini Vision figure description.")

    client = genai.Client(api_key=settings.gemini_api_key)
    items = extract_pdf_items(
        pdf_path=settings.pdf_path,
        figure_descriptions_path=settings.figure_descriptions_path,
        assets_dir=settings.assets_dir,
        render_assets=True,
    )

    figures = [it for it in items if it.type == "figure"]
    results: dict[str, dict] = {}

    for fig in figures:
        slug = fig.label.lower().replace(" ", "_").replace(".", "_")
        img_path = settings.assets_dir / f"{slug}.png"
        if not img_path.exists():
            continue
        img_bytes = img_path.read_bytes()
        prompt = (
            f"Describe this textbook figure ({fig.label}, caption: {fig.metadata.get('caption', '')}) "
            "in precise, searchable detail. Include every axis label, legend item, numeric value, "
            "equation shown inside the plot, decision tree node/edge/leaf path, or network layer count "
            "so someone can answer factual questions purely from your description."
        )
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=[
                prompt,
                types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            ],
        )
        results[fig.label] = {
            "label": fig.label,
            "page": fig.page,
            "section": fig.section,
            "caption": fig.metadata.get("caption", ""),
            "description": (resp.text or "").strip(),
        }
        print(f"Described {fig.label} (p.{fig.page})")

    output_path = Path(settings.figure_descriptions_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"Saved {len(results)} figure descriptions to {output_path}")


if __name__ == "__main__":
    main()
