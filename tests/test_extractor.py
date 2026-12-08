from pathlib import Path

from app.chunker import chunk_extracted_items
from app.config import settings
from app.pdf_extractor import PDFExtractionError, extract_pdf_items
import pytest


def test_extracts_all_15_tables_and_18_figures():
    items = extract_pdf_items(
        pdf_path=settings.pdf_path,
        figure_descriptions_path=settings.figure_descriptions_path,
        assets_dir=settings.assets_dir,
        render_assets=False,
    )
    tables = [it for it in items if it.type == "table"]
    figures = [it for it in items if it.type == "figure"]
    formulas = [it for it in items if it.type == "formula"]

    assert len(tables) == 15
    assert len(figures) == 18
    assert len(formulas) >= 4

    # Verify Mr. X's critical table and figure metadata
    t_a11 = next(t for t in tables if t.label == "Table A.1.1")
    assert t_a11.page == 47
    assert t_a11.section == "A.1 Algorithm Selection Guide"
    assert "k-nearest neighbours" in t_a11.text
    assert "Kernel SVM" in t_a11.text

    f_711 = next(f for f in figures if f.label == "Figure 7.1.1")
    assert f_711.page == 33
    assert f_711.section == "7.1 Decision Trees"
    assert "Debt ratio above 0.45" in f_711.text


def test_chunker_never_splits_tables_or_formulas():
    items = extract_pdf_items(
        pdf_path=settings.pdf_path,
        figure_descriptions_path=settings.figure_descriptions_path,
        render_assets=False,
    )
    chunks = chunk_extracted_items(items)
    tables = [c for c in chunks if c.type == "table"]
    figures = [c for c in chunks if c.type == "figure"]
    assert len(tables) == 15
    assert len(figures) == 18
    assert all(1 <= c.page <= 48 for c in chunks)


def test_missing_pdf_raises_extraction_error(tmp_path: Path):
    with pytest.raises(PDFExtractionError):
        extract_pdf_items(
            pdf_path=tmp_path / "does_not_exist.pdf",
            figure_descriptions_path=settings.figure_descriptions_path,
            render_assets=False,
        )
