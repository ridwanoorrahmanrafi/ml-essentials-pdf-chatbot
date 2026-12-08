# AI Usage Disclosure

## 1. AI Tools Used
- **Antigravity (powered by Gemini)**: Used as an AI pair-programming assistant inside the workspace to inspect the 48-page PDF layout, scaffold the FastAPI service, write the PyMuPDF coordinate-based table/figure extractor, implement the FAISS + BM25 hybrid retriever, build the safe Python AST math evaluator, create the unit/evaluation tests, and draft the project documentation.
- **Google Gemini API (`google-genai`, `gemini-3.8-flash`)**: Used at runtime by the chatbot itself for grounded answer synthesis and Python math tool-calling.

## 2. Division of Work
- **AI mostly generated**:
  - Initial FastAPI boilerplate (`app/main.py`), Pydantic schemas (`app/models.py`), `app/vector_store.py`, `app/rag_engine.py`, `app/static/index.html`, and test scaffolding (`tests/`).
  - Initial coordinate-based table parser (`app/pdf_extractor.py`) and AST math evaluator (`app/math_solver.py`).
- **Human-directed / reviewed / refined**:
  - Choosing the system architecture (hybrid FAISS + BM25 with Reciprocal Rank Fusion, deterministic chunk-ID-to-source mapping rather than letting the LLM write page numbers, and an AST-safe Python math tool instead of `eval()`).
  - Visually inspecting all 48 PDF pages and rendered PNG crops (`data/assets/*.png`), verifying the 18 figure descriptions (`data/figure_descriptions.json`), and refining edge cases in table row grouping and chapter section assignment.
  - Designing and verifying the 25-question evaluation suite (`tests/eval_questions.json`) and reviewing failure modes.

## 3. One AI Idea We Did Not Accept (and Why)
- **Rejected idea**: Using `pdfplumber` page-wide `extract_tables({"vertical_strategy": "text", "horizontal_strategy": "lines"})` and letting the LLM directly output `{section, page, type, label}` strings in its JSON response.
- **Why rejected**:
  1. Inspecting `pdfplumber`'s actual output on PDF pages 6, 18, 25, and 47 showed that `booktabs` tables without vertical borders caused `pdfplumber` to pull adjacent `Definition` boxes and prose paragraphs into table rows, drop spaces in captions, and collapse multi-line rows in `Table A.1.1`. Switching to PyMuPDF `page.get_drawings()` horizontal-rule bounds + word x-projection fixed every table cleanly.
  2. Letting the LLM directly emit `{section, page, label}` strings risks off-by-one page hallucinations (confusing printed book page numbers 1–44 with PDF page numbers 5–48). Instead, the LLM only returns chunk IDs (`C1`, `C2`, ...), and Python deterministically maps each ID back to verified chunk metadata.

## 4. One Mistake the AI Made (and How We Found It)
- **Mistake**: In the first draft of `app/pdf_extractor.py`, section headings were detected only when a single text block matched `^([1-9]\.\d+|A\.\d+)` or `^([1-9]|A)\s+\S+`, and `booktabs` table row splits assumed any line with text in column 0 and any other column started a new row.
- **How we found it**: By running an extraction verification script across all 48 pages before building the index:
  1. Even-numbered chapter opener pages (`Chapter 4` on p. 20, `Chapter 6`, etc.) put the large chapter number `"4"` in a separate block above `"Linear Models for Classification"`, so the opener paragraph inherited the *previous* chapter's `"X Exercises"` section label!
  2. In `Table A.1.1` (p. 47), `"Linear / logistic regression"` and `"k-nearest neighbours"` wrapped across two lines in both column 0 and column 4 (`"baselines, explanation, / many sparse features"`), splitting each algorithm into two rows.
- **Fix applied**: Used `doc.get_toc()` chapter page mappings to reset the active section at chapter boundaries, and required column 1 to be populated (since column 1 is never empty on the first line of a new row in any of the 14 `booktabs` tables) when detecting new rows.
