# Machine Learning Essentials — Grounded PDF Chatbot

A FastAPI + RAG chatbot built strictly for **`Machine_Learning_Essentials.pdf`** (48 pages, Niduslab Learning Series). It handles textbook prose, all 15 comparison tables, all 18 vector-drawn figures, mathematical formulas and worked examples (with arithmetic executed in Python), and strict `"I don't know"` abstention for out-of-book questions.

---

## Features & API Contract

### Required Endpoint: `POST /ask`
Request:
```json
{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}
```
Response:
```json
{
  "answer": "No, reject. According to the two-level loan approval decision tree (Figure 7.1.1, Section 7.1 Decision Trees, PDF p. 33), income above 40k follows the 'yes' branch to 'Debt ratio above 0.45?'; since 0.5 > 0.45, it follows the 'yes' branch to Reject.",
  "sources": [
    {
      "section": "7.1 Decision Trees",
      "page": 33,
      "type": "figure",
      "label": "Figure 7.1.1"
    }
  ]
}
```
- `page`: PDF page number (`1` to `48`).
- `type`: `"text"`, `"table"`, `"figure"`, or `"formula"`.
- `label`: `"Table X.Y.Z"` or `"Figure X.Y.Z"`, or `""` for text/formula.
- If the book does not contain the answer, the API says so clearly and returns `"sources": []`.

### Bonus Web UI & Diagnostics
- `GET /`: Interactive chat interface showing matched sources, rendered PNG previews of matched figures/tables (`data/assets/`), Python math execution traces, and response latency.
- `GET /health`: Reports PDF load status, indexed chunk count, and LLM configuration.

---

## Quick Start

### 1. Install Dependencies
Using `uv` (recommended):
```bash
uv venv .venv --python 3.12
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
Or with standard `pip`:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Google Gemini API key (free tier available from Google AI Studio):
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Build (or Verify) the Vector Index
Pre-built chunks (`data/extracted_chunks.json`), FAISS index (`data/faiss.index`), figure descriptions (`data/figure_descriptions.json`), and figure/table PNG crops (`data/assets/`) are included, or can be rebuilt anytime:
```bash
python -m scripts.build_index
```
*(Optional)* To regenerate figure descriptions from the cropped PNGs using Gemini Vision:
```bash
python -m scripts.describe_figures
```

### 4. Run the FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000`** for the Web UI, or test `POST /ask` directly:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which algorithms are slow to scale to big data?"}'
```

### 5. Run Tests & Retrieval Evaluation
```bash
pytest -v
python -m scripts.run_eval --mode retrieval
# With GEMINI_API_KEY set in .env:
python -m scripts.run_eval --mode live
```

---

## Key Design Choices

### 1. Tables (All 15 Tables Preserved Intact)
The textbook uses LaTeX `booktabs`-style tables (horizontal rules only, no vertical grid lines) plus one 2x2 cross-tab matrix (`Table 5.3.1`). Generic `pdfplumber` table detection merges surrounding `Definition` boxes into table cells and splits multi-line wrapped rows. Instead, `app/pdf_extractor.py` locates each table's `toprule`/`midrule`/`bottomrule` coordinates via PyMuPDF drawings and splits columns by projecting word horizontal spans (`min_gap=8pt`). Every table is stored as a single unsplit chunk in both Markdown table format and row-wise `Header: Value` bullets so row-column relationships stay intact.

### 2. Figures (All 18 Vector Figures Searchable)
All 18 figures in the book are vector drawings rather than raster image files. During extraction, each figure's bounding box is cropped to `data/assets/figure_*.png` and paired with a detailed, searchable description stored in `data/figure_descriptions.json` (committed to the repository so evaluators can run the app without a vision model at runtime, alongside `scripts/describe_figures.py` for Gemini Vision regeneration). Each figure chunk links the figure number, caption, section, PDF page, and visual description.

### 3. Chunking Strategy
- **Atomic units (never split)**: Tables (`15`), Figures (`18`), numbered Formulas/fitted models (`5`), and boxed `Definition`, `Worked Example`, `Key Idea`, and `Chapter Summary` blocks.
- **Prose chunks**: Grouped sequentially within the same `(page, section)` up to `1,200` characters (~250–300 tokens) with a 1-paragraph overlap (`~150` chars). Keeping chunks well within the `512`-token context window of `BAAI/bge-small-en-v1.5` prevents embedding truncation while keeping enough local context around definitions.
- **Excluded noise**: Cover page (p. 1) and Table of Contents (pp. 3–4) are excluded so TOC lines do not pollute retrieval.

### 4. Hybrid Search (FAISS + BM25)
Chunks are embedded with `BAAI/bge-small-en-v1.5` (L2-normalized) and stored in a `faiss.IndexFlatIP` cosine-similarity index (`app/vector_store.py`). Queries combine dense FAISS retrieval with `BM25Okapi` lexical retrieval via Reciprocal Rank Fusion (RRF), plus an explicit boost when a user mentions a label such as `Table 3.5.1` or `Figure 7.1.1`.

### 5. Maths in Python (Not in the LLM)
Rather than letting the LLM compute arithmetic mentally, `app/rag_engine.py` exposes an AST-validated Python calculator tool (`calculate_math` in `app/math_solver.py`) to Gemini via `google-genai` function calling. It supports arithmetic (`+`, `-`, `*`, `/`, `**`), `exp`/`log`/`sqrt`, and textbook ML helpers (`sigmoid`, `softmax`, `odds`, `bayes_posterior`, `precision`, `recall`, `f1_score`, `accuracy`, `specificity`, `binary_entropy`, `gini_index`, `mse`, `rmse`, `mae`), without using `eval()` or `exec()`.

### 6. Grounded Citations & Error Handling
- The LLM returns `{answered, answer, used_chunk_ids}` rather than free-text page numbers; Python deterministically maps `used_chunk_ids` (`C1`, `C2`, ...) to verified `(section, page, type, label)` metadata.
- Empty/whitespace questions return HTTP `422`, missing `GEMINI_API_KEY` or unreadable PDFs return HTTP `503`, and upstream LLM errors return HTTP `502` with clean JSON error messages.

---

## What Does Not Work Well Yet (Honest Limitations)
1. **PDF-layout specificity**: The `booktabs` rule-based extractor is tuned to this textbook's horizontal-rule tables and `Table 5.3.1`'s cross-tab matrix; arbitrary multi-page tables in other PDFs would need additional heuristics.
2. **Broad cross-chapter aggregation**: With `top_k=6`, questions asking to list *every* example or *every* algorithm across the entire 48-page book may miss items not covered in `Table A.1.1` or the top 6 retrieved chunks.
3. **Single-turn API**: `POST /ask` is stateless per the required schema, so follow-up questions (e.g., *"Now compute it for 90 m²"*) must restate context.
4. **Live LLM dependency**: Answer generation requires a valid `GEMINI_API_KEY` and is subject to Gemini API free-tier rate limits.
