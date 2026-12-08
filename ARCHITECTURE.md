# Architecture

This document explains how `Machine_Learning_Essentials.pdf` is parsed into structured chunks and how each `POST /ask` request produces a strictly grounded answer with verified sources.

## 1. Ingestion & Indexing Pipeline (PDF -> Chunks -> FAISS + BM25)

```mermaid
flowchart LR
    PDF["Machine_Learning_Essentials.pdf (48 pages)"] --> EXT["PDF Extractor (PyMuPDF)"]
    FIG["data/figure_descriptions.json (18 vector figures)"] --> EXT
    EXT -->|"15 booktabs / matrix tables"| TBL["Atomic Table Chunks (Markdown + Row Summaries)"]
    EXT -->|"18 vector figures + PNG crops"| FIGC["Atomic Figure Chunks (Caption + Vision Text)"]
    EXT -->|"Equations (2.2.1)-(4.1.1) & models"| FRM["Atomic Formula Chunks"]
    EXT -->|"Prose, Definitions, Worked Examples"| PRS["Prose Chunks (<= 1,200 chars, 150 overlap)"]
    TBL --> IDX["Hybrid Index Builder"]
    FIGC --> IDX
    FRM --> IDX
    PRS --> IDX
    IDX --> FAISS["FAISS IndexFlatIP (BAAI/bge-small-en-v1.5)"]
    IDX --> BM25["BM25Okapi Lexical Index"]
    IDX --> ASSETS["data/assets/*.png (UI previews)"]
```

### Key Ingestion Design Decisions
1. **Coordinate-based table extraction**: Because the textbook uses horizontal-rule `booktabs` tables (and one 2x2 cross-tab matrix in Table 5.3.1), naive text extraction flattens columns or merges adjacent definitions. We detect the exact top/mid/bottom horizontal rules via PyMuPDF drawings and split columns via horizontal word-span projections. Each table is stored as both a Markdown table and row-wise key-value bullets so rows and columns never detach.
2. **Vector figure indexing**: All 18 figures in the PDF are vector drawings rather than embedded bitmaps. PyMuPDF crops each figure's bounding box into `data/assets/figure_*.png` (for UI preview and optional Gemini Vision regeneration via `scripts/describe_figures.py`), and pairs every figure with its committed searchable description in `data/figure_descriptions.json`, its caption, section title, and PDF page (1–48).
3. **Structure-aware chunking**: Cover page (p. 1) and Table of Contents (pp. 3–4) are excluded to avoid noisy keyword matches. Tables, figures, formulas, definitions, and worked examples are kept **atomic** (never split). Narrative prose within each `(page, section)` is grouped up to 1,200 characters (~250–300 tokens, comfortably inside the 512-token limit of `BAAI/bge-small-en-v1.5`) with 1-paragraph overlap (`~150 chars`).

---

## 2. Query & Answering Pipeline (Question -> Grounded Answer)

```mermaid
flowchart TD
    Q["POST /ask {question}"] --> VAL["Pydantic Validation (non-empty, <= 2000 chars)"]
    VAL --> RET["Hybrid Search: FAISS Cosine + BM25 + Label Boost"]
    RET --> RRF["Reciprocal Rank Fusion (Top-K = 6)"]
    RRF --> CTX["Numbered Context Chunks [C1..C6]"]
    CTX --> LLM["Gemini API (google-genai) + System Grounding Rules"]
    LLM <-->|"Any arithmetic / ML metric"| MATH["Python AST Math Solver (app/math_solver.py)"]
    LLM --> MAP{"answered == true and valid used_chunk_ids?"}
    MAP -->|Yes| OUT["Return {answer, sources[]} mapped deterministically from [C1..C6]"]
    MAP -->|No| IDK["Return 'I don't know...' with sources: []"]
```

### Why Deterministic Source Mapping & Python Math?
- **No hallucinated page numbers**: The LLM only returns chunk IDs (`["C1", "C3"]`). Python maps each ID back to the chunk's exact stored `(section, page, type, label)` metadata.
- **No LLM mental arithmetic**: All numerical calculations (linear house-price predictions, Bayes' theorem updates, sigmoid/softmax, precision/recall) are routed through `calculate_math` backed by an AST-validated Python math evaluator (`app/math_solver.py`).
- **Strict abstention**: When retrieved excerpts do not answer the question, `answered` is `false` and `sources` is forced to `[]`. When a question asserts a false premise about a topic in the book (e.g., ridge regression zeroing weights), the model refutes the premise using the retrieved excerpt and cites the correcting source.
