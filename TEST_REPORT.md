# Test Report

## Summary of Executed Checks

| Check | Scope | Result | Notes |
| --- | --- | --- | --- |
| `pytest -v` | API contract & error handling (`tests/test_api.py`), PDF extraction & chunking (`tests/test_extractor.py`), Python math solver (`tests/test_math_solver.py`) | **15 / 15 passed** | API error/status tests use a mock `RAGEngine` for deterministic HTTP 422/502/503/200 verification. |
| `python -m scripts.run_eval --mode retrieval` | Hybrid FAISS + BM25 retrieval across 25 questions (`tests/eval_questions.json`) | **25 / 25 passed** | Verified exact expected PDF page and Table/Figure label in top-6 retrieved chunks. |
| `python -m scripts.run_eval --mode live` | Full end-to-end Gemini API (`gemini-3.5-flash-lite`) + Python math tool calling across 25 questions | **25 / 25 passed** | Every answer, source citation (`section`, `page`, `type`, `label`), Python math result, and `"I don't know"` (`sources: []`) check passed. Saved in `data/live_eval.json`. |
| FastAPI lifespan startup (`TestClient(app)`) | Real `data/faiss.index` load, `/health`, `/` Web UI | **Passed** | `/health` returned HTTP `200` (`chunks_indexed: 154`, `pdf_loaded: True`); `/` returned HTTP `200`. |

---

## 25 Test Questions Grouped by Type

### 1. Text Questions (5 / 5 passed live)

| ID | Question | Expected Answer & Source | Live Result |
| --- | --- | --- | --- |
| `T1` | What is the difference between a parameter and a hyperparameter, and on which data split should hyperparameters be chosen? | Parameters are learned from training data; hyperparameters are chosen before training on held-out validation data, never test data (Section 1.6, PDF p. 8). | **PASS** — Cited pp. 8 & 24 (`text`). |
| `T2` | Why does scaling features before splitting the dataset cause data leakage? | Computing statistics on the full dataset leaks evaluation information into training; preprocessing must fit on training data only (Section 5.1, PDF p. 24). | **PASS** — Cited p. 24 (`text`). |
| `T3` | What is the curse of dimensionality and how does it affect k-nearest neighbours? | In high dimensions, data cover space sparsely and distances become nearly equal, making nearest neighbours lose meaning (Section 6.1, PDF p. 30). | **PASS** — Cited pp. 30–31 (`text`). |
| `T4` | Why can a single perceptron not solve the XOR problem, and how does a multi-layer perceptron solve it? | A single perceptron only separates linearly separable classes; MLPs add hidden layers and nonlinear activations (Section 8.1, PDF pp. 38–39). | **PASS** — Cited p. 38 (`text`). |
| `T5` | Why can k-means converge to a poor clustering, and how does k-means++ help? | k-means can reach a local optimum depending on initial centroids; k-means++ spreads starting centroids apart (Section 9.1, PDF p. 43). | **PASS** — Cited p. 43 (`text`). |

### 2. Table Questions (5 / 5 passed live)

| ID | Question | Expected Answer & Source | Live Result |
| --- | --- | --- | --- |
| `TB1` | Which algorithms are slow to scale to big data? *(Mr. X #1)* | k-nearest neighbours (`k-NN`) and kernel SVM (`Table A.1.1`, Section A.1, PDF p. 47). | **PASS** — Answered k-NN & Kernel SVM; cited `Table A.1.1`, p. 47 (`table`). |
| `TB2` | How do ordinary least squares, ridge regression, and lasso regression compare on handling correlated features and having a direct formula available? | OLS: poorly / direct formula yes; Ridge: well / yes; Lasso: keeps one, drops others / no (`Table 3.5.1`, Section 3.5, PDF p. 18). | **PASS** — Cited `Table 3.5.1`, p. 18 (`table`). |
| `TB3` | Which distance measure is typically used for documents and word/image embeddings, and which is used for binary codes or categorical data? | Cosine for documents/embeddings; Hamming for binary codes/categorical data (`Table 6.1.1`, Section 6.1, PDF p. 30). | **PASS** — Cited `Table 6.1.1`, p. 30 (`table`). |
| `TB4` | When training error is low and validation error is high, what is the diagnosis and what remedies are listed? | Overfitting (high variance); remedies: more data, regularisation, simpler model, early stopping, augmentation (`Table 5.5.1`, PDF p. 28). | **PASS** — Cited `Table 5.5.1`, p. 28 (`table`). |
| `TB5` | How do bagging/random forest and gradient boosting differ in their typical base learners and what they mainly reduce? | Bagging: deep trees, reduces variance; Gradient boosting: shallow trees, reduces bias (`Table 7.2.1`, PDF p. 35). | **PASS** — Cited `Table 7.2.1`, p. 35 (`table`). |

### 3. Figure Questions (5 / 5 passed live)

| ID | Question | Expected Answer & Source | Live Result |
| --- | --- | --- | --- |
| `F1` | Loan tree: income above 40k, debt ratio 0.5. Approve? *(Mr. X #2)* | No, reject (`Figure 7.1.1`, Section 7.1, PDF p. 33). | **PASS** — Answered Reject; cited `Figure 7.1.1`, p. 33 (`figure`). |
| `F2` | What is the fitted regression line equation shown in Figure 3.2.1? | `ŷ = 1.91x + 3.43` (`Figure 3.2.1`, Section 3.2, PDF p. 16). | **PASS** — Cited `Figure 3.2.1`, p. 16 (`figure`). |
| `F3` | In Figure 5.3.1 comparing ROC curves on the same test data, which classifier has the higher AUC and what are the AUC values of both? | k-NN (`k=15`) has AUC = `0.95` vs Logistic regression AUC = `0.86` (`Figure 5.3.1`, PDF p. 27). | **PASS** — Cited `Figure 5.3.1`, p. 27 (`figure`). |
| `F4` | In Figure 8.1.1, how many units are in each layer of the neural network and how many total parameters does it have? | 3 inputs, two hidden layers of 4 units, 2 outputs; 46 parameters including biases (`Figure 8.1.1`, PDF p. 39). | **PASS** — Cited `Figure 8.1.1`, p. 39 (`figure`). |
| `F5` | According to the PCA scree plot in Figure 9.3.1 for 8x8 digit images, roughly how many of the 64 components retain 90% of the variation? | About 20 of the 64 components (`Figure 9.3.1`, Section 9.3, PDF p. 45). | **PASS** — Cited `Figure 9.3.1`, p. 45 (`figure`). |

### 4. Calculation Questions (5 / 5 passed live via Python Math Tool)

| ID | Question | Expected Answer & Python Math | Live Result |
| --- | --- | --- | --- |
| `C1` | House-price model: 70 m², 5 years old. Price? *(Mr. X #3)* | `40 + 2.1 * 70 - 1.5 * 5 = 179.5` -> **$179,500** (Section 3.2, PDF p. 16). | **PASS** — Python math `179.5`; cited p. 16 (`formula`). |
| `C2` | In the medical-test example (95% detection, 5% false positive), what % of positive results are true cases if disease affects 10% of people? | `bayes_posterior(0.10, 0.95, 0.05) = 0.678571` -> **~67.9%** (Section 2.2, PDF pp. 11, 14). | **PASS** — Python math `67.9`; cited pp. 11, 14 (`text`). |
| `C3` | In the fraud detector example (100 frauds total), if it flags 300 transactions and 95 are fraudulent, what are precision and recall? | Precision `95/300 = 0.3167` (**31.7%**); Recall `95/100 = 0.95` (**95%**) (PDF pp. 26, 28). | **PASS** — Python math `0.316667`, `0.95`; cited p. 26 (`Table 5.3.2`) & p. 28. |
| `C4` | Using the sigmoid formula in the book, what probability does a weighted score z = 2 produce? | `sigmoid(2) = 0.880797` (**~0.881**) (Formula 4.1.1, PDF p. 20). | **PASS** — Python math `0.880797`; cited p. 20 (`formula`). |
| `C5` | Using the fitted line in Figure 3.2.1 (`y_hat = 1.91x + 3.43`), what is the predicted y at x = 6, and the residual if actual y is 15? | `1.91 * 6 + 3.43 = 14.89`; residual `15 - 14.89 = +0.11` (PDF pp. 15–16). | **PASS** — Python math `14.89`, `0.11`; cited `Figure 3.2.1`, p. 16 & p. 15. |

### 5. Out-of-Book & False-Premise Questions (5 / 5 passed live)

| ID | Question | Expected Answer & Behavior | Live Result |
| --- | --- | --- | --- |
| `O1` | Does ridge regression set weights to exactly zero? *(Mr. X #4 — False premise)* | No; ridge shrinks weights toward zero, whereas **lasso** sets weights to exactly zero (`Table 3.5.1`, PDF p. 18). | **PASS** — Answered No & explained lasso; cited `Table 3.5.1`, pp. 17–18. |
| `O2` | What is the exact formula for sinusoidal positional encoding in the Transformer architecture? | `"I don't know"` + `sources: []` (transformers are defined in Section 8.5 without positional encoding formulas). | **PASS** — Answered `"I don't know..."` with `sources: []`. |
| `O3` | Who published the original Adam optimiser paper and in what year? | `"I don't know"` + `sources: []` (Adam is in Section 2.3 / Table 2.3.1 without citation/year). | **PASS** — Answered `"I don't know..."` with `sources: []`. |
| `O4` | What scikit-learn Python class and module path does the book recommend importing for Gradient Boosting? | `"I don't know"` + `sources: []` (book mentions XGBoost/LightGBM/CatBoost, not scikit-learn imports). | **PASS** — Answered `"I don't know..."` with `sources: []`. |
| `O5` | What learning rate and batch size does the book say were used to train GPT-4? | `"I don't know"` + `sources: []` (GPT-4 is not in the book). | **PASS** — Answered `"I don't know..."` with `sources: []`. |

---

## 3 Mistakes Found During Development and Why Each Happened

1. **`pdfplumber` merged adjacent definition boxes into table rows and collapsed wrapped rows (`Table 1.2.1`, `Table 5.3.1`, `Table A.1.1`)**
   - **What happened**: Running `pdfplumber`'s `extract_tables({"vertical_strategy": "text", "horizontal_strategy": "lines"})` pulled surrounding `Definition 1.3.1` boxes into `Table 1.2.1`, lost spaces in captions, and collapsed all rows of `Table A.1.1` (p. 47) into newline-joined column strings.
   - **Why it happened**: The textbook uses LaTeX `booktabs` styling with horizontal rules only (no vertical column borders), so page-wide `text` column inference spans unrelated paragraphs above and below the table.
   - **How fixed**: Built a PyMuPDF coordinate parser (`app/pdf_extractor.py`) bounded strictly by each table's `toprule`, `midrule`, and `bottomrule` drawings (`page.get_drawings()`), splitting columns via word horizontal-span projections (`min_gap=8pt`).

2. **Even-numbered chapter opener paragraphs inherited the previous chapter's `"Exercises"` section**
   - **What happened**: When inspecting extracted blocks on PDF p. 20 (Chapter 4) and p. 33 (Chapter 7), the chapter introduction paragraph was labeled `3 Exercises` and `6 Exercises` instead of `Chapter 4` / `Chapter 7`.
   - **Why it happened**: On chapter opener pages, the large numeral (`"4"`, `"7"`) is placed in a separate block above the chapter title (`"Linear Models for Classification"`), so a single-block regex matching `"4 Title"` missed the heading and left the previous chapter's `"Exercises"` section active.
   - **How fixed**: Used `doc.get_toc()` level-1 chapter entries in `_build_section_map` to reset the active section cleanly at `y = 0` on every chapter start page.

3. **Python math tool initially rejected multi-step expressions with variable assignments and `round(x, 4)`**
   - **What happened**: During the first live evaluation of `C2` and `C3`, Gemini passed multi-statement expressions like `precision = precision(95, 205); recall = recall(95, 5); [round(precision, 4), round(recall, 4)]` to `calculate_math`, which returned `invalid syntax` on `ast.parse(..., mode="eval")`, and then failed `round(p, 4.0)` when integer constants were cast to `float`.
   - **Why it happened**: `ast.parse(..., mode="eval")` only accepts single expressions (not `Assign` statements), and converting integer constants to `float` broke Python's `round(x, ndigits)` integer second argument.
   - **How fixed**: Switched `_eval_program` in `app/math_solver.py` to `ast.parse(..., mode="exec")` with strict AST node allow-listing (`Assign` to `Name` + final `Expr`) and preserved `int` constants. Re-running `pytest` (`15/15`) and `scripts.run_eval --mode live` achieved **25/25** with zero tool errors.
