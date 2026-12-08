from fastapi.testclient import TestClient

from app.main import app
from app.models import RichSourcePreview, SourceItem
from app.rag_engine import EngineResult, LLMConfigurationError, LLMServiceError


class _FakeEngine:
    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.store = type("Store", (), {"chunks": [1, 2, 3]})()

    def answer(self, question: str) -> EngineResult:
        if self.mode == "missing_key":
            raise LLMConfigurationError("GEMINI_API_KEY is missing.")
        if self.mode == "llm_error":
            raise LLMServiceError("Upstream LLM timeout.")
        return EngineResult(
            answer="No, reject (Figure 7.1.1, PDF p. 33).",
            sources=[
                SourceItem(
                    section="7.1 Decision Trees",
                    page=33,
                    type="figure",
                    label="Figure 7.1.1",
                )
            ],
            rich_sources=[
                RichSourcePreview(
                    section="7.1 Decision Trees",
                    page=33,
                    type="figure",
                    label="Figure 7.1.1",
                    snippet="Loan approval tree...",
                    image_url="/assets/figure_7_1_1.png",
                )
            ],
            latency_ms=12.5,
            math_calls=[],
        )


def test_empty_question_returns_422():
    client = TestClient(app)
    app.state.startup_error = None
    app.state.engine = _FakeEngine()

    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 422


def test_valid_question_matches_exact_schema():
    client = TestClient(app)
    app.state.startup_error = None
    app.state.engine = _FakeEngine()

    resp = client.post("/ask", json={"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"})
    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) == {"answer", "sources"}
    assert data["sources"][0] == {
        "section": "7.1 Decision Trees",
        "page": 33,
        "type": "figure",
        "label": "Figure 7.1.1",
    }


def test_llm_error_returns_502():
    client = TestClient(app)
    app.state.startup_error = None
    app.state.engine = _FakeEngine(mode="llm_error")

    resp = client.post("/ask", json={"question": "What is machine learning?"})
    assert resp.status_code == 502
    assert "Upstream LLM timeout" in resp.json()["detail"]


def test_missing_api_key_returns_503():
    client = TestClient(app)
    app.state.startup_error = None
    app.state.engine = _FakeEngine(mode="missing_key")

    resp = client.post("/ask", json={"question": "What is machine learning?"})
    assert resp.status_code == 503


def test_unreadable_pdf_startup_error_returns_503():
    client = TestClient(app)
    app.state.startup_error = "PDF file not found"
    app.state.engine = None

    resp = client.post("/ask", json={"question": "What is machine learning?"})
    assert resp.status_code == 503
    assert "PDF file not found" in resp.json()["detail"]
