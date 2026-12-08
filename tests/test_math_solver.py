import pytest

from app.math_solver import evaluate_math_expression


def test_house_price_calculation():
    res = evaluate_math_expression("40 + 2.1 * 70 - 1.5 * 5")
    assert res["ok"] is True
    assert res["result"] == 179.5


def test_bayes_posterior_10_percent():
    res = evaluate_math_expression("bayes_posterior(0.10, 0.95, 0.05)")
    assert res["ok"] is True
    assert pytest.approx(res["result"], rel=1e-4) == 0.678571


def test_sigmoid_and_softmax():
    sig = evaluate_math_expression("sigmoid(2)")
    assert sig["ok"] is True
    assert pytest.approx(sig["result"], rel=1e-4) == 0.880797

    smax = evaluate_math_expression("softmax(2.0, 1.0, 0.1)")
    assert smax["ok"] is True
    assert pytest.approx(sum(smax["result"]), rel=1e-4) == 1.0
    assert smax["result"][0] > smax["result"][1] > smax["result"][2]


def test_confusion_matrix_metrics():
    prec = evaluate_math_expression("precision(95, 205)")
    rec = evaluate_math_expression("recall(95, 5)")
    assert prec["ok"] is True
    assert rec["ok"] is True
    assert pytest.approx(prec["result"], rel=1e-3) == 0.316667
    assert rec["result"] == 0.95


def test_multi_statement_safe_assignments():
    res = evaluate_math_expression("p = precision(95, 205); r = recall(95, 5); [round(p, 4), round(r, 4)]")
    assert res["ok"] is True
    assert res["result"] == [0.3167, 0.95]


def test_rejects_unsafe_expression():
    res = evaluate_math_expression("__import__('os').system('echo hi')")
    assert res["ok"] is False
    assert "error" in res


def test_rejects_empty_expression():
    res = evaluate_math_expression("   ")
    assert res["ok"] is False
