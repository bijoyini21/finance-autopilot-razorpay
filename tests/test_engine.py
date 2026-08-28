from engine import build_dataset, normalize_input, train_model, score, add_actions


def test_pipeline():
    raw = build_dataset(250, 42)
    model, features = train_model(raw)
    out = add_actions(score(raw, model, features))
    assert len(out) == 250
    assert "confidence" in out
    assert "customer_impact_score" in out
    assert "action" in out


def test_normalize_aliases():
    import pandas as pd
    raw = pd.DataFrame({"payment": [1000], "settlement": [980], "bank_credit": [980]})
    out = normalize_input(raw)
    assert "payment_amount" in out
    assert "settlement_amount" in out
    assert "bank_amount" in out
