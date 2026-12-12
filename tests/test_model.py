import pytest

from triage.model import Triager, format_markdown, format_report


def test_model_beats_majority_baseline(trained):
    _, metrics = trained
    assert metrics["accuracy"] > 0.85
    assert metrics["accuracy"] > metrics["baseline_accuracy"] + 0.5


def test_unseen_phrasing_score_is_reported_and_lower(trained):
    _, metrics = trained
    # Holding out whole templates is harder than a random split. If this ever
    # flips, the evaluation is probably leaking.
    assert 0.3 < metrics["unseen_accuracy_mean"] < metrics["accuracy"]


@pytest.mark.parametrize("text, category", [
    ("my vpn keeps disconnecting", "network_vpn"),
    ("forgot my password and now my account is locked", "account_access"),
    ("printer on the 2nd floor is jammed", "printer"),
    ("please install visio on my laptop", "software_install"),
    ("i clicked a link in a phishing email", "security_incident"),
    ("outlook is not receiving any emails", "email"),
    ("laptop screen is flickering", "hardware"),
])
def test_obvious_tickets(triager, text, category):
    assert triager.predict(text).category == category


def test_prediction_fields(triager):
    result = triager.predict("my vpn keeps disconnecting")
    assert 0.0 <= result.confidence <= 1.0
    assert result.queue == "Network Ops"
    assert result.priority in {"P1", "P2", "P3", "P4"}
    assert result.top_terms[0][0] == "vpn"
    assert all(weight > 0 for _, weight in result.top_terms)


def test_gibberish_is_flagged_for_review(triager):
    result = triager.predict("asdf qwerty zxcv")
    assert result.needs_review
    assert result.top_terms == []


def test_save_and_load_round_trip(triager, tmp_path):
    path = triager.save(tmp_path / "model.joblib")
    loaded = Triager.load(path)
    text = "my mailbox is full and i cant send"
    assert loaded.predict(text) == triager.predict(text)


def test_reports_mention_every_class(trained):
    _, metrics = trained
    text, table = format_report(metrics), format_markdown(metrics)
    for name in metrics["classes"]:
        assert name in text and name in table
