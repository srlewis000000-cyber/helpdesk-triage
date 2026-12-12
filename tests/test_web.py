import pytest

from triage.web import create_app


@pytest.fixture
def client(triager):
    app = create_app(triager)
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Route ticket" in response.data


def test_form_post_shows_routing(client):
    response = client.post("/", data={"ticket": "my vpn keeps disconnecting"})
    assert response.status_code == 200
    assert b"Network / VPN" in response.data
    assert b"Network Ops" in response.data


def test_empty_ticket_shows_error(client):
    response = client.post("/", data={"ticket": "   "})
    assert response.status_code == 400
    assert b"Paste a ticket first" in response.data


def test_ticket_text_is_escaped(client):
    response = client.post("/", data={"ticket": "<script>alert(1)</script> vpn down"})
    assert response.status_code == 200
    assert b"<script>alert(1)</script>" not in response.data
    assert b"&lt;script&gt;" in response.data


def test_api_returns_json(client):
    response = client.post("/api/triage", json={"ticket": "printer is jammed"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["category"] == "printer"
    assert set(body) >= {"queue", "priority", "confidence", "top_terms", "needs_review"}


def test_api_rejects_missing_and_huge_tickets(client):
    assert client.post("/api/triage", json={}).status_code == 400
    assert client.post("/api/triage", json={"ticket": "x" * 5000}).status_code == 400
