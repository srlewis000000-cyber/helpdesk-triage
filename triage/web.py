"""Tiny Flask front end: paste a ticket, see where it gets routed.

Routes
  GET  /             form
  POST /             form + routing result
  POST /api/triage   JSON in {"ticket": "..."}, JSON out
"""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from .labels import PRIORITIES
from .model import Triager

MAX_TICKET_CHARS = 2000


def _validate(text: str) -> str | None:
    if not text:
        return "Paste a ticket first."
    if len(text) > MAX_TICKET_CHARS:
        return f"Ticket is too long (max {MAX_TICKET_CHARS} characters)."
    return None


def create_app(triager: Triager | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # reject huge request bodies early
    triager = triager or Triager.load_or_train()

    @app.get("/")
    def index():
        return render_template("index.html", ticket="", result=None, error=None,
                               priorities=PRIORITIES)

    @app.post("/")
    def route_ticket():
        text = request.form.get("ticket", "").strip()
        error = _validate(text)
        result = None if error else triager.predict(text)
        return render_template("index.html", ticket=text, result=result, error=error,
                               priorities=PRIORITIES), (400 if error else 200)

    @app.post("/api/triage")
    def api_triage():
        data = request.get_json(silent=True) or {}
        text = str(data.get("ticket", "")).strip()
        if error := _validate(text):
            return jsonify({"error": error}), 400
        return jsonify(triager.predict(text).to_dict())

    return app
