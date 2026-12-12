"""Command line: python -m triage {generate,train,predict,serve}."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generate import DEFAULT_PATH, DEFAULT_ROWS, DEFAULT_SEED, generate, read_csv, write_csv
from .model import DEFAULT_MODEL_PATH, Triager, format_markdown, format_report, train


def cmd_generate(args: argparse.Namespace) -> None:
    tickets = generate(rows=args.rows, seed=args.seed)
    path = write_csv(tickets, args.out)
    print(f"Wrote {len(tickets)} synthetic tickets to {path}")


def cmd_train(args: argparse.Namespace) -> None:
    pipeline, metrics = train(read_csv(args.data))
    print(format_report(metrics))
    path = Triager(pipeline).save(args.model)
    print(f"\nSaved model to {path}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(format_markdown(metrics) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote metrics table to {args.report}")


def cmd_predict(args: argparse.Namespace) -> None:
    text = " ".join(args.text)
    result = Triager.load_or_train(args.model).predict(text)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return
    words = ", ".join(f"{w} (+{s:.2f})" for w, s in result.top_terms) or "(no known words)"
    print(f"Ticket:     {text}")
    print(f"Category:   {result.category}  ->  queue: {result.queue}")
    print(f"Confidence: {result.confidence:.2f}"
          + ("  (low, send to a human for review)" if result.needs_review else ""))
    print(f"Priority:   {result.priority}  ({'; '.join(result.priority_reasons)})")
    print(f"Top words:  {words}")


def cmd_serve(args: argparse.Namespace) -> None:
    from .web import create_app  # Flask is only imported when serving

    app = create_app(Triager.load_or_train(args.model))
    app.run(host=args.host, port=args.port, debug=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="triage", description="IT help-desk ticket router")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write the synthetic dataset")
    g.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    g.add_argument("--seed", type=int, default=DEFAULT_SEED)
    g.add_argument("--out", type=Path, default=DEFAULT_PATH)
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="train + evaluate the category model")
    t.add_argument("--data", type=Path, default=DEFAULT_PATH)
    t.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    t.add_argument("--report", type=Path, default=Path("reports/metrics.md"))
    t.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="route one ticket")
    p.add_argument("text", nargs="+", help="ticket text (quotes optional)")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    p.set_defaults(func=cmd_predict)

    s = sub.add_parser("serve", help="run the web page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5000)
    s.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    s.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
