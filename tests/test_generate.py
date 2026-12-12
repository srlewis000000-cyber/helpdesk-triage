import re
from collections import Counter
from pathlib import Path

from triage.generate import FIELDS, add_typos, generate, read_csv, write_csv
from triage.labels import CATEGORIES, PRIORITIES

REPO_CSV = Path(__file__).resolve().parent.parent / "data" / "tickets.csv"


def test_same_seed_gives_same_tickets():
    assert generate(rows=200, seed=1) == generate(rows=200, seed=1)


def test_different_seed_gives_different_tickets():
    assert generate(rows=200, seed=1) != generate(rows=200, seed=2)


def test_committed_csv_matches_generator():
    # data/tickets.csv must be exactly what `python -m triage generate` makes.
    assert read_csv(REPO_CSV) == generate()


def test_labels_are_valid_and_all_categories_present():
    tickets = generate(rows=500, seed=3)
    assert len(tickets) == 500
    assert {t["category"] for t in tickets} == set(CATEGORIES)
    assert {t["priority"] for t in tickets} <= set(PRIORITIES)
    assert len({t["ticket_id"] for t in tickets}) == 500


def test_password_tickets_are_most_common():
    counts = Counter(t["category"] for t in generate(rows=800, seed=4))
    assert counts.most_common(1)[0][0] == "account_access"


def test_only_example_domains_in_emails():
    for t in generate(rows=800, seed=5):
        for domain in re.findall(r"@([\w.-]+)", t["text"]):
            assert domain in ("example.com", "example.org")


def test_typos_change_text_but_keep_word_count():
    import random

    text = "the printer on the second floor is jammed again today"
    noisy = add_typos(text, random.Random(0), rate=1.0)
    assert noisy != text
    assert len(noisy.split()) == len(text.split())


def test_csv_round_trip(tmp_path):
    tickets = generate(rows=50, seed=6)
    path = write_csv(tickets, tmp_path / "t.csv")
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(FIELDS)
    assert read_csv(path) == tickets
