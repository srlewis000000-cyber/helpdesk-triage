"""Train, evaluate, save and use the ticket category model.

Model: TF-IDF over single words (English stop words removed) -> multinomial
LogisticRegression. Logistic regression gives real probabilities (used as
confidence) and one weight per word per class, so every prediction can be
explained by the words that pushed it toward the winning class.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from . import __version__
from .generate import DEFAULT_PATH, generate, read_csv, write_csv
from .labels import display_name, queue_for
from .priority import assign_priority

DEFAULT_MODEL_PATH = Path("models/triage.joblib")
REVIEW_THRESHOLD = 0.5  # below this confidence a human should check the routing


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", sublinear_tf=True)),
        # alpha is 1/C (sklearn 1.10+); class_weight helps the small security class
        ("clf", LogisticRegression(alpha=0.1, max_iter=2000, class_weight="balanced")),
    ])


def unseen_phrasing_accuracy(texts: list[str], labels: list[str], groups: list[str],
                             seed: int = 42) -> np.ndarray:
    """5-fold CV where every template lands entirely in train or entirely in test.

    A random split puts near-copies of the same template on both sides, so it
    mostly measures memorization. This answers a harder question: how well does
    the model route a kind of ticket it has never seen worded that way?
    """
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_score(build_pipeline(), texts, labels, groups=groups, cv=folds)


def train(tickets: list[dict], test_size: float = 0.2, seed: int = 42) -> tuple[Pipeline, dict]:
    """Fit on a stratified train split, score on the held-out split, return (model, metrics)."""
    texts = [t["text"] for t in tickets]
    labels = [t["category"] for t in tickets]
    priorities = [t["priority"] for t in tickets]
    x_train, x_test, y_train, y_test, _, p_test = train_test_split(
        texts, labels, priorities, test_size=test_size, random_state=seed, stratify=labels)

    pipeline = build_pipeline().fit(x_train, y_train)
    predicted = pipeline.predict(x_test)

    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    rule_priorities = [assign_priority(t, c).priority for t, c in zip(x_test, predicted)]
    classes = list(pipeline.classes_)
    report = classification_report(y_test, predicted, output_dict=True, zero_division=0)

    metrics = {
        "rows": len(tickets),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "accuracy": accuracy_score(y_test, predicted),
        "macro_f1": f1_score(y_test, predicted, average="macro"),
        "baseline_accuracy": accuracy_score(y_test, baseline.predict(x_test)),
        "priority_accuracy": accuracy_score(p_test, rule_priorities),
        "unseen_accuracy_mean": None,
        "unseen_accuracy_std": None,
        "classes": classes,
        "per_class": {c: report[c] for c in classes},
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=classes).tolist(),
    }
    if all(t.get("template") for t in tickets):
        scores = unseen_phrasing_accuracy(texts, labels, [t["template"] for t in tickets], seed)
        metrics["unseen_accuracy_mean"] = float(scores.mean())
        metrics["unseen_accuracy_std"] = float(scores.std())
    return pipeline, metrics


def _unseen(m: dict) -> str:
    if m["unseen_accuracy_mean"] is None:
        return "n/a (no template column)"
    return f"{m['unseen_accuracy_mean']:.3f} +/- {m['unseen_accuracy_std']:.3f}"


def format_report(m: dict) -> str:
    """Plain-text report printed by `python -m triage train`."""
    lines = [
        f"Rows: {m['rows']} (train {m['train_rows']}, test {m['test_rows']})",
        f"Category accuracy (random split): {m['accuracy']:.3f}",
        f"Macro F1:                         {m['macro_f1']:.3f}",
        f"Baseline (always majority class): {m['baseline_accuracy']:.3f}",
        f"Accuracy on unseen phrasings:     {_unseen(m)}",
        f"Priority rules accuracy:          {m['priority_accuracy']:.3f}",
        "",
        f"{'class':<18} {'precision':>9} {'recall':>7} {'f1':>6} {'support':>8}",
    ]
    for c in m["classes"]:
        r = m["per_class"][c]
        lines.append(f"{c:<18} {r['precision']:>9.2f} {r['recall']:>7.2f} "
                     f"{r['f1-score']:>6.2f} {int(r['support']):>8}")
    short = [c[:6] for c in m["classes"]]
    lines += ["", "Confusion matrix (rows = true, cols = predicted)",
              " " * 18 + " ".join(f"{s:>6}" for s in short)]
    for c, row in zip(m["classes"], m["confusion_matrix"]):
        lines.append(f"{c:<18}" + " ".join(f"{v:>6}" for v in row))
    return "\n".join(lines)


def format_markdown(m: dict) -> str:
    """Markdown tables for the README and reports/metrics.md."""
    lines = [
        "| Metric | Value |", "|---|---|",
        f"| Category accuracy, random 80/20 split | {m['accuracy']:.3f} |",
        f"| Macro F1, same split | {m['macro_f1']:.3f} |",
        f"| Majority-class baseline | {m['baseline_accuracy']:.3f} |",
        f"| Accuracy on unseen phrasings (grouped 5-fold CV) | {_unseen(m)} |",
        f"| Priority rules accuracy (test split) | {m['priority_accuracy']:.3f} |",
        "", "| Category | Precision | Recall | F1 | Test tickets |", "|---|---|---|---|---|",
    ]
    for c in m["classes"]:
        r = m["per_class"][c]
        lines.append(f"| {c} | {r['precision']:.2f} | {r['recall']:.2f} | "
                     f"{r['f1-score']:.2f} | {int(r['support'])} |")
    return "\n".join(lines)


@dataclass
class Prediction:
    category: str
    category_name: str
    queue: str
    confidence: float
    needs_review: bool
    priority: str
    priority_reasons: list[str]
    top_terms: list[tuple[str, float]]

    def to_dict(self) -> dict:
        return asdict(self)


class Triager:
    """Wraps a trained pipeline and turns raw ticket text into a routing decision."""

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.vectorizer = pipeline.named_steps["tfidf"]
        self.clf = pipeline.named_steps["clf"]
        self.terms = self.vectorizer.get_feature_names_out()

    def top_terms(self, text: str, class_index: int, k: int = 5) -> list[tuple[str, float]]:
        """Words in this ticket that pushed hardest toward the given class."""
        x = self.vectorizer.transform([text]).tocoo()
        contributions = x.data * self.clf.coef_[class_index, x.col]
        order = np.argsort(contributions)[::-1][:k]
        return [(str(self.terms[x.col[i]]), round(float(contributions[i]), 3))
                for i in order if contributions[i] > 0]

    def predict(self, text: str) -> Prediction:
        probs = self.pipeline.predict_proba([text])[0]
        best = int(np.argmax(probs))
        category = str(self.clf.classes_[best])
        confidence = round(float(probs[best]), 2)  # round first so 0.499 doesn't show as 0.50
        priority = assign_priority(text, category)
        return Prediction(
            category=category,
            category_name=display_name(category),
            queue=queue_for(category),
            confidence=confidence,
            needs_review=confidence < REVIEW_THRESHOLD,
            priority=priority.priority,
            priority_reasons=priority.reasons,
            top_terms=self.top_terms(text, best),
        )

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": __version__, "pipeline": self.pipeline}, path)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> "Triager":
        # joblib uses pickle: only load model files you created yourself.
        bundle = joblib.load(path)
        return cls(bundle["pipeline"])

    @classmethod
    def load_or_train(cls, path: Path = DEFAULT_MODEL_PATH,
                      data: Path = DEFAULT_PATH) -> "Triager":
        """Load the saved model, or build data + model first if this is a fresh clone."""
        if Path(path).exists():
            return cls.load(path)
        print(f"No model at {path}, training one now...", file=sys.stderr)
        if not Path(data).exists():
            write_csv(generate(), data)
        pipeline, _ = train(read_csv(data))
        triager = cls(pipeline)
        triager.save(path)
        return triager
