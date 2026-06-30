from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_CATEGORIES: Sequence[str] = ("rec.autos", "sci.space")


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: list[list[int]]
    report: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple text classifier.")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of the dataset to reserve for testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for splitting the data.",
    )
    return parser.parse_args()


def load_dataset(categories: Sequence[str]) -> tuple[list[str], list[int], list[str]]:
    dataset = fetch_20newsgroups(
        subset="all",
        categories=list(categories),
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    return list(dataset.data), list(dataset.target), list(dataset.target_names)


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    solver="liblinear",
                ),
            ),
        ]
    )


def evaluate_model(model: Pipeline, x_test: list[str], y_test: list[int]) -> EvaluationResult:
    predictions = model.predict(x_test)

    return EvaluationResult(
        accuracy=accuracy_score(y_test, predictions),
        precision=precision_score(y_test, predictions, zero_division=0),
        recall=recall_score(y_test, predictions, zero_division=0),
        f1=f1_score(y_test, predictions, zero_division=0),
        confusion=confusion_matrix(y_test, predictions).tolist(),
        report=classification_report(y_test, predictions, zero_division=0),
    )


def main() -> None:
    args = parse_args()
    texts, labels, target_names = load_dataset(DEFAULT_CATEGORIES)

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels,
    )

    model = build_model()
    model.fit(x_train, y_train)

    result = evaluate_model(model, x_test, y_test)

    print("Dataset:")
    print(f"  Samples: {len(texts)}")
    print(f"  Classes: {target_names}")
    print()
    print("Split:")
    print(f"  Train samples: {len(x_train)}")
    print(f"  Test samples: {len(x_test)}")
    print()
    print("Metrics:")
    print(f"  Accuracy:  {result.accuracy:.4f}")
    print(f"  Precision: {result.precision:.4f}")
    print(f"  Recall:    {result.recall:.4f}")
    print(f"  F1-score:  {result.f1:.4f}")
    print()
    print("Confusion matrix:")
    for row in result.confusion:
        print(f"  {row}")
    print()
    print("Classification report:")
    print(result.report)


if __name__ == "__main__":
    main()
