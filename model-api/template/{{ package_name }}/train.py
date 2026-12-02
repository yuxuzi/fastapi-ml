"""Train the example model on synthetic data and write it to a joblib file.

Run it from the project root with: uv run python -m <package>.train --output models/model.joblib
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import make_synthetic
from .model import save_bundle

DEFAULT_OUTPUT = Path("models/model.joblib")


def train(output: Path, *, n_samples: int = 2000, seed: int = 0) -> float:
    """Fit a scaler and logistic regression, save them to ``output``, and return test accuracy."""
    features, labels = make_synthetic(n_samples, seed)
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.25, random_state=seed, stratify=labels
    )
    estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    estimator.fit(train_x, train_y)
    accuracy = float(accuracy_score(test_y, estimator.predict(test_x)))
    save_bundle(
        output,
        estimator,
        trained_at=datetime.now(UTC),
        train_rows=len(train_y),
        accuracy=accuracy,
    )
    return accuracy


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: parse options, train, and print the held-out accuracy."""
    parser = argparse.ArgumentParser(description="Train the example model.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    accuracy = train(args.output, n_samples=args.samples, seed=args.seed)
    print(f"Wrote {args.output} (held-out accuracy {accuracy:.3f}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
