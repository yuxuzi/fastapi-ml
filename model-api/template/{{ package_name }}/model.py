"""Save, load, and apply the model bundle stored in one joblib file."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .dataset import FEATURE_NAMES

BUNDLE_FORMAT = 1


class ModelFileError(RuntimeError):
    """The model file is missing, or it is not a model bundle this service can read."""


@dataclass(frozen=True)
class ModelBundle:
    """A fitted estimator with the metadata the service reports."""

    estimator: Any
    feature_names: tuple[str, ...]
    trained_at: datetime
    train_rows: int
    accuracy: float
    version: str


def save_bundle(
    path: Path,
    estimator: Any,
    *,
    trained_at: datetime,
    train_rows: int,
    accuracy: float,
) -> None:
    """Write the estimator and its metadata to ``path``, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": BUNDLE_FORMAT,
        "estimator": estimator,
        "feature_names": FEATURE_NAMES,
        "trained_at": trained_at,
        "train_rows": train_rows,
        "accuracy": accuracy,
    }
    joblib.dump(payload, path)


def load_bundle(path: Path) -> ModelBundle:
    """Load the bundle at ``path``. Only load files you trained or trust: joblib unpickles them."""
    if not path.is_file():
        raise ModelFileError(
            f"No model file at {path}. Train one first: "
            f"python -m {__package__}.train --output {path}"
        )
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("format") != BUNDLE_FORMAT:
        raise ModelFileError(f"{path} is not a model bundle this service can read.")
    try:
        return ModelBundle(
            estimator=payload["estimator"],
            feature_names=tuple(payload["feature_names"]),
            trained_at=payload["trained_at"],
            train_rows=int(payload["train_rows"]),
            accuracy=float(payload["accuracy"]),
            version=hashlib.sha256(path.read_bytes()).hexdigest()[:12],
        )
    except KeyError as error:
        raise ModelFileError(f"{path} is missing the field {error.args[0]!r}.") from error


def predict(bundle: ModelBundle, features: Sequence[float]) -> tuple[int, float]:
    """Return the predicted label and the probability the model gives that label."""
    row = np.asarray([list(features)], dtype=np.float64)
    label = int(bundle.estimator.predict(row)[0])
    probabilities = bundle.estimator.predict_proba(row)[0]
    index = list(bundle.estimator.classes_).index(label)
    return label, float(probabilities[index])
