"""A synthetic dataset for the example model: four sensor readings, one fault label."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import make_classification

FEATURE_NAMES: tuple[str, ...] = ("temperature", "pressure", "vibration", "load")
LABEL_NAMES: tuple[str, ...] = ("ok", "fault")


def make_synthetic(n_samples: int, seed: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return ``n_samples`` rows of readings and their 0/1 labels, reproducible from ``seed``."""
    if n_samples < 4:
        raise ValueError("n_samples must be at least 4 so both classes can be split.")
    features, labels = make_classification(
        n_samples=n_samples,
        n_features=len(FEATURE_NAMES),
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=seed,
    )
    return np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64)
